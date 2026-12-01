"""
Direction A (Part 2): Unified BF16 Shared DINOv3 Encoder (Stage 1 CLS / Mask-RoI + Stage 2 Dense Patches)
and Fast In-Plane Orientation Prediction.

Solves:
1. Duplicate DINOv3 weights & FP32 CLS bottleneck (319-390 ms -> ~150 ms in BF16 CLS, or ~18 ms in
   single-pass whole-image Mask-RoI mode).
2. Python per-proposal cropping loop in `CustomDINOv3.process_rgb_proposals` replaced with vectorized
   GPU `grid_sample`.
3. `q_rolls=4` 4x extraction overhead mitigated via temporal roll priors (streaming) and 2D principal-axis
   orientation prediction (single-frame fast mode).
"""
import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from src.pose.geometry import IMAGENET_MEAN, IMAGENET_STD, PATCH, normalize_rgb


def batch_crop_resize_pad(
    rgb_chw: torch.Tensor,
    masks: torch.Tensor,
    boxes: torch.Tensor,
    out_size: int = 224,
) -> torch.Tensor:
    """
    Vectorized GPU crop + mask + aspect-preserving resize + zero-pad matching `CropResizePad`.
    rgb_chw: (3, H, W) float32 normalized image on GPU.
    masks: (N, H, W) bool on GPU.
    boxes: (N, 4) float half-open xyxy on GPU.
    Returns: (N, 3, out_size, out_size) float32.
    """
    N = len(boxes)
    dev = rgb_chw.device
    if N == 0:
        return torch.zeros((0, 3, out_size, out_size), dtype=torch.float32, device=dev)

    _, H, W = rgb_chw.shape
    x1 = boxes[:, 0].clamp(0, W)
    y1 = boxes[:, 1].clamp(0, H)
    x2 = boxes[:, 2].clamp(0, W)
    y2 = boxes[:, 3].clamp(0, H)
    bw = (x2 - x1).clamp(min=1.0)
    bh = (y2 - y1).clamp(min=1.0)
    side = torch.maximum(bw, bh)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    left = cx - 0.5 * side
    top = cy - 0.5 * side

    # Build normalized grid for all N crops in one vectorized step: (N, S, S, 2)
    centers = (torch.arange(out_size, device=dev, dtype=torch.float32) + 0.5) / float(out_size)
    xs = left[:, None] + side[:, None] * centers[None, :]  # (N, S)
    ys = top[:, None] + side[:, None] * centers[None, :]  # (N, S)
    gx = 2.0 * xs / float(W) - 1.0
    gy = 2.0 * ys / float(H) - 1.0
    grid_x = gx[:, None, :].expand(N, out_size, out_size)
    grid_y = gy[:, :, None].expand(N, out_size, out_size)
    grid = torch.stack((grid_x, grid_y), dim=-1)  # (N, S, S, 2)

    # Zero-out outside each proposal's box & mask
    rgb_batch = rgb_chw.unsqueeze(0).expand(N, -1, -1, -1)
    rgb_crops = F.grid_sample(rgb_batch, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    mask_crops = F.grid_sample(
        masks.unsqueeze(1).float(), grid, mode="bilinear", padding_mode="zeros", align_corners=False
    )
    # Also enforce box boundary padding = 0 (like CropResizePad zero-padding the shorter side)
    in_box_x = (xs >= x1[:, None]) & (xs <= x2[:, None])
    in_box_y = (ys >= y1[:, None]) & (ys <= y2[:, None])
    in_box = (in_box_y[:, :, None] & in_box_x[:, None, :]).unsqueeze(1).float()
    return rgb_crops * (mask_crops > 0.5).float() * in_box


def mask_principal_angle_deg(mask: torch.Tensor) -> float:
    """
    Compute the 2D principal axis angle (in [-90, 90) degrees) of a binary mask via
    second central moments. Returns 0.0 for nearly isotropic/circular masks.
    """
    ys, xs = torch.nonzero(mask, as_tuple=True)
    if xs.numel() < 16:
        return 0.0
    xf = xs.float()
    yf = ys.float()
    xm = xf - xf.mean()
    ym = yf - yf.mean()
    cxx = float((xm * xm).mean())
    cyy = float((ym * ym).mean())
    cxy = float((xm * ym).mean())
    # Eigenvalue anisotropy check: if nearly circular, principal axis is unreliable
    tr = cxx + cyy
    det = max(0.0, (cxx - cyy) ** 2 + 4.0 * cxy * cxy)
    lam1 = 0.5 * (tr + math.sqrt(det))
    lam2 = max(1e-6, 0.5 * (tr - math.sqrt(det)))
    if lam1 / lam2 < 1.25:
        return 0.0
    return 0.5 * math.degrees(math.atan2(2.0 * cxy, cxx - cyy))


def predict_inplane_roll_k(
    R_prev: Optional[np.ndarray] = None,
    R_ref: Optional[np.ndarray] = None,
    prev_roll_k: Optional[int] = None,
) -> int:
    """
    Predict the canonical 90-deg roll step `k in {0, 1, 2, 3}` for streaming / warm-started
    inference. If `prev_roll_k` is known, preserves temporal continuity directly; otherwise
    estimates the in-plane Z rotation delta between `R_prev` and `R_ref`.
    """
    if prev_roll_k is not None:
        return int(prev_roll_k) % 4
    if R_prev is not None and R_ref is not None:
        R_rel = R_prev @ R_ref.T
        angle_rad = math.atan2(float(R_rel[1, 0]), float(R_rel[0, 0]))
        return int(round(angle_rad / (0.5 * math.pi))) % 4
    return 0


class SharedDINOv3Encoder:
    """
    Single frozen DINOv3 backbone serving BOTH Stage 1 (global CLS / Mask-RoI descriptors)
    and Stage 2 (intermediate block-19 dense patch features) in BF16.

    Exposes `.extract(images)` compatible with `DenseDINOv3` so it plugs directly into
    `TemplateBank`, `PoseEstimator`, and `BatchedPoseEstimator` without duplicating GPU VRAM.
    """

    patch_size = PATCH

    def __init__(
        self,
        repo_dir: str = "./dinov3_repo",
        model_name: str = "dinov3_vitl16",
        weights: str = "./dinov3_repo/weights/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth",
        layers: Tuple[int, ...] = (19,),
        device: str = "cuda",
        chunk_size: int = 32,
        amp: bool = True,
        existing_model=None,
    ):
        self.model_name = model_name
        self.layers = tuple(int(l) for l in layers)
        self.device = torch.device(device)
        self.chunk_size = int(chunk_size)
        self.amp = bool(amp)
        if existing_model is not None:
            self.model = existing_model.eval().to(self.device).requires_grad_(False)
        else:
            model = torch.hub.load(repo_dir, model_name, source="local", weights=weights)
            # Mandatory eval() to prevent RoPE coordinate jitter in DINOv3
            self.model = model.eval().to(self.device).requires_grad_(False)
        self.last_timers: Dict[str, float] = {}

    @property
    def name(self) -> str:
        return f"{self.model_name}_L" + "-".join(str(l) for l in self.layers)

    @property
    def dim(self) -> int:
        return self.model.embed_dim * len(self.layers)

    @property
    def cls_dim(self) -> int:
        return int(self.model.embed_dim)

    @torch.no_grad()
    def extract(self, images: torch.Tensor) -> torch.Tensor:
        """
        Dense patch feature extraction (drop-in compatible with `DenseDINOv3.extract`).
        images: (B, 3, H, W) normalized float32 tensor (H, W multiples of 16).
        Returns: (B, N, C) L2-normalized float32 patch features.
        """
        B, _, H, W = images.shape
        num_patches = (H // PATCH) * (W // PATCH)
        if B == 0:
            return torch.zeros((0, num_patches, self.dim), dtype=torch.float32, device=self.device)
        use_amp = self.amp and self.device.type == "cuda"
        outputs = []
        chunk = max(1, self.chunk_size * 448 * 448 // max(H * W, 1))
        for start in range(0, B, chunk):
            x = images[start : start + chunk].to(self.device, dtype=torch.float32, non_blocking=True)
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_amp):
                layer_feats = self.model.get_intermediate_layers(
                    x, n=list(self.layers), reshape=False, norm=True
                )
            feats = torch.cat([F.normalize(f.float(), dim=-1) for f in layer_feats], dim=-1)
            outputs.append(F.normalize(feats, dim=-1))
        return torch.cat(outputs, dim=0)

    @torch.no_grad()
    def extract_cls(self, images: torch.Tensor) -> torch.Tensor:
        """
        BF16 CLS-token extraction for 224x224 masked proposal or template batches.
        Returns (B, D) L2-normalized float32 descriptors.
        """
        B = images.shape[0]
        if B == 0:
            return torch.zeros((0, self.cls_dim), dtype=torch.float32, device=self.device)
        use_amp = self.amp and self.device.type == "cuda"
        outs = []
        for start in range(0, B, self.chunk_size):
            x = images[start : start + self.chunk_size].to(
                self.device, dtype=torch.float32, non_blocking=True
            )
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_amp):
                out = self.model(x)
                if isinstance(out, dict):
                    out = out["x_norm_clstoken"]
            outs.append(F.normalize(out.float(), dim=-1))
        return torch.cat(outs, dim=0)

    @torch.no_grad()
    def extract_proposals_cls(
        self,
        image_rgb: np.ndarray,
        masks: torch.Tensor,
        boxes: torch.Tensor,
        proposal_size: int = 224,
    ) -> torch.Tensor:
        """Vectorized GPU crop + BF16 CLS extraction for Stage 1 proposals."""
        on_cuda = self.device.type == "cuda"
        if on_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        rgb_chw = normalize_rgb(torch.from_numpy(np.ascontiguousarray(image_rgb)).to(self.device))
        crops = batch_crop_resize_pad(rgb_chw, masks.to(self.device), boxes.to(self.device), proposal_size)
        if on_cuda:
            torch.cuda.synchronize()
        t_crop = time.perf_counter() - t0
        t1 = time.perf_counter()
        feats = self.extract_cls(crops)
        if on_cuda:
            torch.cuda.synchronize()
        self.last_timers = {
            "dino_crop_gpu": t_crop,
            "dino_cls_bf16": time.perf_counter() - t1,
        }
        return feats

    @torch.no_grad()
    def extract_whole_image_roi_descriptors(
        self,
        image_rgb: np.ndarray,
        masks: torch.Tensor,
        grid_size: Tuple[int, int] = (448, 592),
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Single-forward whole-image feature extraction + Mask-RoI pooling.
        Runs DINOv3 ONCE on the resized full image (grid_size must be multiples of 16),
        returning:
          - roi_descs: (N, D) L2-normalized pooled final-layer patch descriptors per proposal
          - dense_map: (Gh, Gw, C) intermediate-layer patch map usable for fast downstream tasks
        """
        H_g, W_g = int(grid_size[0]), int(grid_size[1])
        assert H_g % PATCH == 0 and W_g % PATCH == 0
        Gh, Gw = H_g // PATCH, W_g // PATCH
        on_cuda = self.device.type == "cuda"
        use_amp = self.amp and on_cuda

        if on_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        rgb_chw = normalize_rgb(torch.from_numpy(np.ascontiguousarray(image_rgb)).to(self.device))
        x = F.interpolate(rgb_chw.unsqueeze(0), size=(H_g, W_g), mode="bilinear", align_corners=False)

        last_idx = len(self.model.blocks) - 1
        req_layers = sorted(set(list(self.layers) + [last_idx]))
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_amp):
            feats_list = self.model.get_intermediate_layers(x, n=req_layers, reshape=False, norm=True)
        layer_map = {idx: f[0].float() for idx, f in zip(req_layers, feats_list)}

        # Final-layer patch tokens for semantic Mask-RoI classification
        sem_tokens = F.normalize(layer_map[last_idx], dim=-1)  # (Gh*Gw, D)
        # Intermediate-layer dense map for geometry
        geo_tokens = torch.cat([F.normalize(layer_map[l], dim=-1) for l in self.layers], dim=-1)
        geo_tokens = F.normalize(geo_tokens, dim=-1).view(Gh, Gw, -1)

        N = len(masks)
        if N == 0:
            roi_descs = torch.zeros((0, self.cls_dim), dtype=torch.float32, device=self.device)
        else:
            m_down = F.interpolate(
                masks.to(self.device).unsqueeze(1).float(), size=(Gh, Gw), mode="area"
            ).reshape(N, Gh * Gw)
            weights = m_down / m_down.sum(dim=1, keepdim=True).clamp(min=1e-6)
            roi_descs = F.normalize(weights @ sem_tokens, dim=-1)

        if on_cuda:
            torch.cuda.synchronize()
        self.last_timers = {"dino_whole_img_roi": time.perf_counter() - t0}
        return roi_descs, geo_tokens

    @torch.no_grad()
    def extract_template_roi_descriptors(
        self,
        templates_bchw: torch.Tensor,
        masks_b1hw: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute Mask-RoI pooled final-layer patch descriptors for templates (matching
        `extract_whole_image_roi_descriptors` representation space).
        """
        B, _, H, W = templates_bchw.shape
        Gh, Gw = H // PATCH, W // PATCH
        last_idx = len(self.model.blocks) - 1
        use_amp = self.amp and self.device.type == "cuda"
        outs = []
        for s in range(0, B, self.chunk_size):
            x = templates_bchw[s : s + self.chunk_size].to(self.device, dtype=torch.float32)
            m = masks_b1hw[s : s + self.chunk_size].to(self.device, dtype=torch.float32)
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_amp):
                tok = self.model.get_intermediate_layers(x, n=[last_idx], reshape=False, norm=True)[0]
            tok = F.normalize(tok.float(), dim=-1)  # (b, Gh*Gw, D)
            mw = F.interpolate(m, size=(Gh, Gw), mode="area").reshape(len(x), Gh * Gw)
            mw = mw / mw.sum(dim=1, keepdim=True).clamp(min=1e-6)
            pooled = torch.einsum("bn,bnd->bd", mw, tok)
            outs.append(F.normalize(pooled, dim=-1))
        return torch.cat(outs, dim=0)

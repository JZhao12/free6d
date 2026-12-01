"""
Direction A (Part 1): GPU-only Fast Automatic Mask Generator & Online SAM 2 Memory Tracker.

Eliminates the two dominant Stage-1 latency bottlenecks measured on RTX 3090:
1. `SAM2AutomaticMaskGenerator` 32x32 sequential decoding + GPU->CPU->GPU RLE serialization
   round-trip (`mask_to_rle_pytorch` -> `rle_to_mask` -> `torch.from_numpy().to(device)`),
   which consumes 67.7%-87.7% of Stage-1 time (990-1409 ms/image).
2. Re-running full-frame proposal generation on every frame of a robotic video stream instead
   of reusing SAM 2's native temporal memory attention (`SAM2Base.track_step`).
"""
import collections
import logging
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.ops import batched_nms

from sam2.sam2_image_predictor import SAM2ImagePredictor
from sam2.utils.amg import (
    batched_mask_to_box,
    build_point_grid,
    calculate_stability_score,
)


def _gpu_preprocess_sam2(image_rgb: np.ndarray, image_size: int, device: torch.device) -> torch.Tensor:
    """Fast GPU resize + ImageNet normalization matching SAM2Transforms (1, 3, S, S)."""
    mean = torch.tensor((0.485, 0.456, 0.406), device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225), device=device, dtype=torch.float32).view(1, 3, 1, 1)
    img_t = torch.from_numpy(np.ascontiguousarray(image_rgb)).to(device, non_blocking=True)
    img_t = img_t.permute(2, 0, 1).unsqueeze(0).float() / 255.0
    if img_t.shape[-2:] != (image_size, image_size):
        img_t = F.interpolate(img_t, size=(image_size, image_size), mode="bilinear", align_corners=False)
    return (img_t - mean) / std


def estimate_table_foreground_mask(
    depth_mm: np.ndarray,
    z_min_mm: float = 150.0,
    z_max_mm: float = 2000.0,
    plane_margin_mm: float = 12.0,
    ransac_iters: int = 80,
) -> np.ndarray:
    """
    Lightweight RANSAC plane removal on a workspace depth map (mm) to extract foreground
    object pixels for sparse point-prompt pruning on keyframes.
    """
    valid = np.isfinite(depth_mm) & (depth_mm >= z_min_mm) & (depth_mm <= z_max_mm)
    ys, xs = np.nonzero(valid)
    if len(xs) < 64:
        return valid

    # Subsample deterministically for fast plane fitting
    stride = max(1, len(xs) // 2000)
    sx = xs[::stride].astype(np.float64)
    sy = ys[::stride].astype(np.float64)
    sz = depth_mm[ys[::stride], xs[::stride]].astype(np.float64)
    pts = np.stack([sx, sy, sz], axis=1)

    rng = np.random.RandomState(42)
    best_inliers = -1
    best_plane = None
    n = len(pts)
    for _ in range(ransac_iters):
        idx = rng.choice(n, size=3, replace=False)
        p0, p1, p2 = pts[idx[0]], pts[idx[1]], pts[idx[2]]
        normal = np.cross(p1 - p0, p2 - p0)
        norm = np.linalg.norm(normal)
        if norm < 1e-6 or abs(normal[2]) / norm < 0.25:
            continue
        normal /= norm
        if normal[2] < 0:
            normal = -normal
        d = -np.dot(normal, p0)
        dist = np.abs(pts @ normal + d)
        count = int((dist < plane_margin_mm).sum())
        if count > best_inliers:
            best_inliers = count
            best_plane = (normal, d)

    if best_plane is None:
        return valid

    normal, d = best_plane
    # Foreground objects are closer to the camera (smaller Z than the table plane)
    z_plane = -(normal[0] * xs + normal[1] * ys + d) / (normal[2] + 1e-9)
    above = (z_plane - depth_mm[ys, xs]) > plane_margin_mm
    fg = np.zeros_like(valid, dtype=bool)
    fg[ys[above], xs[above]] = True
    return fg


class FastGPUAMG:
    """
    Zero-RLE GPU-resident Automatic Mask Generator for SAM 2.1.

    Key changes vs `CustomSam2AutomaticMaskGenerator`:
    - Runs image encoder + mask decoder under `torch.autocast(..., dtype=bfloat16)`.
    - Keeps masks strictly on GPU as `torch.BoolTensor` (eliminating `mask_to_rle_pytorch`
      Python loops, `rle_to_mask` CPU decoding, and CPU->GPU tensor re-uploads).
    - Supports larger `points_per_batch` (default 256), configurable `points_per_side`,
      and optional RGB-D foreground point pruning so empty background/table pixels are skipped.
    """

    def __init__(
        self,
        sam_model,
        points_per_side: int = 16,
        points_per_batch: int = 256,
        pred_iou_thresh: float = 0.8,
        stability_score_thresh: float = 0.85,
        stability_score_offset: float = 1.0,
        mask_threshold: float = 0.0,
        box_nms_thresh: float = 0.7,
        multimask_output: bool = True,
        segmentor_width_size: Optional[int] = 640,
        amp: bool = True,
    ):
        self.predictor = SAM2ImagePredictor(sam_model, mask_threshold=mask_threshold)
        self.points_per_side = int(points_per_side)
        self.points_per_batch = int(points_per_batch)
        self.pred_iou_thresh = float(pred_iou_thresh)
        self.stability_score_thresh = float(stability_score_thresh)
        self.stability_score_offset = float(stability_score_offset)
        self.mask_threshold = float(mask_threshold)
        self.box_nms_thresh = float(box_nms_thresh)
        self.multimask_output = bool(multimask_output)
        self.segmentor_width_size = segmentor_width_size
        self.amp = bool(amp)
        self.point_grid = build_point_grid(self.points_per_side)  # (P, 2) in [0, 1]
        self.last_timers: Dict[str, float] = {}

    @property
    def device(self) -> torch.device:
        return self.predictor.device

    @torch.no_grad()
    def generate_masks(
        self,
        image: np.ndarray,
        fg_mask: Optional[np.ndarray] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        image: (H, W, 3) uint8 RGB.
        fg_mask: optional (H, W) bool foreground mask (e.g. from depth table removal) used to
                 prune background grid prompts.
        Returns {"masks": BoolTensor[N, H, W], "boxes": FloatTensor[N, 4] half-open xyxy,
                 "iou_preds": FloatTensor[N]}.
        """
        dev = self.device
        on_cuda = dev.type == "cuda"
        use_amp = self.amp and on_cuda

        def _sync():
            if on_cuda:
                torch.cuda.synchronize()

        orig_h, orig_w = image.shape[:2]
        work_img = image
        work_fg = fg_mask
        if self.segmentor_width_size is not None and orig_w != int(self.segmentor_width_size):
            new_w = int(self.segmentor_width_size)
            new_h = int(new_w * orig_h / orig_w)
            work_img = cv2.resize(image, (new_w, new_h))
            if fg_mask is not None:
                work_fg = cv2.resize(
                    fg_mask.astype(np.uint8), (new_w, new_h), interpolation=cv2.INTER_NEAREST
                ) > 0
        cur_h, cur_w = work_img.shape[:2]

        _sync()
        t0 = time.perf_counter()
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
            self.predictor.set_image(work_img)
        _sync()
        t_enc = time.perf_counter() - t0

        points_scale = np.array([[cur_w, cur_h]], dtype=np.float32)
        pts_np = self.point_grid * points_scale  # (P, 2) (x, y)
        if work_fg is not None and work_fg.any():
            px = np.clip(pts_np[:, 0].astype(np.int64), 0, cur_w - 1)
            py = np.clip(pts_np[:, 1].astype(np.int64), 0, cur_h - 1)
            keep_pts = work_fg[py, px]
            if keep_pts.sum() >= 4:
                pts_np = pts_np[keep_pts]

        all_masks = []
        all_boxes = []
        all_ious = []

        _sync()
        t1 = time.perf_counter()
        pts_all = torch.as_tensor(pts_np, dtype=torch.float32, device=dev)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
            for start in range(0, len(pts_all), self.points_per_batch):
                pts = pts_all[start : start + self.points_per_batch]
                in_pts = self.predictor._transforms.transform_coords(
                    pts, normalize=True, orig_hw=(cur_h, cur_w)
                )
                in_labels = torch.ones(in_pts.shape[0], dtype=torch.int, device=dev)
                masks_logits, iou_preds, _ = self.predictor._predict(
                    in_pts[:, None, :],
                    in_labels[:, None],
                    multimask_output=self.multimask_output,
                    return_logits=True,
                )
                masks_logits = masks_logits.flatten(0, 1)  # (K, h, w)
                iou_preds = iou_preds.flatten(0, 1).float()

                if self.pred_iou_thresh > 0.0:
                    keep = iou_preds > self.pred_iou_thresh
                    if not bool(keep.any()):
                        continue
                    masks_logits = masks_logits[keep]
                    iou_preds = iou_preds[keep]

                if self.stability_score_thresh > 0.0:
                    stab = calculate_stability_score(
                        masks_logits.float(), self.mask_threshold, self.stability_score_offset
                    )
                    keep = stab >= self.stability_score_thresh
                    if not bool(keep.any()):
                        continue
                    masks_logits = masks_logits[keep]
                    iou_preds = iou_preds[keep]

                masks_bin = masks_logits > self.mask_threshold
                # Filter empty masks before computing boxes
                non_empty = masks_bin.flatten(1).any(dim=1)
                if not bool(non_empty.any()):
                    continue
                masks_bin = masks_bin[non_empty]
                iou_preds = iou_preds[non_empty]
                boxes = batched_mask_to_box(masks_bin).float()
                all_masks.append(masks_bin)
                all_boxes.append(boxes)
                all_ious.append(iou_preds)

        self.predictor.reset_predictor()

        if not all_masks:
            _sync()
            self.last_timers = {"sam2_encode": t_enc, "sam2_decode_gpu": time.perf_counter() - t1}
            return {
                "masks": torch.zeros((0, orig_h, orig_w), dtype=torch.bool, device=dev),
                "boxes": torch.zeros((0, 4), dtype=torch.float32, device=dev),
                "iou_preds": torch.zeros((0,), dtype=torch.float32, device=dev),
            }

        masks = torch.cat(all_masks, dim=0)
        boxes = torch.cat(all_boxes, dim=0)
        ious = torch.cat(all_ious, dim=0)

        keep_nms = batched_nms(
            boxes,
            ious,
            torch.zeros(len(boxes), dtype=torch.long, device=dev),
            iou_threshold=self.box_nms_thresh,
        )
        masks = masks[keep_nms]
        boxes = boxes[keep_nms]
        ious = ious[keep_nms]

        # batched_mask_to_box returns inclusive [x1, y1, x2, y2]; convert to half-open
        boxes = boxes.clone()
        boxes[:, 2] = torch.clamp(boxes[:, 2] + 1.0, 0, cur_w)
        boxes[:, 3] = torch.clamp(boxes[:, 3] + 1.0, 0, cur_h)

        if (cur_h, cur_w) != (orig_h, orig_w):
            masks = (
                F.interpolate(
                    masks.unsqueeze(1).float(),
                    size=(orig_h, orig_w),
                    mode="bilinear",
                    align_corners=False,
                )[:, 0]
                > 0.5
            )
            scale_x = orig_w / float(cur_w)
            scale_y = orig_h / float(cur_h)
            boxes[:, [0, 2]] = torch.clamp(boxes[:, [0, 2]] * scale_x, 0, orig_w)
            boxes[:, [1, 3]] = torch.clamp(boxes[:, [1, 3]] * scale_y, 0, orig_h)

        _sync()
        t_dec = time.perf_counter() - t1
        self.last_timers = {
            "sam2_encode": t_enc,
            "sam2_decode_gpu": t_dec,
            "n_points": float(len(pts_all)),
        }
        return {"masks": masks, "boxes": boxes, "iou_preds": ious}


class SAM2StreamingTracker:
    """
    Online multi-object streaming mask tracker using SAM 2's native video memory attention
    (`SAM2Base.track_step`) with bounded O(1) GPU memory and automatic drift detection.

    - Keyframe initialization (`init_tracks`): encodes initial masks for M objects in a single
      batched GPU pass into `cond_frame_outputs[0]`.
    - Streaming step (`track_frame`): runs `forward_image` ONCE in BF16, expands features to B=M,
      runs a single batched `track_step`, and returns GPU masks + object presence logits.
    - Rolling memory window retains conditioning frame + last `max_non_cond_mem` frames so memory
      footprint stays constant over unbounded robot runtimes.
    """

    def __init__(
        self,
        sam_model,
        amp: bool = True,
        max_non_cond_mem: int = 3,
        min_obj_logit: float = -1.0,
        min_area_ratio: float = 0.15,
    ):
        self.model = sam_model
        self.amp = bool(amp)
        self.max_non_cond_mem = int(max(1, max_non_cond_mem))
        self.min_obj_logit = float(min_obj_logit)
        self.min_area_ratio = float(min_area_ratio)
        self.device = sam_model.device
        self.image_size = int(sam_model.image_size)

        self.reset()

    def reset(self):
        self.frame_idx: int = -1
        self.track_meta: List[Dict] = []
        self.init_areas: Optional[torch.Tensor] = None
        self.output_dict: Dict[str, Dict[int, Dict]] = {
            "cond_frame_outputs": {},
            "non_cond_frame_outputs": {},
        }
        self._maskmem_pos_enc = None
        self.last_timers: Dict[str, float] = {}

    @property
    def is_initialized(self) -> bool:
        return len(self.track_meta) > 0 and len(self.output_dict["cond_frame_outputs"]) > 0

    def _encode_image(self, image_rgb: np.ndarray, batch_size: int):
        img_t = _gpu_preprocess_sam2(image_rgb, self.image_size, self.device)
        backbone_out = self.model.forward_image(img_t)
        expanded = {
            "backbone_fpn": [f.expand(batch_size, -1, -1, -1) for f in backbone_out["backbone_fpn"]],
            "vision_pos_enc": [p.expand(batch_size, -1, -1, -1) for p in backbone_out["vision_pos_enc"]],
        }
        _, vision_feats, vision_pos_embeds, feat_sizes = self.model._prepare_backbone_features(expanded)
        return vision_feats, vision_pos_embeds, feat_sizes

    def _compact(self, current_out: Dict) -> Dict:
        pos_enc = current_out["maskmem_pos_enc"]
        if pos_enc is not None:
            if self._maskmem_pos_enc is None:
                self._maskmem_pos_enc = [x[0:1].clone() for x in pos_enc]
            B = pos_enc[0].size(0)
            pos_enc = [x.expand(B, -1, -1, -1) for x in self._maskmem_pos_enc]
        maskmem_feats = current_out["maskmem_features"]
        if maskmem_feats is not None and self.amp and self.device.type == "cuda":
            maskmem_feats = maskmem_feats.to(torch.bfloat16)
        return {
            "maskmem_features": maskmem_feats,
            "maskmem_pos_enc": pos_enc,
            "pred_masks": current_out["pred_masks"],
            "obj_ptr": current_out["obj_ptr"],
            "object_score_logits": current_out["object_score_logits"],
        }

    def _prune_memory(self):
        non_cond = self.output_dict["non_cond_frame_outputs"]
        if len(non_cond) <= self.max_non_cond_mem:
            return
        cutoff = self.frame_idx - self.max_non_cond_mem
        for k in [k for k in non_cond if k < cutoff]:
            del non_cond[k]

    @torch.no_grad()
    def init_tracks(
        self,
        image_rgb: np.ndarray,
        masks: torch.Tensor,
        meta: List[Dict],
    ) -> Dict[str, torch.Tensor]:
        """
        Initialize streaming tracker on a keyframe.
        masks: (M, H, W) bool tensor on GPU or CPU.
        meta: list of M dicts (e.g. {"track_id", "obj_id", "score"}).
        """
        self.reset()
        M = len(meta)
        orig_h, orig_w = image_rgb.shape[:2]
        if M == 0:
            return {
                "masks": torch.zeros((0, orig_h, orig_w), dtype=torch.bool, device=self.device),
                "boxes": torch.zeros((0, 4), dtype=torch.float32, device=self.device),
                "obj_logits": torch.zeros((0,), dtype=torch.float32, device=self.device),
                "valid_tracks": torch.zeros((0,), dtype=torch.bool, device=self.device),
            }

        on_cuda = self.device.type == "cuda"
        use_amp = self.amp and on_cuda
        if on_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        masks_gpu = masks.to(self.device).bool()
        mask_in = F.interpolate(
            masks_gpu.unsqueeze(1).float(),
            size=(self.image_size, self.image_size),
            mode="bilinear",
            align_corners=False,
        )
        # Convert binary mask to SAM logit-like scale when feeding as dense mask input
        mask_in_bin = (mask_in > 0.5).float()

        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_amp):
            vision_feats, vision_pos, feat_sizes = self._encode_image(image_rgb, M)
            current_out = self.model.track_step(
                frame_idx=0,
                is_init_cond_frame=True,
                current_vision_feats=vision_feats,
                current_vision_pos_embeds=vision_pos,
                feat_sizes=feat_sizes,
                point_inputs=None,
                mask_inputs=mask_in_bin,
                output_dict=self.output_dict,
                num_frames=1,
                track_in_reverse=False,
                run_mem_encoder=True,
            )

        self.frame_idx = 0
        self.track_meta = [dict(m) for m in meta]
        self.init_areas = masks_gpu.flatten(1).sum(dim=1).float().clamp(min=1.0)
        self.output_dict["cond_frame_outputs"][0] = self._compact(current_out)

        if on_cuda:
            torch.cuda.synchronize()
        self.last_timers = {"sam2_init_track": time.perf_counter() - t0}

        boxes = batched_mask_to_box(masks_gpu).float()
        boxes[:, 2] = torch.clamp(boxes[:, 2] + 1.0, 0, orig_w)
        boxes[:, 3] = torch.clamp(boxes[:, 3] + 1.0, 0, orig_h)
        logits = current_out["object_score_logits"].reshape(-1).float()
        return {
            "masks": masks_gpu,
            "boxes": boxes,
            "obj_logits": logits,
            "valid_tracks": torch.ones(M, dtype=torch.bool, device=self.device),
        }

    @torch.no_grad()
    def track_frame(self, image_rgb: np.ndarray) -> Dict[str, torch.Tensor]:
        """Propagate all M tracked objects to the next video frame in ONE GPU pass."""
        assert self.is_initialized, "Call init_tracks() on a keyframe before track_frame()."
        M = len(self.track_meta)
        orig_h, orig_w = image_rgb.shape[:2]
        on_cuda = self.device.type == "cuda"
        use_amp = self.amp and on_cuda

        if on_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        next_idx = self.frame_idx + 1
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_amp):
            vision_feats, vision_pos, feat_sizes = self._encode_image(image_rgb, M)
            if on_cuda:
                torch.cuda.synchronize()
            t_enc = time.perf_counter() - t0
            t1 = time.perf_counter()
            current_out = self.model.track_step(
                frame_idx=next_idx,
                is_init_cond_frame=False,
                current_vision_feats=vision_feats,
                current_vision_pos_embeds=vision_pos,
                feat_sizes=feat_sizes,
                point_inputs=None,
                mask_inputs=None,
                output_dict=self.output_dict,
                num_frames=next_idx + 1,
                track_in_reverse=False,
                run_mem_encoder=True,
            )

        self.frame_idx = next_idx
        self.output_dict["non_cond_frame_outputs"][next_idx] = self._compact(current_out)
        self._prune_memory()

        # Upsample low-res mask logits directly on GPU -> (M, orig_h, orig_w)
        low_res = current_out["pred_masks"].float()  # (M, 1, 256, 256)
        up = F.interpolate(low_res, size=(orig_h, orig_w), mode="bilinear", align_corners=False)[:, 0]
        masks_bin = up > 0.0
        logits = current_out["object_score_logits"].reshape(-1).float()
        areas = masks_bin.flatten(1).sum(dim=1).float()
        valid_tracks = (logits > self.min_obj_logit) & (areas >= self.init_areas * self.min_area_ratio)

        boxes = torch.zeros((M, 4), dtype=torch.float32, device=self.device)
        non_empty = areas > 0
        if bool(non_empty.any()):
            b_ne = batched_mask_to_box(masks_bin[non_empty]).float()
            b_ne[:, 2] = torch.clamp(b_ne[:, 2] + 1.0, 0, orig_w)
            b_ne[:, 3] = torch.clamp(b_ne[:, 3] + 1.0, 0, orig_h)
            boxes[non_empty] = b_ne

        if on_cuda:
            torch.cuda.synchronize()
        t_mem = time.perf_counter() - t1
        self.last_timers = {
            "sam2_track_encode": t_enc,
            "sam2_track_mem": t_mem,
            "sam2_track_total": t_enc + t_mem,
        }
        return {
            "masks": masks_bin,
            "boxes": boxes,
            "obj_logits": logits,
            "valid_tracks": valid_tracks,
            "needs_reinit": bool((~valid_tracks).any()),
        }

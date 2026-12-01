"""
Unified BOP-Free Custom Multi-Object 6D Pose Pipeline (Stage 1 + Stage 2 in memory).

Fixes all three engineering gaps identified in the Free6D codebase audit:
1. Unifies `inference_custom.py` (which only supported single-object 2D segmentation) with
   Stage 2 6D pose estimation in one zero-disk-JSON in-memory pipeline.
2. Enforces explicit physical CAD units (`unit="mm"` or `"m"`) — completely eliminating the
   `--unit auto` bug in `src/poses/pyrender.py` that mis-scaled parts < ~29 mm by 1000x.
3. Natively supports Direction A (FastGPUAMG + SAM2StreamingTracker + BatchedPoseEstimator),
   Direction B (automatic CAD symmetry discovery + depth-silhouette decoupled refinement),
   Direction C (metallic/specular multi-lighting bank + highlight weighting), and
   Direction D (training-free uncertainty quantification).
"""
import math
import os
import os.path as osp
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
import pyrender
import torch
import torch.nn.functional as F
import trimesh
from torchvision.ops import batched_nms

from src.next.batched_refiner import BatchedPoseConfig, BatchedPoseEstimator
from src.next.decoupled_refine import (
    DecoupledRefineConfig,
    DepthSilhouetteDecoupledRefiner,
    filter_stage1_detections,
)
from src.next.fast_sam2 import FastGPUAMG, SAM2StreamingTracker, estimate_table_foreground_mask
from src.next.gl_context import get_shared_offscreen_renderer
from src.next.shared_features import SharedDINOv3Encoder
from src.next.specular_matching import (
    SpecularRobustMatcher,
    compute_mask_shape_descriptor,
    rerank_stage1_with_shape,
)
from src.next.specular_render import (
    SPECULAR_LIGHT_RIGS,
    detect_specular_highlights,
    suppress_specular_for_sam2,
)
from src.next.symmetry import SymmetryGroupManager
from src.next.uncertainty import TrainingFreePoseUncertainty
from src.pose.geometry import (
    PATCH,
    backproject_to_model,
    box_to_square_crop,
    crop_resize,
    mask_to_box,
    normalize_rgb,
    patch_pool_xyz,
)
from src.pose.render import _rotation_from_z_to, disable_msaa
from src.pose.templates import RENDER_SIZE, get_view_rotations
from src.utils.trimesh_utils import as_mesh


@dataclass
class CustomObjectSpec:
    obj_id: int
    name: str
    mesh_path: str
    unit: str = "mm"  # MUST be explicit: "mm" or "m" (never "auto")
    metallic: bool = False
    metallic_factor: float = 0.80
    roughness_factor: float = 0.25
    override_gray: Optional[float] = None


class CustomObjectRenderer:
    """
    Single-context pyrender renderer for arbitrary custom CAD files with explicit unit handling.
    Compatible with `BatchedPoseEstimator` / `DepthSilhouetteDecoupledRefiner`.
    """

    def __init__(self, specs: List[CustomObjectSpec]):
        disable_msaa()
        self.specs = {int(s.obj_id): s for s in specs}
        self._meshes: Dict[int, Tuple[pyrender.Mesh, Dict]] = {}
        self._trimeshes_mm: Dict[int, trimesh.Trimesh] = {}
        self._scene = None
        self._camera = None
        self._light = None
        self._light_node = None
        self._nodes: Dict[int, object] = {}
        self._visible_id = None
        self._renderer = None
        self._renderer_hw = None
        self._cam_pose = np.diag([1.0, -1.0, -1.0, 1.0])

    def _load(self, obj_id: int):
        oid = int(obj_id)
        if oid in self._meshes:
            return self._meshes[oid]
        spec = self.specs[oid]
        if spec.unit not in ("mm", "m"):
            raise ValueError(f"Explicit unit 'mm' or 'm' required for {spec.name}, got {spec.unit!r}")
        mesh = as_mesh(trimesh.load_mesh(spec.mesh_path))
        if spec.unit == "m":
            mesh.apply_scale(1000.0)
        # Keep a clean mm-scale copy for grasp synthesis, symmetry discovery, and bbox projection
        mesh_mm = mesh.copy()
        self._trimeshes_mm[oid] = mesh_mm
        centroid = np.asarray(mesh_mm.bounding_box.centroid, dtype=np.float64).copy()
        extents = np.asarray(mesh_mm.extents, dtype=np.float64).copy()
        diameter = float(np.linalg.norm(extents))
        info = {"centroid": centroid, "extents": extents, "diameter": diameter, "name": spec.name}

        mesh_m = mesh_mm.copy()
        mesh_m.apply_scale(0.001)  # mm -> m for pyrender
        if spec.metallic:
            mat = pyrender.MetallicRoughnessMaterial(
                baseColorFactor=[0.68, 0.70, 0.73, 1.0],
                metallicFactor=spec.metallic_factor,
                roughnessFactor=spec.roughness_factor,
            )
            py_mesh = pyrender.Mesh.from_trimesh(mesh_m, material=mat, smooth=True)
        elif spec.override_gray is not None:
            g = float(spec.override_gray)
            mesh_m.visual.face_colors = np.ones((len(mesh_m.faces), 3)) * g
            mesh_m.visual.vertex_colors = np.ones((len(mesh_m.vertices), 3)) * g
            py_mesh = pyrender.Mesh.from_trimesh(mesh_m, smooth=False)
        else:
            smooth = getattr(mesh_m.visual, "kind", None) != "face"
            py_mesh = pyrender.Mesh.from_trimesh(mesh_m, smooth=smooth)
        self._meshes[oid] = (py_mesh, info)
        return self._meshes[oid]

    def mesh_info(self, obj_id: int) -> Dict:
        return dict(self._load(obj_id)[1])

    def trimesh_mm(self, obj_id: int) -> trimesh.Trimesh:
        self._load(obj_id)
        return self._trimeshes_mm[int(obj_id)]

    def _ensure_scene(self):
        if self._scene is not None:
            return self._scene
        scene = pyrender.Scene(
            bg_color=np.array([0.0, 0.0, 0.0, 0.0]),
            ambient_light=np.array([0.15, 0.15, 0.15, 1.0]),
        )
        self._camera = pyrender.IntrinsicsCamera(fx=1.0, fy=1.0, cx=0.0, cy=0.0, znear=0.01, zfar=100000)
        scene.add(self._camera, pose=self._cam_pose)
        self._light = pyrender.SpotLight(
            color=np.ones(3), intensity=1.2, innerConeAngle=np.pi / 12.0, outerConeAngle=np.pi / 4.0
        )
        self._light_node = scene.add(self._light, pose=self._cam_pose)
        self._scene = scene
        return self._scene

    def _ensure_node(self, obj_id: int):
        oid = int(obj_id)
        if oid in self._nodes:
            return self._nodes[oid]
        py_mesh, _ = self._load(oid)
        scene = self._ensure_scene()
        py_mesh.is_visible = False
        self._nodes[oid] = scene.add(py_mesh, pose=np.eye(4), name=f"custom_{oid:06d}")
        return self._nodes[oid]

    def _show_only(self, obj_id: int):
        oid = int(obj_id)
        if self._visible_id == oid:
            return
        if self._visible_id is not None:
            self._meshes[self._visible_id][0].is_visible = False
        self._meshes[oid][0].is_visible = True
        self._visible_id = oid

    def _offscreen(self, hw: Tuple[int, int]):
        return get_shared_offscreen_renderer(hw)

    def render(self, obj_id: int, T_m2c: np.ndarray, K: np.ndarray, hw: Tuple[int, int], rig_idx: int = 0):
        T_m2c = np.asarray(T_m2c, dtype=np.float64)
        K = np.asarray(K, dtype=np.float64)
        mesh_node = self._ensure_node(obj_id)
        scene = self._ensure_scene()
        self._show_only(obj_id)

        self._camera.fx, self._camera.fy = float(K[0, 0]), float(K[1, 1])
        self._camera.cx, self._camera.cy = float(K[0, 2]) + 0.5, float(K[1, 2]) + 0.5
        t_m = T_m2c[:3, 3] / 1000.0
        dist = float(np.linalg.norm(t_m))
        self._camera.znear = min(0.02, max(1e-4, 0.15 * dist))

        pose = np.eye(4)
        pose[:3, :3] = T_m2c[:3, :3]
        pose[:3, 3] = t_m
        scene.set_pose(mesh_node, pose)

        direction = t_m / dist if dist >= 1e-9 else np.array([0.0, 0.0, 1.0])
        if rig_idx > 0:
            rig = SPECULAR_LIGHT_RIGS[rig_idx % len(SPECULAR_LIGHT_RIGS)]
            az_deg, el_deg, inten = rig["lights"][0]
            az, el = np.radians(az_deg), np.radians(el_deg)
            direction = np.array([np.cos(el) * np.sin(az), -np.sin(el), np.cos(el) * np.cos(az)])
            direction /= np.linalg.norm(direction)
            self._light.intensity = float(inten) * (dist / 0.4) ** 2
        else:
            self._light.intensity = 1.2 * (dist / 0.4) ** 2
        light_pose = np.eye(4)
        light_pose[:3, :3] = _rotation_from_z_to(direction) @ np.diag([1.0, -1.0, -1.0])
        scene.set_pose(self._light_node, light_pose)

        rgba, depth = self._offscreen(hw).render(scene, pyrender.constants.RenderFlags.RGBA)
        return np.ascontiguousarray(rgba[..., :3], dtype=np.uint8), (depth * 1000.0).astype(np.float32)

    def close(self):
        # Shared process-wide EGL renderer stays alive; only release scene references
        self._renderer = None
        self._scene = None
        self._nodes.clear()
        self._meshes.clear()
        self._visible_id = None


class InMemoryCustomTemplateBank:
    """
    Holds BOTH Stage-1 global CLS + shape descriptors AND Stage-2 dense patch features + 3D xyz
    for arbitrary custom CAD objects in memory.
    """

    def __init__(
        self,
        specs: List[CustomObjectSpec],
        extractor: SharedDINOv3Encoder,
        renderer: CustomObjectRenderer,
        views: str = "level0",
        crop_size: int = 448,
        crop_pad: float = 1.1,
        min_cover: float = 0.5,
        cls_size: int = 224,
        device: str = "cuda",
        specular_rigs: Tuple[int, ...] = (0,),
    ):
        self.specs = {int(s.obj_id): s for s in specs}
        self.obj_ids = [int(s.obj_id) for s in specs]
        self.extractor = extractor
        self.renderer = renderer
        self.views = views
        self.crop_size = int(crop_size)
        self.crop_pad = float(crop_pad)
        self.min_cover = float(min_cover)
        self.cls_size = int(cls_size)
        self.device = torch.device(device)
        self.specular_rigs = tuple(specular_rigs)
        self._banks: Dict[int, Dict] = {}
        self.cls_descriptors: Optional[torch.Tensor] = None  # (N_obj, T, D_cls)
        self.shape_descriptors: Optional[torch.Tensor] = None  # (N_obj, T, 8)

    @torch.no_grad()
    def onboard_all(self):
        cls_list = []
        shape_list = []
        for oid in self.obj_ids:
            bank = self._build(oid)
            self._banks[oid] = bank
            cls_list.append(bank["cls_feats"])
            shape_list.append(bank["shape_descs"])
        self.cls_descriptors = torch.stack(cls_list, dim=0)  # (N_obj, T, D_cls)
        self.shape_descriptors = torch.stack(shape_list, dim=0)  # (N_obj, T, 8)

    def get(self, obj_id: int) -> Dict:
        oid = int(obj_id)
        if oid not in self._banks:
            self._banks[oid] = self._build(oid)
        return self._banks[oid]

    @torch.no_grad()
    def _build(self, obj_id: int) -> Dict:
        info = self.renderer.mesh_info(obj_id)
        D = max(float(info["diameter"]), 1.0)
        centroid = info["centroid"]
        dist = 5.0 * D
        f = 0.9 * RENDER_SIZE * dist / D
        c = (RENDER_SIZE - 1) / 2.0
        K = np.array([[f, 0.0, c], [0.0, f, c], [0.0, 0.0, 1.0]], dtype=np.float64)
        rotations = get_view_rotations(self.views, rolls=1)
        T = len(rotations)
        poses = np.tile(np.eye(4), (T, 1, 1))
        for i, R in enumerate(rotations):
            poses[i, :3, :3] = R
            poses[i, :3, 3] = R @ (-centroid) + np.array([0.0, 0.0, dist])
        Ks = np.tile(K, (T, 1, 1))

        S = self.crop_size
        N = (S // PATCH) ** 2
        dev = self.device
        xyz = torch.zeros(T, N, 3, dtype=torch.float32, device=dev)
        valid = torch.zeros(T, N, dtype=torch.bool, device=dev)
        crops = torch.zeros(T, 3, dtype=torch.float64)
        crops[:, 2] = float(RENDER_SIZE)
        shape_descs = torch.zeros(T, 8, dtype=torch.float32, device=dev)

        rigs = self.specular_rigs if self.specs[obj_id].metallic else (0,)
        dense_inputs = {r: [] for r in rigs}
        cls_inputs = []
        kept = []

        for i in range(T):
            rgb, depth = self.renderer.render(obj_id, poses[i], K, (RENDER_SIZE, RENDER_SIZE), rig_idx=rigs[0])
            mask = depth > 0
            box = mask_to_box(mask)
            if box is None:
                continue
            left, top, side = box_to_square_crop(box, self.crop_pad)
            crops[i] = torch.tensor([left, top, side], dtype=torch.float64)
            shape_descs[i] = torch.from_numpy(compute_mask_shape_descriptor(mask)).to(dev)

            mask_t = torch.from_numpy(np.ascontiguousarray(mask)).to(dev)
            depth_t = torch.from_numpy(np.ascontiguousarray(depth)).to(dev)
            m_c = crop_resize(mask_t[None].float(), left, top, side, S)[0] > 0.5
            xyz_map, v = backproject_to_model(depth_t, K, poses[i, :3, :3], poses[i, :3, 3])
            xyz_c = crop_resize(xyz_map.permute(2, 0, 1), left, top, side, S, mode="nearest").permute(1, 2, 0)
            v_c = crop_resize(v[None].float(), left, top, side, S, mode="nearest")[0] > 0.5
            xyz_patch, cover = patch_pool_xyz(xyz_c, m_c & v_c)
            xyz[i] = xyz_patch
            valid[i] = cover >= self.min_cover

            img_t = normalize_rgb(torch.from_numpy(np.ascontiguousarray(rgb)).to(dev))
            dense_inputs[rigs[0]].append((crop_resize(img_t, left, top, side, S) * m_c[None].float()).cpu())
            # Match batch_crop_resize_pad exact pad=1.0 for Stage-1 CLS templates
            l_cls, t_cls, s_cls = box_to_square_crop(box, 1.0)
            m_cls = crop_resize(mask_t[None].float(), l_cls, t_cls, s_cls, self.cls_size)[0] > 0.5
            cls_inputs.append((crop_resize(img_t, l_cls, t_cls, s_cls, self.cls_size) * m_cls[None].float()).cpu())
            for r in rigs[1:]:
                rgbr, _ = self.renderer.render(obj_id, poses[i], K, (RENDER_SIZE, RENDER_SIZE), rig_idx=r)
                imgr = normalize_rgb(torch.from_numpy(np.ascontiguousarray(rgbr)).to(dev))
                dense_inputs[r].append((crop_resize(imgr, left, top, side, S) * m_c[None].float()).cpu())
            kept.append(i)

        feats = torch.zeros(T, N, self.extractor.dim, dtype=torch.float16, device=dev)
        cls_feats = torch.zeros(T, self.extractor.cls_dim, dtype=torch.float32, device=dev)
        if kept:
            kept_t = torch.tensor(kept, device=dev)
            rig_f = [self.extractor.extract(torch.stack(dense_inputs[r], dim=0)).to(dev) for r in rigs]
            mean_f = F.normalize(torch.stack(rig_f, dim=0).mean(dim=0), dim=-1)
            feats[kept_t] = mean_f.half()
            cls_out = self.extractor.extract_cls(torch.stack(cls_inputs, dim=0)).to(dev)
            cls_feats[kept_t] = cls_out

        return {
            "feats": feats,
            "cls_feats": cls_feats,
            "shape_descs": shape_descs,
            "valid": valid,
            "xyz": xyz,
            "poses": torch.from_numpy(poses),
            "K": torch.from_numpy(Ks),
            "crops": crops,
            "shared": False,
            "seg_iou": float("nan"),
            "n_truncated": 0,
        }


class UnifiedCustom6DPipeline:
    """
    End-to-end training-free 6D perception engine for arbitrary custom CAD objects,
    supporting single-frame keyframe detection + streaming video tracking + A/B/C/D modules.
    """

    def __init__(
        self,
        specs: List[CustomObjectSpec],
        sam_model,
        encoder: SharedDINOv3Encoder,
        pose_cfg: Optional[BatchedPoseConfig] = None,
        decoupled_cfg: Optional[DecoupledRefineConfig] = None,
        points_per_side: int = 16,
        conf_thresh: float = 0.35,
        nms_thresh: float = 0.25,
        use_specular_preprocess: bool = False,
        device: str = "cuda",
    ):
        self.specs = {int(s.obj_id): s for s in specs}
        self.device = torch.device(device)
        self.conf_thresh = float(conf_thresh)
        self.nms_thresh = float(nms_thresh)
        self.use_specular_preprocess = bool(use_specular_preprocess)

        self.renderer = CustomObjectRenderer(specs)
        self.encoder = encoder
        self.amg = FastGPUAMG(sam_model, points_per_side=points_per_side, points_per_batch=256)
        self.tracker = SAM2StreamingTracker(sam_model)

        self.symmetry = SymmetryGroupManager()
        for s in specs:
            mesh_mm = self.renderer.trimesh_mm(s.obj_id)
            self.symmetry.register_from_mesh(s.obj_id, np.asarray(mesh_mm.vertices))

        self.bank = InMemoryCustomTemplateBank(
            specs=specs,
            extractor=encoder,
            renderer=self.renderer,
            device=device,
            specular_rigs=(0, 1, 2) if use_specular_preprocess else (0,),
        )
        self.bank.onboard_all()

        self.decoupled = DepthSilhouetteDecoupledRefiner(decoupled_cfg or DecoupledRefineConfig())
        self.spec_matcher = SpecularRobustMatcher()
        self.uncertainty = TrainingFreePoseUncertainty(symmetry_manager=self.symmetry)

        cfg = pose_cfg or BatchedPoseConfig(
            n_hyp=3,
            refine_iters=2,
            use_symmetry_diversity=True,
            use_decoupled_refine=True,
            use_specular_weights=use_specular_preprocess,
            adaptive_thin_cover=True,
        )
        self.estimator = BatchedPoseEstimator(
            extractor=encoder,
            bank=self.bank,
            renderer=self.renderer,
            cfg=cfg,
            device=device,
            symmetry_manager=self.symmetry,
            decoupled_refiner=self.decoupled,
            specular_matcher=self.spec_matcher,
        )
        self._prev_poses: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        self._track_ids_meta: List[Dict] = []

    def reset_stream(self):
        self.tracker.reset()
        self._prev_poses.clear()
        self._track_ids_meta.clear()

    @torch.no_grad()
    def detect_and_estimate(
        self,
        rgb_uint8: np.ndarray,
        K: np.ndarray,
        depth_mm: Optional[np.ndarray] = None,
        use_streaming: bool = False,
        force_keyframe: bool = False,
        max_instances: int = 10,
        target_obj_id: Optional[int] = None,
    ) -> Dict:
        """
        Run full Stage 1 + Stage 2 + Uncertainty estimation on a frame.
        Returns {"detections": [...], "poses": [...], "uncertainties": [...], "timings": {...}, "keyframe": bool}.
        """
        t_start = time.perf_counter()
        sam_input = suppress_specular_for_sam2(rgb_uint8) if self.use_specular_preprocess else rgb_uint8
        H, W = rgb_uint8.shape[:2]

        is_keyframe = (not use_streaming) or force_keyframe or (not self.tracker.is_initialized)
        dets: List[Dict] = []
        timings: Dict[str, float] = {}

        if is_keyframe:
            fg_mask = estimate_table_foreground_mask(depth_mm) if depth_mm is not None else None
            props = self.amg.generate_masks(sam_input, fg_mask=fg_mask)
            timings.update(self.amg.last_timers)
            masks, boxes = props["masks"], props["boxes"]

            if len(masks) > 0:
                # Filter tiny, full-frame slabs, and off-table / background void masks
                img_area = float(H * W)
                areas = masks.flatten(1).sum(dim=1).float()
                keep_sz = (areas >= max(100.0, 3e-4 * img_area)) & (areas <= 0.65 * img_area)
                if fg_mask is not None and fg_mask.any():
                    fg_t = torch.from_numpy(fg_mask).to(self.device)
                    fg_ov = (masks & fg_t[None]).flatten(1).sum(dim=1).float() / areas.clamp(min=1.0)
                    keep_fg = fg_ov >= 0.45
                    if bool((keep_sz & keep_fg).any()):
                        keep_sz = keep_sz & keep_fg
                masks, boxes = masks[keep_sz], boxes[keep_sz]

            if len(masks) > 0:
                descs = self.encoder.extract_proposals_cls(rgb_uint8, masks, boxes)
                timings.update(self.encoder.last_timers)
                # (N_prop, N_obj, T)
                sim = torch.einsum("pd,otd->pot", descs, self.bank.cls_descriptors).clamp(0.0, 1.0)
                obj_scores, _ = rerank_stage1_with_shape(sim, masks, self.bank.shape_descriptors, shape_weight=0.0)

                # Physical 3D Scale Consistency Prior (eliminates CropResizePad scale erasure when depth is available!)
                if depth_mm is not None:
                    K_np = np.asarray(K, dtype=np.float64)
                    fx, fy = float(K_np[0, 0]), float(K_np[1, 1])
                    d_arr = np.asarray(depth_mm, dtype=np.float32)
                    cad_dias = np.array(
                        [float(self.renderer.mesh_info(oid)["diameter"]) for oid in self.bank.obj_ids],
                        dtype=np.float32,
                    )
                    scale_mult = np.ones((len(masks), len(self.bank.obj_ids)), dtype=np.float32)
                    boxes_np = boxes.detach().cpu().numpy()
                    for pi in range(len(masks)):
                        m_np = masks[pi].detach().cpu().numpy().astype(bool)
                        d_vals = d_arr[m_np]
                        d_vals = d_vals[(d_vals > 50.0) & np.isfinite(d_vals)]
                        if len(d_vals) < 16:
                            continue
                        z_med = float(np.median(d_vals))
                        bw = max(1.0, float(boxes_np[pi, 2] - boxes_np[pi, 0]))
                        bh = max(1.0, float(boxes_np[pi, 3] - boxes_np[pi, 1]))
                        obs_dia_mm = z_med * math.hypot(bw / fx, bh / fy)
                        ratios = obs_dia_mm / np.maximum(cad_dias, 1.0)
                        # Physically, observed 3D span can be smaller under occlusion (~0.35x) but never >> 1.4x CAD diameter
                        for oi, r in enumerate(ratios):
                            if r > 1.45 or r < 0.30:
                                scale_mult[pi, oi] = 0.15
                            elif r > 1.25:
                                scale_mult[pi, oi] = float(np.exp(-2.5 * (r - 1.25)))
                    obj_scores = obj_scores * torch.from_numpy(scale_mult).to(obj_scores.device)

                if target_obj_id is not None and int(target_obj_id) in self.bank.obj_ids:
                    t_idx = self.bank.obj_ids.index(int(target_obj_id))
                    best_scores = obj_scores[:, t_idx]
                    best_idx = torch.full((len(best_scores),), t_idx, dtype=torch.long, device=obj_scores.device)
                else:
                    best_scores, best_idx = obj_scores.max(dim=-1)
                keep = best_scores >= self.conf_thresh
                if bool(keep.any()):
                    masks_k = masks[keep]
                    boxes_k = boxes[keep]
                    scores_k = best_scores[keep]
                    cls_k = best_idx[keep]
                    keep_nms = batched_nms(boxes_k, scores_k, cls_k, self.nms_thresh)[:max_instances]
                    masks_f = masks_k[keep_nms]
                    scores_f = scores_k[keep_nms]
                    cls_f = cls_k[keep_nms]
                    meta_list = []
                    for tid, (m_t, sc, ci) in enumerate(zip(masks_f, scores_f.tolist(), cls_f.tolist())):
                        oid = self.bank.obj_ids[int(ci)]
                        m_np = m_t.detach().cpu().numpy().astype(bool)
                        dets.append({"track_id": tid, "obj_id": oid, "mask": m_np, "score": float(sc)})
                        meta_list.append({"track_id": tid, "obj_id": oid, "score": float(sc)})
                    dets = filter_stage1_detections(dets, (H, W), min_score=self.conf_thresh)
                    if use_streaming and dets:
                        kept_tids = {d["track_id"] for d in dets}
                        kept_masks = torch.stack(
                            [torch.from_numpy(d["mask"]) for d in dets], dim=0
                        ).to(self.device)
                        kept_meta = [m for m in meta_list if m["track_id"] in kept_tids]
                        self.tracker.init_tracks(sam_input, kept_masks, kept_meta)
                        self._track_ids_meta = kept_meta
                        self._prev_poses.clear()

            t_p0 = time.perf_counter()
            poses = self.estimator.estimate_image(rgb_uint8, K, dets, depth_mm=depth_mm, return_diagnostics=True)
            timings["pose_total"] = time.perf_counter() - t_p0
        else:
            tr_out = self.tracker.track_frame(sam_input)
            timings.update(self.tracker.last_timers)
            if tr_out["needs_reinit"]:
                return self.detect_and_estimate(
                    rgb_uint8, K, depth_mm=depth_mm, use_streaming=True, force_keyframe=True, max_instances=max_instances
                )
            for idx, m_meta in enumerate(self._track_ids_meta):
                if not bool(tr_out["valid_tracks"][idx]):
                    continue
                m_np = tr_out["masks"][idx].detach().cpu().numpy().astype(bool)
                dets.append(
                    {
                        "track_id": m_meta["track_id"],
                        "obj_id": m_meta["obj_id"],
                        "mask": m_np,
                        "score": m_meta["score"],
                    }
                )
            t_p0 = time.perf_counter()
            poses = self.estimator.estimate_streaming_frame(
                rgb_uint8, K, dets, self._prev_poses, depth_mm=depth_mm
            )
            timings["pose_total"] = time.perf_counter() - t_p0

        uncertainties = []
        for det, p in zip(dets, poses):
            if p is None:
                uncertainties.append(None)
                continue
            self._prev_poses[det["track_id"]] = (p["R"], p["t"])
            hl = detect_specular_highlights(rgb_uint8, det["mask"])
            u_rep = self.uncertainty.evaluate(p, specular_frac=hl["spec_peak_frac"])
            p["spec_peak_frac"] = hl["spec_peak_frac"]
            p["t_m"] = p["t"] / 1000.0
            p["name"] = self.specs[p["obj_id"]].name
            uncertainties.append(u_rep)

        timings["end_to_end"] = time.perf_counter() - t_start
        return {
            "detections": dets,
            "poses": poses,
            "uncertainties": uncertainties,
            "timings": timings,
            "keyframe": is_keyframe,
        }

    def close(self):
        self.estimator.close()
        self.renderer.close()

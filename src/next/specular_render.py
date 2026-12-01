"""
Direction C (Part 1): Physics-Inspired Specular/Metallic Multi-Lighting Template Renderer
& Highlight Detection / Tone-Remapping Front-End.

Addresses Phase 2 diagnostic findings:
- Industrial metallic/glossy datasets suffer severe Sim-to-Real domain shift under single
  diffuse SpotLight(0.6) templates: ITODD AP=26.4, pose AR=25.1/29.6, spec_240>2% drops
  Stage-1 recall by -10.1 pts, YCB-V specular group drops -28.4 pts Refine AR.
- Provides:
  1. `detect_specular_highlights`: pixel-level `spec_240` + local `spec_peak` highlight detector.
  2. `suppress_specular_for_sam2`: luminance tone-compression + dark-metal CLAHE for SAM 2.
  3. `SpecularTemplateRenderer`: Cook-Torrance metallic/roughness PBR presets + multi-directional
     IBL light rigs in a single shared pyrender OffscreenRenderer (no MSAA, bit-reproducible).
  4. `build_lighting_invariant_bank`: builds illumination-manifold consensus DINOv3 features
     and per-patch illumination-stability weights without training.
"""
import os
import os.path as osp
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import cv2
import numpy as np
import pyrender
import torch
import torch.nn.functional as F
import trimesh

from src.next.gl_context import get_shared_offscreen_renderer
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


def detect_specular_highlights(
    rgb_uint8: np.ndarray,
    mask: Optional[np.ndarray] = None,
    sat_thresh: int = 240,
    peak_diff_thresh: float = 25.0,
    peak_val_thresh: float = 180.0,
) -> Dict:
    """
    Detect saturated glare (`spec_240`) and local specular highlights (`spec_peak`) matching
    the statistically verified Phase 2 diagnostic definitions.
    """
    rgb = np.asarray(rgb_uint8, dtype=np.uint8)
    if rgb.ndim == 2:
        gray = rgb.astype(np.float32)
        sat = np.zeros_like(gray)
    else:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        sat = hsv[..., 1].astype(np.float32)

    blur = cv2.GaussianBlur(gray, (15, 15), 0)
    spec_240 = gray >= float(sat_thresh)
    spec_peak = ((gray - blur) > peak_diff_thresh) & (gray > peak_val_thresh)
    # Continuous probability map in [0, 1]
    p_sat = np.clip((gray - (sat_thresh - 25.0)) / 30.0, 0.0, 1.0) * np.clip(1.0 - sat / 180.0, 0.3, 1.0)
    p_peak = np.clip(((gray - blur) - 15.0) / 35.0, 0.0, 1.0) * np.clip((gray - 160.0) / 40.0, 0.0, 1.0)
    prob = np.maximum(p_sat, p_peak).astype(np.float32)

    # Interior Sobel gradient magnitude
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)

    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.any():
            # Erode 2 px to ignore silhouette step edge
            eroded = cv2.erode(m.astype(np.uint8), np.ones((5, 5), dtype=np.uint8)) > 0
            region = eroded if eroded.sum() >= 16 else m
            spec_240_frac = float(spec_240[region].mean())
            spec_peak_frac = float(spec_peak[region].mean())
            int_mean = float(gray[region].mean())
            grad_mean = float(grad[region].mean())
        else:
            spec_240_frac = spec_peak_frac = int_mean = grad_mean = 0.0
    else:
        spec_240_frac = float(spec_240.mean())
        spec_peak_frac = float(spec_peak.mean())
        int_mean = float(gray.mean())
        grad_mean = float(grad.mean())

    return {
        "spec_240": spec_240,
        "spec_peak": spec_peak,
        "highlight_prob": prob,
        "spec_240_frac": spec_240_frac,
        "spec_peak_frac": spec_peak_frac,
        "int_mean": int_mean,
        "grad_mean": grad_mean,
    }


def suppress_specular_for_sam2(
    rgb_uint8: np.ndarray,
    clahe_clip: float = 2.0,
    glare_knee: float = 225.0,
) -> np.ndarray:
    """
    Lightweight metallic-aware preprocessing before SAM 2:
    1. Softly compresses specular glare peaks above `glare_knee` to avoid over-segmentation tears.
    2. Applies mild CLAHE on the L-channel so dark metallic parts retain crisp silhouette boundaries.
    """
    rgb = np.asarray(rgb_uint8, dtype=np.uint8)
    if rgb.ndim == 2:
        rgb = cv2.cvtColor(rgb, cv2.COLOR_GRAY2RGB)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_ch = lab[..., 0].astype(np.float32)

    # Soft knee compression for glare highlights
    over = l_ch > glare_knee
    if over.any():
        l_ch[over] = glare_knee + (255.0 - glare_knee) * np.tanh((l_ch[over] - glare_knee) / 30.0)

    clahe = cv2.createCLAHE(clipLimit=float(clahe_clip), tileGridSize=(8, 8))
    lab[..., 0] = clahe.apply(np.clip(l_ch, 0, 255).astype(np.uint8))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def analyze_template_material(rgba_templates: List[np.ndarray]) -> Dict[str, float | bool]:
    """
    Level-1 training-free material & morphology profiler from an object's RGBA templates.
    Computes `achromatic_frac` (HSV S < 55), `mean_sat` (S / 255), and `thin_frac`
    (foreground area / tight square bbox area) to identify metallic/achromatic/slender
    specular candidates without dataset or object-id hardcoding.
    """
    achrom_counts = 0
    sat_sum = 0.0
    total_fg = 0
    thin_ratios: List[float] = []

    for img in rgba_templates:
        arr = np.asarray(img)
        if arr.ndim != 3 or arr.shape[2] < 3:
            continue
        if arr.shape[2] == 4:
            mask = arr[..., 3] > 127
        else:
            mask = arr[..., :3].sum(axis=-1) > 0
        area = int(mask.sum())
        if area < 16:
            continue
        ys, xs = np.nonzero(mask)
        side = max(int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1), 1)
        thin_ratios.append(float(area) / float(side * side))

        hsv = cv2.cvtColor(arr[..., :3].astype(np.uint8), cv2.COLOR_RGB2HSV)
        s_fg = hsv[..., 1][mask].astype(np.float32)
        achrom_counts += int((s_fg < 55.0).sum())
        sat_sum += float(s_fg.sum())
        total_fg += area

    achromatic_frac = float(achrom_counts) / float(max(total_fg, 1))
    mean_sat = (sat_sum / 255.0) / float(max(total_fg, 1))
    thin_frac = float(np.mean(thin_ratios)) if thin_ratios else 1.0
    is_spec = bool((achromatic_frac >= 0.55 and mean_sat < 0.22) or (thin_frac < 0.18))
    return {
        "achromatic_frac": round(achromatic_frac, 4),
        "mean_sat": round(mean_sat, 4),
        "thin_frac": round(thin_frac, 4),
        "is_specular_candidate": is_spec,
    }


def classify_object_material_from_templates(
    template_dir: str,
    obj_id: int,
    indices: Optional[np.ndarray] = None,
) -> Dict[str, float | bool]:
    """Load `seg42` RGBA templates for `obj_id` and compute `analyze_template_material`."""
    obj_dir = osp.join(template_dir, f"obj_{int(obj_id):06d}")
    if indices is None:
        from src.poses.utils import load_index_level_in_level2

        indices = load_index_level_in_level2(0, "all")
    rgba_list: List[np.ndarray] = []
    for idx in indices:
        p = osp.join(obj_dir, f"{int(idx):06d}.png")
        im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if im is None:
            continue
        if im.ndim == 3 and im.shape[2] == 4:
            rgba = cv2.cvtColor(im, cv2.COLOR_BGRA2RGBA)
        elif im.ndim == 3 and im.shape[2] == 3:
            rgba = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        else:
            rgba = cv2.cvtColor(im, cv2.COLOR_GRAY2RGB)
        rgba_list.append(rgba)
    return analyze_template_material(rgba_list)


def should_apply_stage1_tone_remap(
    rgb_uint8: np.ndarray,
    mode: str = "auto",
    glare_thresh: float = 0.02,
) -> bool:
    """
    Level-2 Stage-1 gate: triggers `suppress_specular_for_sam2` automatically when `mode=="auto"`
    and the image is grayscale/achromatic (`max(|R-G|, |G-B|) < 5`) or high-glare (`spec_240_frac > 0.02`).
    """
    m = str(mode).lower()
    if m == "on":
        return True
    if m == "off":
        return False
    rgb = np.asarray(rgb_uint8, dtype=np.uint8)
    if rgb.ndim == 2:
        return True
    r = rgb[..., 0].astype(np.int16)
    g = rgb[..., 1].astype(np.int16)
    b = rgb[..., 2].astype(np.int16)
    if int(np.abs(r - g).max()) < 5 and int(np.abs(g - b).max()) < 5:
        return True
    hl = detect_specular_highlights(rgb)
    return bool(hl["spec_240_frac"] > float(glare_thresh))


def should_trigger_query_specular(
    rgb_uint8: np.ndarray,
    mask: Optional[np.ndarray],
    obj_profile: Optional[Dict],
) -> bool:
    """
    Level-2 Stage-2 query gate: activates multi-rig PBR bank & `SpecularRobustMatcher` ONLY when
    `is_specular_candidate` is True AND (`thin_frac < 0.18` or query crop exhibits glare).
    """
    if obj_profile is None:
        return True
    if not bool(obj_profile.get("is_specular_candidate", False)):
        return False
    if float(obj_profile.get("thin_frac", 1.0)) < 0.18:
        return True
    hl = detect_specular_highlights(rgb_uint8, mask)
    return bool(hl["spec_240_frac"] >= 0.015 or hl["spec_peak_frac"] >= 0.02)


# Predefined multi-directional lighting rigs approximating industrial IBL (azimuth_deg, elev_deg, intensity)
SPECULAR_LIGHT_RIGS = [
    # Rig 0: Diffuse baseline (frontal key + soft ambient)
    {"name": "diffuse", "ambient": 0.12, "lights": [(0.0, 0.0, 1.0)]},
    # Rig 1: Overhead industrial ceiling key + grazing right rim
    {"name": "overhead_right", "ambient": 0.08, "lights": [(35.0, 45.0, 2.2), (-60.0, 20.0, 0.8)]},
    # Rig 2: Oblique left specular key + top rim
    {"name": "oblique_left", "ambient": 0.08, "lights": [(-45.0, 30.0, 2.2), (40.0, -30.0, 0.8)]},
    # Rig 3: Low grazing backlight / high-contrast industrial inspection
    {"name": "grazing_rim", "ambient": 0.06, "lights": [(0.0, -45.0, 2.0), (70.0, 35.0, 1.4)]},
]


class SpecularTemplateRenderer:
    """
    Single-context pyrender renderer supporting Cook-Torrance PBR Metallic-Roughness materials
    and multi-directional lighting rigs for building specular-invariant template banks.
    """

    def __init__(
        self,
        cad_dir: str,
        metallic_factor: float = 0.82,
        roughness_factor: float = 0.25,
        base_gray: float = 0.62,
        preserve_textures: bool = True,
    ):
        disable_msaa()
        self.cad_dir = cad_dir
        self.metallic_factor = float(metallic_factor)
        self.roughness_factor = float(roughness_factor)
        self.base_gray = float(base_gray)
        self.preserve_textures = bool(preserve_textures)
        self._meshes: Dict[Tuple[int, bool], Tuple[pyrender.Mesh, Dict]] = {}
        self._scene = None
        self._camera = None
        self._light_nodes: List = []
        self._nodes: Dict[Tuple[int, bool], object] = {}
        self._visible_key = None
        self._renderer = None
        self._renderer_hw = None
        self._cam_pose = np.diag([1.0, -1.0, -1.0, 1.0])

    def _load(self, obj_id: int, metallic: bool = True):
        key = (int(obj_id), bool(metallic))
        if key in self._meshes:
            return self._meshes[key]
        path = osp.join(self.cad_dir, f"obj_{obj_id:06d}.ply")
        mesh = as_mesh(trimesh.load_mesh(path))
        centroid = np.asarray(mesh.bounding_box.centroid, dtype=np.float64).copy()
        extents = np.asarray(mesh.extents, dtype=np.float64).copy()
        info = {"centroid": centroid, "extents": extents}
        mesh.apply_scale(0.001)  # mm -> m

        if metallic:
            has_tex = self.preserve_textures and getattr(mesh.visual, "kind", None) == "texture"
            if has_tex:
                py_mesh = pyrender.Mesh.from_trimesh(mesh, smooth=True)
                for prim in py_mesh.primitives:
                    if prim.material is not None:
                        prim.material.metallicFactor = self.metallic_factor
                        prim.material.roughnessFactor = self.roughness_factor
            else:
                mat = pyrender.MetallicRoughnessMaterial(
                    baseColorFactor=[self.base_gray, self.base_gray, self.base_gray, 1.0],
                    metallicFactor=self.metallic_factor,
                    roughnessFactor=self.roughness_factor,
                )
                py_mesh = pyrender.Mesh.from_trimesh(mesh, material=mat, smooth=True)
        else:
            smooth = getattr(mesh.visual, "kind", None) != "face"
            py_mesh = pyrender.Mesh.from_trimesh(mesh, smooth=smooth)

        self._meshes[key] = (py_mesh, info)
        return self._meshes[key]

    def _ensure_scene(self):
        if self._scene is not None:
            return self._scene
        scene = pyrender.Scene(
            bg_color=np.array([0.0, 0.0, 0.0, 0.0]),
            ambient_light=np.array([0.08, 0.08, 0.08, 1.0]),
        )
        self._camera = pyrender.IntrinsicsCamera(fx=1.0, fy=1.0, cx=0.0, cy=0.0, znear=0.01, zfar=100000)
        scene.add(self._camera, pose=self._cam_pose)
        # Pre-allocate 2 directional light slots that we update per rig
        for _ in range(2):
            dl = pyrender.DirectionalLight(color=np.ones(3), intensity=1.0)
            self._light_nodes.append(scene.add(dl, pose=self._cam_pose))
        self._scene = scene
        return self._scene

    def _ensure_node(self, obj_id: int, metallic: bool):
        key = (int(obj_id), bool(metallic))
        if key in self._nodes:
            return self._nodes[key]
        py_mesh, _ = self._load(obj_id, metallic=metallic)
        scene = self._ensure_scene()
        py_mesh.is_visible = False
        self._nodes[key] = scene.add(py_mesh, pose=np.eye(4), name=f"obj_{obj_id:06d}_m{int(metallic)}")
        return self._nodes[key]

    def _show_only(self, key: Tuple[int, bool]):
        if self._visible_key == key:
            return
        if self._visible_key is not None:
            self._meshes[self._visible_key][0].is_visible = False
        self._meshes[key][0].is_visible = True
        self._visible_key = key

    def _offscreen(self, hw: Tuple[int, int]):
        return get_shared_offscreen_renderer(hw)

    def render_with_rig(
        self,
        obj_id: int,
        T_m2c: np.ndarray,
        K: np.ndarray,
        hw: Tuple[int, int],
        rig_idx: int = 0,
        metallic: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Render object at `T_m2c` (mm) under lighting rig `rig_idx`."""
        T_m2c = np.asarray(T_m2c, dtype=np.float64)
        K = np.asarray(K, dtype=np.float64)
        key = (int(obj_id), bool(metallic))
        mesh_node = self._ensure_node(obj_id, metallic=metallic)
        scene = self._ensure_scene()
        self._show_only(key)

        self._camera.fx, self._camera.fy = float(K[0, 0]), float(K[1, 1])
        self._camera.cx, self._camera.cy = float(K[0, 2]) + 0.5, float(K[1, 2]) + 0.5
        t_m = T_m2c[:3, 3] / 1000.0
        dist = float(np.linalg.norm(t_m))
        self._camera.znear = min(0.05, max(1e-4, 0.2 * dist))

        pose = np.eye(4)
        pose[:3, :3] = T_m2c[:3, :3]
        pose[:3, 3] = t_m
        scene.set_pose(mesh_node, pose)

        rig = SPECULAR_LIGHT_RIGS[rig_idx % len(SPECULAR_LIGHT_RIGS)]
        amb = float(rig["ambient"])
        scene.ambient_light = np.array([amb, amb, amb, 1.0])
        lights_spec = rig["lights"]
        for slot, node in enumerate(self._light_nodes):
            if slot < len(lights_spec):
                az_deg, el_deg, inten = lights_spec[slot]
                az, el = np.radians(az_deg), np.radians(el_deg)
                # Direction vector pointing from light toward object in OpenCV frame
                d = np.array(
                    [np.cos(el) * np.sin(az), -np.sin(el), np.cos(el) * np.cos(az)],
                    dtype=np.float64,
                )
                d /= np.linalg.norm(d)
                lp = np.eye(4)
                lp[:3, :3] = _rotation_from_z_to(d) @ np.diag([1.0, -1.0, -1.0])
                scene.set_pose(node, lp)
                node.light.intensity = float(inten)
            else:
                node.light.intensity = 0.0

        rgba, depth = self._offscreen(hw).render(scene, pyrender.constants.RenderFlags.RGBA)
        return np.ascontiguousarray(rgba[..., :3], dtype=np.uint8), (depth * 1000.0).astype(np.float32)

    def close(self):
        self._renderer = None
        self._scene = None
        self._nodes.clear()
        self._meshes.clear()
        self._visible_key = None


@torch.no_grad()
def build_lighting_invariant_bank_entry(
    obj_id: int,
    diameter_mm: float,
    extractor,
    spec_renderer: SpecularTemplateRenderer,
    views: str = "level0",
    rig_indices: Tuple[int, ...] = (0, 1, 2),
    crop_size: int = 448,
    crop_pad: float = 1.1,
    min_cover: float = 0.5,
    device: str = "cuda",
) -> Dict:
    """
    Build a training-free lighting-invariant template bank entry for `obj_id`:
    - Renders each viewpoint under `len(rig_indices)` metallic/specular light rigs.
    - Extracts DINOv3 dense patch features for every rig.
    - Computes the L2-normalized **consensus feature** across lighting rigs AND per-patch
      **illumination stability** `stability = mean_r (f_r · f_mean)` (patches stable across
      moving specular highlights get higher trust!).
    """
    dev = torch.device(device)
    S = int(crop_size)
    N = (S // PATCH) ** 2
    dist = 5.0 * float(diameter_mm)
    f = 0.9 * RENDER_SIZE * dist / float(diameter_mm)
    c = (RENDER_SIZE - 1) / 2.0
    K = np.array([[f, 0.0, c], [0.0, f, c], [0.0, 0.0, 1.0]], dtype=np.float64)
    rotations = get_view_rotations(views, rolls=1)
    T = len(rotations)
    poses = np.tile(np.eye(4), (T, 1, 1))
    poses[:, :3, :3] = rotations
    poses[:, :3, 3] = np.array([0.0, 0.0, dist])
    Ks = np.tile(K, (T, 1, 1))

    xyz = torch.zeros(T, N, 3, dtype=torch.float32, device=dev)
    valid = torch.zeros(T, N, dtype=torch.bool, device=dev)
    crops = torch.zeros(T, 3, dtype=torch.float64)
    crops[:, 2] = float(RENDER_SIZE)

    per_rig_inputs = {r: [] for r in rig_indices}
    kept = []

    for i in range(T):
        # Use rig 0 for geometry (depth & mask are identical across lighting rigs)
        rgb0, depth = spec_renderer.render_with_rig(
            obj_id, poses[i], K, (RENDER_SIZE, RENDER_SIZE), rig_idx=rig_indices[0], metallic=(rig_indices[0] > 0)
        )
        mask = depth > 0
        box = mask_to_box(mask)
        if box is None:
            continue
        left, top, side = box_to_square_crop(box, crop_pad)
        crops[i] = torch.tensor([left, top, side], dtype=torch.float64)

        mask_t = torch.from_numpy(np.ascontiguousarray(mask)).to(dev)
        depth_t = torch.from_numpy(np.ascontiguousarray(depth)).to(dev)
        m_c = crop_resize(mask_t[None].float(), left, top, side, S)[0] > 0.5
        xyz_map, v = backproject_to_model(depth_t, K, poses[i, :3, :3], poses[i, :3, 3])
        xyz_c = crop_resize(xyz_map.permute(2, 0, 1), left, top, side, S, mode="nearest").permute(1, 2, 0)
        v_c = crop_resize(v[None].float(), left, top, side, S, mode="nearest")[0] > 0.5
        xyz_patch, cover = patch_pool_xyz(xyz_c, m_c & v_c)
        xyz[i] = xyz_patch
        valid[i] = cover >= min_cover

        img0 = normalize_rgb(torch.from_numpy(np.ascontiguousarray(rgb0)).to(dev))
        per_rig_inputs[rig_indices[0]].append((crop_resize(img0, left, top, side, S) * m_c[None].float()).cpu())

        for r in rig_indices[1:]:
            rgbr, _ = spec_renderer.render_with_rig(
                obj_id, poses[i], K, (RENDER_SIZE, RENDER_SIZE), rig_idx=r, metallic=True
            )
            imgr = normalize_rgb(torch.from_numpy(np.ascontiguousarray(rgbr)).to(dev))
            per_rig_inputs[r].append((crop_resize(imgr, left, top, side, S) * m_c[None].float()).cpu())
        kept.append(i)

    feats = torch.zeros(T, N, extractor.dim, dtype=torch.float16, device=dev)
    stability = torch.ones(T, N, dtype=torch.float32, device=dev)
    if kept:
        rig_feats = []
        for r in rig_indices:
            f_r = extractor.extract(torch.stack(per_rig_inputs[r], dim=0)).to(dev)  # (K_kept, N, C)
            rig_feats.append(f_r)
        stack_f = torch.stack(rig_feats, dim=0)  # (R, K_kept, N, C)
        mean_f = F.normalize(stack_f.mean(dim=0), dim=-1)  # (K_kept, N, C)
        # Illumination stability: mean cosine agreement across lighting rigs in [0, 1]
        stab = (stack_f * mean_f.unsqueeze(0)).sum(dim=-1).mean(dim=0).clamp(0.0, 1.0)
        kept_t = torch.tensor(kept, device=dev)
        feats[kept_t] = mean_f.half()
        stability[kept_t] = stab

    return {
        "feats": feats,
        "stability": stability,
        "valid": valid,
        "xyz": xyz,
        "poses": torch.from_numpy(poses),
        "K": torch.from_numpy(Ks),
        "crops": crops,
        "shared": False,
        "seg_iou": float("nan"),
        "n_truncated": 0,
    }

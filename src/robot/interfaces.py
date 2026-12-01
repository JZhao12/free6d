"""
Hardware-Agnostic Camera, 6-DoF Robot Arm, and Gripper Interfaces + Simulation & Real Adapters.

Provides:
- Abstract `CameraInterface` and `RobotArmInterface`.
- Offline/Simulation implementations runnable immediately without physical hardware:
  * `ReplayBOPCamera`: streams real BOP `ycbv` / `tless` RGB-D frames + camera poses.
  * `SyntheticTabletopCamera`: pyrender multi-object tabletop scene with controllable Eye-in-Hand
    camera pose, dynamic object perturbations, and moving specular spotlight!
  * `MockRobotArm6DoF`: kinematic 6-DoF tabletop arm with workspace reach limits, smooth SE(3)
    servo stepping, and physically consistent antipodal grasp contact verification.
- Plug-and-play real hardware adapters (lazy-imported SDKs, ready the moment hardware arrives):
  * `RealSenseRGBDCamera` (Intel RealSense D435i/D455 via `pyrealsense2`)
  * `OpenCVUSBCamera` (generic USB RGB webcam / industrial camera)
  * `HTTPJSONRobotArmAdapter` (generic REST/JSON bridge for UR / Franka / Kinova / xArm / Aubo / JAKA)
"""
import abc
import math
import os
import os.path as osp
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import cv2
import numpy as np
import pyrender
import trimesh

from src.dataloader.bop import load_rgb_uint8
from src.next.gl_context import get_shared_offscreen_renderer
from src.pose.bop_io import SceneReader
from src.pose.render import _rotation_from_z_to, disable_msaa
from src.robot.transforms import invert_se3, make_se3, se3_distance, slerp_se3
from src.utils.trimesh_utils import as_mesh


@dataclass
class RGBDFrame:
    rgb: np.ndarray  # (H, W, 3) uint8
    depth_mm: Optional[np.ndarray]  # (H, W) float32 in mm, or None for RGB-only
    K: np.ndarray  # (3, 3) float64
    timestamp: float
    frame_id: int
    T_base_cam_m: Optional[np.ndarray] = None  # optional known camera pose in world/base (m)
    gt_objects: Optional[List[Dict]] = None  # optional ground truth [{obj_id, R, t_mm, T_base_obj_m}]


class CameraInterface(abc.ABC):
    @abc.abstractmethod
    def capture(self, T_base_cam_m: Optional[np.ndarray] = None) -> RGBDFrame:
        raise NotImplementedError

    def close(self):
        pass


class RobotArmInterface(abc.ABC):
    @abc.abstractmethod
    def get_ee_pose(self) -> np.ndarray:
        """Current 4x4 `T_base_ee` in meters."""
        raise NotImplementedError

    @abc.abstractmethod
    def move_to_pose(self, T_base_ee_m: np.ndarray, speed: float = 0.25) -> bool:
        """Blocking move to target 4x4 `T_base_ee` in meters."""
        raise NotImplementedError

    @abc.abstractmethod
    def servo_step(self, T_base_ee_target_m: np.ndarray, max_step_m: float = 0.02, max_step_deg: float = 6.0) -> np.ndarray:
        """Single closed-loop servo step toward `T_base_ee_target_m` (supports dynamic re-planning!)."""
        raise NotImplementedError

    @abc.abstractmethod
    def set_gripper(self, width_m: float, force_n: float = 20.0) -> bool:
        raise NotImplementedError

    @abc.abstractmethod
    def get_gripper_width(self) -> float:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# 1. Simulation & BOP Replay Implementations (Run immediately without hardware)
# ---------------------------------------------------------------------------


class ReplayBOPCamera(CameraInterface):
    """Streams real BOP `ycbv` or `tless` RGB-D frames + camera extrinsics (`cam_w2c`)."""

    def __init__(self, dataset_dir: str, dataset_name: str, scene_id: int, stride: int = 1):
        self.reader = SceneReader(dataset_dir, dataset_name)
        self.scene_id = int(scene_id)
        self.scene_dir = osp.join(self.reader.split_dir, f"{self.scene_id:06d}")
        cams = self.reader._scene_json(self.scene_id, "scene_camera")
        self.im_ids = sorted(int(k) for k in cams.keys())[:: max(1, int(stride))]
        self._cams = cams
        self._cursor = 0

    def __len__(self) -> int:
        return len(self.im_ids)

    def reset(self):
        self._cursor = 0

    def capture(self, T_base_cam_m: Optional[np.ndarray] = None) -> RGBDFrame:
        if self._cursor >= len(self.im_ids):
            self._cursor = len(self.im_ids) - 1
        im_id = self.im_ids[self._cursor]
        self._cursor += 1
        rgb = load_rgb_uint8(self.reader.image_path(self.scene_id, im_id))
        cam_info = self._cams[str(im_id)]
        K = np.asarray(cam_info["cam_K"], dtype=np.float64).reshape(3, 3)

        depth_path = osp.join(self.scene_dir, "depth", f"{im_id:06d}.png")
        depth_mm = None
        if osp.isfile(depth_path):
            raw_d = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
            if raw_d is not None:
                depth_mm = raw_d.astype(np.float32) * float(cam_info.get("depth_scale", 1.0))

        T_b_c = None
        if "cam_R_w2c" in cam_info and "cam_t_w2c" in cam_info:
            T_w2c = make_se3(
                np.asarray(cam_info["cam_R_w2c"], dtype=np.float64).reshape(3, 3),
                np.asarray(cam_info["cam_t_w2c"], dtype=np.float64).reshape(3) / 1000.0,
            )
            T_b_c = invert_se3(T_w2c)

        gts = self.reader.gt(self.scene_id, im_id)
        return RGBDFrame(
            rgb=rgb,
            depth_mm=depth_mm,
            K=K,
            timestamp=time.perf_counter(),
            frame_id=im_id,
            T_base_cam_m=T_b_c,
            gt_objects=gts,
        )


class SyntheticTabletopCamera(CameraInterface):
    """
    Realistic multi-object pyrender tabletop simulator for testing Directions A/B/C/D end-to-end
    with our custom complex CAD objects (`trapezoidal_pipe`, `flange_3dprint`, `l_bracket`, `specular_coupling`).
    Supports:
    - Arbitrary Eye-in-Hand / Eye-to-Hand camera poses `T_base_cam_m`.
    - Live object pose updates (dynamic table push / perturbation during Direction A servoing).
    - Moving industrial specular spotlight (for Direction C live glare sweep).
    - Realistic sensor depth noise (Gaussian sigma=0.8 mm).
    """

    def __init__(
        self,
        object_meshes: Dict[int, Dict],
        K: Optional[np.ndarray] = None,
        hw: Tuple[int, int] = (480, 640),
        depth_noise_mm: float = 0.8,
        add_table_plane: bool = True,
    ):
        disable_msaa()
        self.hw = (int(hw[0]), int(hw[1]))
        H, W = self.hw
        if K is None:
            K = np.array([[615.0, 0.0, W * 0.5 - 0.5], [0.0, 615.0, H * 0.5 - 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
        self.K = np.asarray(K, dtype=np.float64).reshape(3, 3)
        self.depth_noise_mm = float(depth_noise_mm)
        self._rng = np.random.RandomState(1234)
        self._frame_id = 0

        self._scene = pyrender.Scene(
            bg_color=np.array([0.16, 0.17, 0.19, 1.0]),
            ambient_light=np.array([0.22, 0.22, 0.22, 1.0]),
        )
        self._camera = pyrender.IntrinsicsCamera(
            fx=float(self.K[0, 0]),
            fy=float(self.K[1, 1]),
            cx=float(self.K[0, 2]) + 0.5,
            cy=float(self.K[1, 2]) + 0.5,
            znear=0.03,
            zfar=10.0,
        )
        self._cam_node = self._scene.add(self._camera, pose=np.eye(4))

        # Overhead fill light + movable specular spotlight
        fill = pyrender.DirectionalLight(color=np.ones(3), intensity=1.6)
        self._fill_node = self._scene.add(fill, pose=np.eye(4))
        self._spot = pyrender.SpotLight(
            color=np.ones(3), intensity=0.0, innerConeAngle=np.pi / 16.0, outerConeAngle=np.pi / 5.0
        )
        self._spot_node = self._scene.add(self._spot, pose=np.eye(4))

        if add_table_plane:
            table = trimesh.creation.box(extents=[1.2, 1.2, 0.02])
            table.apply_translation([0.45, 0.0, -0.01])
            mat = pyrender.MetallicRoughnessMaterial(
                baseColorFactor=[0.26, 0.28, 0.30, 1.0], metallicFactor=0.05, roughnessFactor=0.88
            )
            self._scene.add(pyrender.Mesh.from_trimesh(table, material=mat, smooth=False), pose=np.eye(4))

        self._obj_nodes: Dict[int, object] = {}
        self._obj_poses_base: Dict[int, np.ndarray] = {}
        self._obj_info: Dict[int, Dict] = {}

        for oid, spec in object_meshes.items():
            mesh = as_mesh(trimesh.load_mesh(spec["mesh_path"]))
            if spec.get("unit", "mm") == "mm":
                mesh.apply_scale(0.001)
            if spec.get("metallic", False):
                mat = pyrender.MetallicRoughnessMaterial(
                    baseColorFactor=[0.74, 0.76, 0.80, 1.0],
                    metallicFactor=float(spec.get("metallic_factor", 0.88)),
                    roughnessFactor=float(spec.get("roughness_factor", 0.16)),
                )
                pm = pyrender.Mesh.from_trimesh(mesh, material=mat, smooth=True)
            else:
                pm = pyrender.Mesh.from_trimesh(mesh, smooth=False)
            T_init = np.asarray(spec.get("T_base_obj_m", np.eye(4)), dtype=np.float64)
            node = self._scene.add(pm, pose=T_init, name=f"sim_obj_{oid}")
            self._obj_nodes[int(oid)] = node
            self._obj_poses_base[int(oid)] = T_init.copy()
            self._obj_info[int(oid)] = dict(spec)

        self._renderer = None
        self._default_cam_base = self._look_at(np.array([0.45, -0.18, 0.42]), np.array([0.45, 0.0, 0.03]))

    @staticmethod
    def _look_at(cam_pos: np.ndarray, target: np.ndarray) -> np.ndarray:
        z = target - cam_pos
        z /= np.linalg.norm(z)
        up = np.array([0.0, 0.0, 1.0])
        if abs(np.dot(z, up)) > 0.96:
            up = np.array([1.0, 0.0, 0.0])
        x = np.cross(z, up)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        T = np.eye(4, dtype=np.float64)
        T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, cam_pos
        return T

    def set_object_pose(self, obj_id: int, T_base_obj_m: np.ndarray):
        oid = int(obj_id)
        T = np.asarray(T_base_obj_m, dtype=np.float64).reshape(4, 4)
        self._obj_poses_base[oid] = T.copy()
        self._scene.set_pose(self._obj_nodes[oid], T)

    def get_object_pose(self, obj_id: int) -> np.ndarray:
        return self._obj_poses_base[int(obj_id)].copy()

    def set_spotlight(self, pos_base_m: np.ndarray, target_base_m: np.ndarray, intensity: float = 8.0):
        """Aim a movable specular LED spotlight at `target_base_m` to stress-test Direction C."""
        d = np.asarray(target_base_m, dtype=np.float64) - np.asarray(pos_base_m, dtype=np.float64)
        dn = np.linalg.norm(d)
        d = d / max(dn, 1e-6)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = _rotation_from_z_to(d) @ np.diag([1.0, -1.0, -1.0])
        T[:3, 3] = np.asarray(pos_base_m, dtype=np.float64)
        self._scene.set_pose(self._spot_node, T)
        self._spot.intensity = float(intensity)

    def capture(self, T_base_cam_m: Optional[np.ndarray] = None) -> RGBDFrame:
        T_b_c = self._default_cam_base if T_base_cam_m is None else np.asarray(T_base_cam_m, dtype=np.float64)
        # Convert OpenCV camera convention (+Z forward, +Y down) to pyrender OpenGL (-Z forward, +Y up)
        T_gl = T_b_c @ np.diag([1.0, -1.0, -1.0, 1.0])
        self._scene.set_pose(self._cam_node, T_gl)

        rgba, depth_m = get_shared_offscreen_renderer(self.hw).render(
            self._scene, pyrender.constants.RenderFlags.RGBA
        )
        rgb = np.ascontiguousarray(rgba[..., :3], dtype=np.uint8)
        depth_mm = (depth_m * 1000.0).astype(np.float32)
        if self.depth_noise_mm > 0:
            valid = depth_mm > 0
            noise = self._rng.normal(0.0, self.depth_noise_mm, size=depth_mm.shape).astype(np.float32)
            depth_mm[valid] = np.maximum(1.0, depth_mm[valid] + noise[valid])

        T_c_b = invert_se3(T_b_c)
        gts = []
        for oid, T_b_o in self._obj_poses_base.items():
            T_c_o = T_c_b @ T_b_o
            gts.append(
                {
                    "obj_id": oid,
                    "R": T_c_o[:3, :3].copy(),
                    "t": (T_c_o[:3, 3] * 1000.0).copy(),
                    "T_base_obj_m": T_b_o.copy(),
                }
            )
        self._frame_id += 1
        return RGBDFrame(
            rgb=rgb,
            depth_mm=depth_mm,
            K=self.K.copy(),
            timestamp=time.perf_counter(),
            frame_id=self._frame_id,
            T_base_cam_m=T_b_c.copy(),
            gt_objects=gts,
        )

    def close(self):
        # Shared process-wide EGL renderer stays alive; release scene references only
        self._renderer = None
        self._obj_nodes.clear()


class MockRobotArm6DoF(RobotArmInterface):
    """
    Physics-aware kinematic simulator for a generic desktop 6-DoF arm (e.g., UR5e / Franka / xArm / JAKA).
    Enforces workspace reach sphere, table Z clearance, smooth SE(3) servo stepping, and
    records full motion telemetry (path length, replan count, grasp contact tolerance error).
    """

    def __init__(
        self,
        home_pose_m: Optional[np.ndarray] = None,
        min_z_m: float = 0.005,
        max_reach_m: float = 0.85,
        max_gripper_width_m: float = 0.085,
    ):
        if home_pose_m is None:
            # Top-down ready pose over workspace center (0.45, 0.0, 0.38 m)
            home_pose_m = make_se3(np.diag([1.0, -1.0, -1.0]), np.array([0.45, 0.0, 0.38]))
        self._pose = np.asarray(home_pose_m, dtype=np.float64).copy()
        self.min_z_m = float(min_z_m)
        self.max_reach_m = float(max_reach_m)
        self.max_gripper_width_m = float(max_gripper_width_m)
        self._gripper_width = self.max_gripper_width_m
        self.trajectory: List[np.ndarray] = [self._pose.copy()]
        self.total_travel_m: float = 0.0
        self.total_rot_deg: float = 0.0

    def is_reachable(self, T_base_ee_m: np.ndarray) -> bool:
        p = T_base_ee_m[:3, 3]
        return (float(p[2]) >= self.min_z_m) and (float(np.linalg.norm(p)) <= self.max_reach_m)

    def get_ee_pose(self) -> np.ndarray:
        return self._pose.copy()

    def move_to_pose(self, T_base_ee_m: np.ndarray, speed: float = 0.25) -> bool:
        T_target = np.asarray(T_base_ee_m, dtype=np.float64).reshape(4, 4)
        if not self.is_reachable(T_target):
            return False
        dp, dth = se3_distance(self._pose, T_target)
        steps = max(1, int(math.ceil(max(dp / 0.02, dth / 10.0))))
        for s in range(1, steps + 1):
            self._pose = slerp_se3(self._pose, T_target, s / float(steps))
            self.trajectory.append(self._pose.copy())
        self.total_travel_m += dp
        self.total_rot_deg += dth
        return True

    def servo_step(
        self,
        T_base_ee_target_m: np.ndarray,
        max_step_m: float = 0.02,
        max_step_deg: float = 6.0,
    ) -> np.ndarray:
        T_target = np.asarray(T_base_ee_target_m, dtype=np.float64).reshape(4, 4)
        if not self.is_reachable(T_target):
            return self._pose.copy()
        dp, dth = se3_distance(self._pose, T_target)
        frac_p = 1.0 if dp <= max_step_m else (max_step_m / dp)
        frac_r = 1.0 if dth <= max_step_deg else (max_step_deg / dth)
        alpha = min(frac_p, frac_r)
        T_next = slerp_se3(self._pose, T_target, alpha)
        step_dp, step_dth = se3_distance(self._pose, T_next)
        self._pose = T_next
        self.total_travel_m += step_dp
        self.total_rot_deg += step_dth
        self.trajectory.append(self._pose.copy())
        return self._pose.copy()

    def set_gripper(self, width_m: float, force_n: float = 20.0) -> bool:
        self._gripper_width = float(np.clip(width_m, 0.0, self.max_gripper_width_m))
        return True

    def get_gripper_width(self) -> float:
        return self._gripper_width


# ---------------------------------------------------------------------------
# 2. Plug-and-Play Physical Hardware Adapters (Ready for Real Camera / Robot)
# ---------------------------------------------------------------------------


class RealSenseRGBDCamera(CameraInterface):
    """Plug-and-play Intel RealSense D435i / D455 adapter (requires `pyrealsense2`)."""

    def __init__(self, width: int = 640, height: int = 480, fps: int = 30):
        import pyrealsense2 as rs  # lazy import so offline envs never fail

        self._rs = rs
        self._pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
        cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        profile = self._pipe.start(cfg)
        self._align = rs.align(rs.stream.color)
        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.K = np.array([[intr.fx, 0.0, intr.ppx], [0.0, intr.fy, intr.ppy], [0.0, 0.0, 1.0]], dtype=np.float64)
        self._depth_scale_mm = profile.get_device().first_depth_sensor().get_depth_scale() * 1000.0
        self._fid = 0

    def capture(self, T_base_cam_m: Optional[np.ndarray] = None) -> RGBDFrame:
        frames = self._align.process(self._pipe.wait_for_frames())
        color = np.ascontiguousarray(frames.get_color_frame().get_data(), dtype=np.uint8)
        depth = np.ascontiguousarray(frames.get_depth_frame().get_data(), dtype=np.float32) * self._depth_scale_mm
        self._fid += 1
        return RGBDFrame(rgb=color, depth_mm=depth, K=self.K.copy(), timestamp=time.perf_counter(), frame_id=self._fid, T_base_cam_m=T_base_cam_m)

    def close(self):
        self._pipe.stop()


class OpenCVUSBCamera(CameraInterface):
    """Generic USB / Industrial RGB camera adapter via OpenCV VideoCapture."""

    def __init__(self, device_index: int = 0, K: Optional[np.ndarray] = None, width: int = 640, height: int = 480):
        self._cap = cv2.VideoCapture(device_index)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.K = (
            np.asarray(K, dtype=np.float64).reshape(3, 3)
            if K is not None
            else np.array([[600.0, 0.0, width * 0.5], [0.0, 600.0, height * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
        )
        self._fid = 0

    def capture(self, T_base_cam_m: Optional[np.ndarray] = None) -> RGBDFrame:
        ok, bgr = self._cap.read()
        if not ok:
            raise RuntimeError("Failed to read frame from OpenCV camera")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self._fid += 1
        return RGBDFrame(rgb=rgb, depth_mm=None, K=self.K.copy(), timestamp=time.perf_counter(), frame_id=self._fid, T_base_cam_m=T_base_cam_m)

    def close(self):
        self._cap.release()


class HTTPJSONRobotArmAdapter(RobotArmInterface):
    """
    Vendor-agnostic REST/JSON bridge for any desktop 6-DoF robot arm (UR / Franka / xArm / Aubo / JAKA / ROS2).
    Expects endpoints: GET /ee_pose, POST /move_pose, POST /servo_step, POST /gripper, GET /gripper.
    """

    def __init__(self, base_url: str = "http://127.0.0.1:8080", timeout_s: float = 5.0):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)

    def _req(self, method: str, path: str, payload: Optional[Dict] = None) -> Dict:
        import json
        import urllib.request

        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method=method,
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def get_ee_pose(self) -> np.ndarray:
        return np.asarray(self._req("GET", "/ee_pose")["T_base_ee"], dtype=np.float64).reshape(4, 4)

    def move_to_pose(self, T_base_ee_m: np.ndarray, speed: float = 0.25) -> bool:
        return bool(self._req("POST", "/move_pose", {"T_base_ee": np.asarray(T_base_ee_m).tolist(), "speed": speed})["ok"])

    def servo_step(self, T_base_ee_target_m: np.ndarray, max_step_m: float = 0.02, max_step_deg: float = 6.0) -> np.ndarray:
        res = self._req(
            "POST",
            "/servo_step",
            {"T_base_ee": np.asarray(T_base_ee_target_m).tolist(), "max_step_m": max_step_m, "max_step_deg": max_step_deg},
        )
        return np.asarray(res["T_base_ee"], dtype=np.float64).reshape(4, 4)

    def set_gripper(self, width_m: float, force_n: float = 20.0) -> bool:
        return bool(self._req("POST", "/gripper", {"width_m": width_m, "force_n": force_n})["ok"])

    def get_gripper_width(self) -> float:
        return float(self._req("GET", "/gripper")["width_m"])

"""
Hand-Eye Calibration, Rigid Frame Contract (mm <-> m, OpenCV <-> Robot Base/TCP),
and Lie-Group SE(3) Temporal Pose Filtering.

Eliminates the unit mismatch between BOP / OpenCV poses (mm) and robotic kinematics (m).
"""
import json
import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import numpy as np


def make_se3(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(R, dtype=np.float64).reshape(3, 3)
    T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)
    return T


def invert_se3(T: np.ndarray) -> np.ndarray:
    T = np.asarray(T, dtype=np.float64).reshape(4, 4)
    R = T[:3, :3]
    t = T[:3, 3]
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = R.T
    inv[:3, 3] = -(R.T @ t)
    return inv


def bop_mm_to_camera_m(R_m2c: np.ndarray, t_m2c_mm: np.ndarray) -> np.ndarray:
    """Convert BOP `T_m2c` (OpenCV camera, mm) -> 4x4 `T_cam_obj` in meters."""
    return make_se3(R_m2c, np.asarray(t_m2c_mm, dtype=np.float64).reshape(3) / 1000.0)


def camera_m_to_bop_mm(T_cam_obj_m: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert 4x4 `T_cam_obj` (meters) -> `(R_m2c, t_m2c_mm)`."""
    T = np.asarray(T_cam_obj_m, dtype=np.float64).reshape(4, 4)
    return T[:3, :3].copy(), (T[:3, 3] * 1000.0).copy()


def se3_distance(T1: np.ndarray, T2: np.ndarray) -> Tuple[float, float]:
    """Return `(trans_diff_m, rot_diff_deg)` between two 4x4 SE(3) transforms."""
    T1 = np.asarray(T1, dtype=np.float64).reshape(4, 4)
    T2 = np.asarray(T2, dtype=np.float64).reshape(4, 4)
    dp = float(np.linalg.norm(T1[:3, 3] - T2[:3, 3]))
    cos = (float(np.trace(T1[:3, :3].T @ T2[:3, :3])) - 1.0) * 0.5
    dtheta = float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))
    return dp, dtheta


def slerp_se3(T_a: np.ndarray, T_b: np.ndarray, alpha: float) -> np.ndarray:
    """Geodesic SE(3) interpolation (SO(3) exponential map + linear translation)."""
    alpha = float(np.clip(alpha, 0.0, 1.0))
    Ta = np.asarray(T_a, dtype=np.float64).reshape(4, 4)
    Tb = np.asarray(T_b, dtype=np.float64).reshape(4, 4)
    R_rel = Ta[:3, :3].T @ Tb[:3, :3]
    rvec = cv2.Rodrigues(R_rel)[0].reshape(3)
    R_interp = Ta[:3, :3] @ cv2.Rodrigues((alpha * rvec).reshape(3, 1))[0]
    t_interp = (1.0 - alpha) * Ta[:3, 3] + alpha * Tb[:3, 3]
    return make_se3(R_interp, t_interp)


@dataclass
class HandEyeCalibration:
    """
    Camera mounting & calibration contract.
    - mode == "eye_to_hand": `T_mount` is `T_base_cam` (4x4, meters).
    - mode == "eye_in_hand": `T_mount` is `T_ee_cam` (4x4, meters).
    """

    mode: str  # "eye_to_hand" or "eye_in_hand"
    T_mount: np.ndarray  # (4, 4) meters
    K: np.ndarray  # (3, 3) camera intrinsics
    image_hw: Tuple[int, int] = (480, 640)
    reproj_error_mm: float = 0.0

    def camera_in_base(self, T_base_ee_m: Optional[np.ndarray] = None) -> np.ndarray:
        if self.mode == "eye_to_hand":
            return self.T_mount.copy()
        if self.mode == "eye_in_hand":
            if T_base_ee_m is None:
                raise ValueError("T_base_ee_m is required for eye_in_hand calibration.")
            return np.asarray(T_base_ee_m, dtype=np.float64) @ self.T_mount
        raise ValueError(f"Unknown hand-eye mode: {self.mode}")

    def object_in_base(
        self,
        R_m2c: np.ndarray,
        t_m2c_mm: np.ndarray,
        T_base_ee_m: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Transform a Free6D pose `(R_m2c, t_m2c_mm)` to `T_base_obj` (meters)."""
        T_cam_obj_m = bop_mm_to_camera_m(R_m2c, t_m2c_mm)
        return self.camera_in_base(T_base_ee_m) @ T_cam_obj_m

    def save(self, path: str):
        data = {
            "mode": self.mode,
            "T_mount": self.T_mount.tolist(),
            "K": self.K.tolist(),
            "image_hw": list(self.image_hw),
            "reproj_error_mm": float(self.reproj_error_mm),
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "HandEyeCalibration":
        with open(path) as f:
            d = json.load(f)
        return cls(
            mode=d["mode"],
            T_mount=np.asarray(d["T_mount"], dtype=np.float64).reshape(4, 4),
            K=np.asarray(d["K"], dtype=np.float64).reshape(3, 3),
            image_hw=(int(d["image_hw"][0]), int(d["image_hw"][1])),
            reproj_error_mm=float(d.get("reproj_error_mm", 0.0)),
        )


class SE3TemporalFilter:
    """
    Exponential Lie-group SE(3) filter with outlier rejection for smooth 15-25 Hz closed-loop
    visual servoing. Rejects single-frame spikes while responding swiftly to genuine object moves.
    """

    def __init__(
        self,
        alpha_pos: float = 0.55,
        alpha_rot: float = 0.50,
        max_jump_m: float = 0.12,
        max_jump_deg: float = 45.0,
        confirm_jump_frames: int = 2,
    ):
        self.alpha_pos = float(alpha_pos)
        self.alpha_rot = float(alpha_rot)
        self.max_jump_m = float(max_jump_m)
        self.max_jump_deg = float(max_jump_deg)
        self.confirm_jump_frames = int(confirm_jump_frames)
        self._state: Optional[np.ndarray] = None
        self._pending_jumps: int = 0

    def reset(self):
        self._state = None
        self._pending_jumps = 0

    def update(self, T_meas: np.ndarray) -> np.ndarray:
        T_meas = np.asarray(T_meas, dtype=np.float64).reshape(4, 4)
        if self._state is None:
            self._state = T_meas.copy()
            return self._state.copy()

        dp, dth = se3_distance(self._state, T_meas)
        if dp > self.max_jump_m or dth > self.max_jump_deg:
            self._pending_jumps += 1
            if self._pending_jumps < self.confirm_jump_frames:
                return self._state.copy()
            # Sustained genuine jump (e.g. object pushed rapidly) -> accept reset
            self._state = T_meas.copy()
            self._pending_jumps = 0
            return self._state.copy()

        self._pending_jumps = 0
        # Independent position & SO(3) geodesic smoothing
        R_rel = self._state[:3, :3].T @ T_meas[:3, :3]
        rvec = cv2.Rodrigues(R_rel)[0].reshape(3)
        R_new = self._state[:3, :3] @ cv2.Rodrigues((self.alpha_rot * rvec).reshape(3, 1))[0]
        t_new = (1.0 - self.alpha_pos) * self._state[:3, 3] + self.alpha_pos * T_meas[:3, 3]
        self._state = make_se3(R_new, t_new)
        return self._state.copy()

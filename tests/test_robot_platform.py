"""Pure-CPU unit tests for the hardware-agnostic robotic grasping platform, transforms, grasp synthesis, and closed-loop controllers."""
import os
import tempfile
import unittest

import numpy as np
import trimesh

from src.next.symmetry import SymmetryGroupManager
from src.robot.closed_loop import ClosedLoopGraspRunner, verify_physical_grasp_contact
from src.robot.grasp_planner import CADGraspSynthesizer, SymmetryAwareGraspSelector
from src.robot.interfaces import CameraInterface, MockRobotArm6DoF, RGBDFrame
from src.robot.transforms import (
    HandEyeCalibration,
    SE3TemporalFilter,
    bop_mm_to_camera_m,
    camera_m_to_bop_mm,
    make_se3,
    se3_distance,
)


class _DummyMovingCamera(CameraInterface):
    def __init__(self, T_base_obj_m: np.ndarray, K: np.ndarray):
        self.T_obj = T_base_obj_m.copy()
        self.K = K.copy()
        self.fid = 0

    def get_object_pose(self, obj_id: int) -> np.ndarray:
        return self.T_obj.copy()

    def capture(self, T_base_cam_m=None) -> RGBDFrame:
        self.fid += 1
        T_cam = np.eye(4) if T_base_cam_m is None else T_base_cam_m
        T_c_o = np.linalg.inv(T_cam) @ self.T_obj
        return RGBDFrame(
            rgb=np.zeros((120, 160, 3), dtype=np.uint8),
            depth_mm=None,
            K=self.K,
            timestamp=float(self.fid),
            frame_id=self.fid,
            T_base_cam_m=T_cam,
            gt_objects=[{"obj_id": 1, "R": T_c_o[:3, :3], "t": T_c_o[:3, 3] * 1000.0, "T_base_obj_m": self.T_obj.copy()}],
        )


class TestRobotPlatform(unittest.TestCase):
    def test_hand_eye_and_unit_roundtrip(self):
        R = np.eye(3)
        t_mm = np.array([120.0, -45.0, 500.0])
        T_m = bop_mm_to_camera_m(R, t_mm)
        self.assertTrue(np.allclose(T_m[:3, 3], [0.12, -0.045, 0.50]))
        R2, t2 = camera_m_to_bop_mm(T_m)
        self.assertTrue(np.allclose(t2, t_mm))

        K = np.array([[600, 0, 320], [0, 600, 240], [0, 0, 1]], dtype=np.float64)
        cal = HandEyeCalibration(mode="eye_to_hand", T_mount=make_se3(np.diag([1, -1, -1]), [0.4, 0.0, 0.6]), K=K)
        T_base_obj = cal.object_in_base(R, t_mm)
        self.assertTrue(np.allclose(T_base_obj[:3, 3], [0.52, 0.045, 0.10]))

        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "cal.json")
            cal.save(p)
            cal2 = HandEyeCalibration.load(p)
            self.assertEqual(cal2.mode, "eye_to_hand")
            self.assertTrue(np.allclose(cal2.T_mount, cal.T_mount))

    def test_se3_temporal_filter_rejects_spike_and_tracks_motion(self):
        filt = SE3TemporalFilter(alpha_pos=0.6, alpha_rot=0.6, max_jump_m=0.08, confirm_jump_frames=2)
        T0 = make_se3(np.eye(3), [0.4, 0.0, 0.05])
        self.assertTrue(np.allclose(filt.update(T0), T0))
        # Single-frame outlier spike (30 cm jump) -> rejected
        T_spike = make_se3(np.eye(3), [0.7, 0.0, 0.05])
        T_after_spike = filt.update(T_spike)
        self.assertTrue(np.allclose(T_after_spike[:3, 3], T0[:3, 3]))
        # Smooth motion (2 cm) -> tracked
        T_move = make_se3(np.eye(3), [0.42, 0.0, 0.05])
        T_smooth = filt.update(T_move)
        self.assertGreater(T_smooth[0, 3], 0.408)

    def test_grasp_synthesis_and_closed_loop_beats_open_loop_on_push(self):
        box = trimesh.creation.box(extents=[50.0, 35.0, 30.0])  # mm
        synth = CADGraspSynthesizer(max_jaw_width_m=0.08)
        affs = synth.synthesize(box, max_grasps=8)
        self.assertGreater(len(affs), 0)

        sym = SymmetryGroupManager()
        sym.register_from_mesh(1, np.asarray(box.vertices))
        selector = SymmetryAwareGraspSelector(symmetry_manager=sym)

        K = np.array([[600, 0, 80], [0, 600, 60], [0, 0, 1]], dtype=np.float64)
        cal = HandEyeCalibration(mode="eye_to_hand", T_mount=make_se3(np.diag([1, -1, -1]), [0.45, 0.0, 0.45]), K=K)

        def perfect_perc(frame: RGBDFrame, stream: bool):
            g = frame.gt_objects[0]
            return {"detections": [{"obj_id": 1, "mask": np.ones((120, 160), dtype=bool), "score": 0.9}],
                    "poses": [{"obj_id": 1, "R": g["R"], "t": g["t"], "n_inliers": 30}],
                    "uncertainties": [None]}

        # Perturbation: human pushes object +45 mm along +X at step 3!
        T_init = make_se3(np.eye(3), [0.42, 0.0, 0.03])
        cam_open = _DummyMovingCamera(T_init, K)
        arm_open = MockRobotArm6DoF()
        runner_open = ClosedLoopGraspRunner(cam_open, arm_open, cal, perfect_perc, selector, sym)
        res_open = runner_open.run_dynamic_grasp_trial(
            1, affs, closed_loop=False,
            perturbation_fn=lambda s: cam_open.T_obj.__setitem__((0, 3), 0.465) if s == 3 else None,
        )
        self.assertFalse(res_open.success)  # Open-loop misses the 45 mm push!
        self.assertGreater(res_open.pos_err_mm, 35.0)

        cam_cl = _DummyMovingCamera(T_init, K)
        arm_cl = MockRobotArm6DoF()
        runner_cl = ClosedLoopGraspRunner(cam_cl, arm_cl, cal, perfect_perc, selector, sym)
        res_cl = runner_cl.run_dynamic_grasp_trial(
            1, affs, closed_loop=True,
            perturbation_fn=lambda s: cam_cl.T_obj.__setitem__((0, 3), 0.465) if s == 3 else None,
        )
        self.assertTrue(res_cl.success)  # Closed-loop replans and catches the pushed object!
        self.assertGreaterEqual(res_cl.replan_count, 1)
        self.assertLess(res_cl.pos_err_mm, 10.0)


if __name__ == "__main__":
    unittest.main()

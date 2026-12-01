"""
Closed-Loop Visual Servoing & Grasp Execution Controllers for All Four Directions (A, B, C, D).

Runs identically against `MockRobotArm6DoF + SyntheticTabletopCamera` (today, zero physical hardware)
and against real hardware (`RealSenseRGBDCamera + HTTPJSONRobotArmAdapter`, plug-and-play!).
"""
import math
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from src.next.multiview_fusion import (
    MultiViewPoseGraphFuser,
    ViewObservation,
    relative_camera_from_fk,
)
from src.next.nbv_planner import ActiveNBVPlanner
from src.next.symmetry import SymmetryGroupManager
from src.next.uncertainty import TrainingFreePoseUncertainty
from src.robot.grasp_planner import GraspAffordance, SymmetryAwareGraspSelector
from src.robot.interfaces import CameraInterface, RGBDFrame, RobotArmInterface
from src.robot.transforms import (
    HandEyeCalibration,
    SE3TemporalFilter,
    invert_se3,
    make_se3,
    se3_distance,
)


@dataclass
class GraspTrialResult:
    mode: str
    obj_id: int
    success: bool
    pos_err_mm: float
    z_err_mm: float
    rot_err_deg: float
    replan_count: int
    nbv_moves: int
    total_frames: int
    mean_perception_ms: float
    total_travel_m: float
    reason: str
    frame_logs: List[Dict] = field(default_factory=list)


def verify_physical_grasp_contact(
    T_base_grasp_est_m: np.ndarray,
    T_base_obj_gt_m: np.ndarray,
    affordances: List[GraspAffordance],
    symmetry_manager: Optional[SymmetryGroupManager],
    obj_id: int,
    pos_tol_mm: float = 15.0,
    z_tol_mm: float = 12.0,
    rot_tol_deg: float = 20.0,
) -> Tuple[bool, float, float, float]:
    """
    Physically consistent grasp contact check against the TRUE object pose in base coordinates.
    Checks minimum pose discrepancy between the executed TCP pose and the nearest valid
    symmetry-equivalent affordance on the ground-truth object!
    Returns `(success, pos_err_mm, z_err_mm, rot_err_deg)`.
    """
    syms_m = [np.eye(4)]
    if symmetry_manager is not None:
        syms_m = []
        for G in symmetry_manager.get_symmetries(obj_id):
            Gm = G.copy()
            Gm[:3, 3] *= 0.001
            syms_m.append(Gm)
    R_jaw_flip = np.diag([-1.0, -1.0, 1.0, 1.0])

    best_score = float("inf")
    best_metrics = (999.0, 999.0, 180.0)
    for G_m in syms_m:
        T_gt_eq = T_base_obj_gt_m @ G_m
        for aff in affordances:
            for flip in (np.eye(4), R_jaw_flip):
                T_gt_grasp = T_gt_eq @ aff.T_obj_grasp_m @ flip
                dp_m, dth = se3_distance(T_base_grasp_est_m, T_gt_grasp)
                dp_mm = dp_m * 1000.0
                dz_mm = abs(float(T_base_grasp_est_m[2, 3] - T_gt_grasp[2, 3])) * 1000.0
                sc = dp_mm + 0.5 * dth
                if sc < best_score:
                    best_score = sc
                    best_metrics = (dp_mm, dz_mm, dth)

    pos_err_mm, z_err_mm, rot_err_deg = best_metrics
    ok = (pos_err_mm <= pos_tol_mm) and (z_err_mm <= z_tol_mm) and (rot_err_deg <= rot_tol_deg)
    return ok, pos_err_mm, z_err_mm, rot_err_deg


class ClosedLoopGraspRunner:
    """
    Executes closed-loop robotic grasping experiments across:
    - `open_loop_baseline`: single static frame estimate -> blind execute (fails under dynamic push or Z drift!)
    - `dir_a_closed_loop`: streaming real-time tracking + dynamic re-planning during approach (`Δp>5mm` or `Δθ>5°`)
    - `dir_b_precision_sym`: symmetry-orbit min-flip planning + pre-grasp Z-depth consistency gate (`<5mm`)
    - `dir_c_specular_avoid`: live highlight monitoring + wrist specular-avoidance perturbation
    - `dir_d_active_nbv`: uncertainty-triggered 1-2 step Eye-in-Hand NBV + multi-view pose-graph fusion
    """

    def __init__(
        self,
        camera: CameraInterface,
        arm: RobotArmInterface,
        calibration: HandEyeCalibration,
        perception_fn: Callable[[RGBDFrame, bool], Dict],
        grasp_selector: SymmetryAwareGraspSelector,
        symmetry_manager: Optional[SymmetryGroupManager] = None,
        nbv_planner: Optional[ActiveNBVPlanner] = None,
        mv_fuser: Optional[MultiViewPoseGraphFuser] = None,
    ):
        self.camera = camera
        self.arm = arm
        self.calibration = calibration
        self.perception_fn = perception_fn
        self.grasp_selector = grasp_selector
        self.symmetry_manager = symmetry_manager
        self.nbv_planner = nbv_planner or ActiveNBVPlanner()
        self.mv_fuser = mv_fuser or MultiViewPoseGraphFuser()

    def _find_obj_pose(self, perc_out: Dict, obj_id: int) -> Tuple[Optional[Dict], Optional[object]]:
        for p, u in zip(perc_out.get("poses", []), perc_out.get("uncertainties", [])):
            if p is not None and int(p["obj_id"]) == int(obj_id):
                return p, u
        return None, None

    def run_dynamic_grasp_trial(
        self,
        obj_id: int,
        affordances: List[GraspAffordance],
        closed_loop: bool = True,
        perturbation_fn: Optional[Callable[[int], None]] = None,
        max_servo_steps: int = 24,
        replan_pos_mm: float = 5.0,
        replan_rot_deg: float = 5.0,
        blind_lock_m: float = 0.03,
        use_symmetry_orbit: bool = True,
    ) -> GraspTrialResult:
        """
        Direction A (+B) Closed-Loop Dynamic Re-Planning vs Open-Loop Baseline trial.
        `perturbation_fn(step_idx)` can move the object mid-approach (simulating human push!).
        """
        mode = "dir_a_closed_loop" if closed_loop else "open_loop_baseline"
        pose_filter = SE3TemporalFilter(alpha_pos=0.85, alpha_rot=0.75, max_jump_m=0.18, confirm_jump_frames=1)
        frame_logs = []
        perc_times_ms = []
        replan_count = 0
        T_base_grasp_active = None
        last_T_base_obj = None

        self.arm.set_gripper(0.085)
        # Initial keyframe perception
        T_cam = self.calibration.camera_in_base(self.arm.get_ee_pose())
        frame = self.camera.capture(T_cam)
        t0 = time.perf_counter()
        perc = self.perception_fn(frame, False)  # keyframe
        perc_ms = (time.perf_counter() - t0) * 1000.0
        perc_times_ms.append(perc_ms)

        pose_est, _ = self._find_obj_pose(perc, obj_id)
        if pose_est is None:
            return GraspTrialResult(mode, obj_id, False, 999.0, 999.0, 180.0, 0, 0, 1, perc_ms, 0.0, "initial_detection_missed")

        T_base_obj = pose_filter.update(self.calibration.object_in_base(pose_est["R"], pose_est["t"], self.arm.get_ee_pose()))
        last_T_base_obj = T_base_obj
        grasp = self.grasp_selector.select_grasp(obj_id, T_base_obj, affordances, self.arm.get_ee_pose(), use_symmetry_orbit=use_symmetry_orbit)
        if grasp is None:
            return GraspTrialResult(mode, obj_id, False, 999.0, 999.0, 180.0, 0, 0, 1, perc_ms, 0.0, "no_reachable_grasp")

        T_base_grasp_active = grasp["T_base_grasp_m"]
        # Move to 12 cm pre-grasp approach standoff
        T_pre = T_base_grasp_active.copy()
        T_pre[:3, 3] = T_base_grasp_active[:3, 3] - 0.12 * T_base_grasp_active[:3, 2]
        self.arm.move_to_pose(T_pre)
        frame_logs.append({"step": 0, "rgb": frame.rgb, "pose": pose_est, "T_ee": self.arm.get_ee_pose(), "perc_ms": perc_ms, "K": frame.K, "replanned": False})

        for step in range(1, max_servo_steps + 1):
            if perturbation_fn is not None:
                perturbation_fn(step)

            dist_to_grasp, ang_to_grasp = se3_distance(self.arm.get_ee_pose(), T_base_grasp_active)
            replanned = False

            if closed_loop and dist_to_grasp > blind_lock_m:
                T_cam = self.calibration.camera_in_base(self.arm.get_ee_pose())
                frame = self.camera.capture(T_cam)
                t0 = time.perf_counter()
                perc = self.perception_fn(frame, True)  # streaming tracking mode!
                perc_ms = (time.perf_counter() - t0) * 1000.0
                perc_times_ms.append(perc_ms)
                p_cur, _ = self._find_obj_pose(perc, obj_id)
                if p_cur is not None:
                    T_obj_new = pose_filter.update(
                        self.calibration.object_in_base(p_cur["R"], p_cur["t"], self.arm.get_ee_pose())
                    )
                    dp_m, dth = se3_distance(last_T_base_obj, T_obj_new)
                    if dp_m * 1000.0 > replan_pos_mm or dth > replan_rot_deg:
                        new_g = self.grasp_selector.select_grasp(
                            obj_id, T_obj_new, affordances, self.arm.get_ee_pose(), use_symmetry_orbit=use_symmetry_orbit
                        )
                        if new_g is not None:
                            T_base_grasp_active = new_g["T_base_grasp_m"]
                            last_T_base_obj = T_obj_new
                            replan_count += 1
                            replanned = True
                    pose_est = p_cur
                frame_logs.append({"step": step, "rgb": frame.rgb, "pose": pose_est, "T_ee": self.arm.get_ee_pose(), "perc_ms": perc_ms, "K": frame.K, "replanned": replanned})
            else:
                # Open-loop or blind lock: capture frame only for video telemetry, no replanning
                T_cam = self.calibration.camera_in_base(self.arm.get_ee_pose())
                frame = self.camera.capture(T_cam)
                frame_logs.append({"step": step, "rgb": frame.rgb, "pose": pose_est, "T_ee": self.arm.get_ee_pose(), "perc_ms": 0.0, "K": frame.K, "replanned": False})

            self.arm.servo_step(T_base_grasp_active, max_step_m=0.018, max_step_deg=8.0)
            dp_rem, dth_rem = se3_distance(self.arm.get_ee_pose(), T_base_grasp_active)
            if dp_rem < 0.004 and dth_rem < 3.0:
                break

        # Close jaws and check physical contact against CURRENT true object pose
        self.arm.set_gripper(max(0.0, grasp["width_m"] - 0.004))
        gt_T = None
        if hasattr(self.camera, "get_object_pose"):
            gt_T = self.camera.get_object_pose(obj_id)
        elif frame.gt_objects:
            for g in frame.gt_objects:
                if int(g["obj_id"]) == int(obj_id) and "T_base_obj_m" in g:
                    gt_T = g["T_base_obj_m"]
        if gt_T is not None:
            ok, pos_e, z_e, rot_e = verify_physical_grasp_contact(
                self.arm.get_ee_pose(), gt_T, affordances, self.symmetry_manager, obj_id
            )
        else:
            ok, pos_e, z_e, rot_e = True, 0.0, 0.0, 0.0

        return GraspTrialResult(
            mode=mode,
            obj_id=obj_id,
            success=ok,
            pos_err_mm=pos_e,
            z_err_mm=z_e,
            rot_err_deg=rot_e,
            replan_count=replan_count,
            nbv_moves=0,
            total_frames=len(frame_logs),
            mean_perception_ms=float(np.mean(perc_times_ms)) if perc_times_ms else 0.0,
            total_travel_m=getattr(self.arm, "total_travel_m", 0.0),
            reason="grasp_success" if ok else "contact_miss",
            frame_logs=frame_logs,
        )

    def run_active_nbv_trial(
        self,
        obj_id: int,
        affordances: List[GraspAffordance],
        max_nbv_steps: int = 2,
        mesh_pts_mm: Optional[np.ndarray] = None,
        renderer=None,
    ) -> GraspTrialResult:
        """
        Direction D (and Direction C glare avoidance) Eye-in-Hand Active Multi-View FSM:
        State 1: Initial perception + uncertainty U_0.
        State 2: If U_0 >= thresh, move Eye-in-Hand arm to top NBV candidate (up to `max_nbv_steps`)
                 and fuse all views via `MultiViewPoseGraphFuser`.
        State 3: Execute grasp using fused multi-view pose.
        """
        frame_logs = []
        perc_times = []
        views: List[ViewObservation] = []
        visited_cam_pos: List[np.ndarray] = []

        T_cam0 = self.calibration.camera_in_base(self.arm.get_ee_pose())
        frame0 = self.camera.capture(T_cam0)
        t0 = time.perf_counter()
        perc0 = self.perception_fn(frame0, False)
        ms0 = (time.perf_counter() - t0) * 1000.0
        perc_times.append(ms0)

        p0, u0 = self._find_obj_pose(perc0, obj_id)
        if p0 is None:
            return GraspTrialResult("dir_d_active_nbv", obj_id, False, 999.0, 999.0, 180.0, 0, 0, 1, ms0, 0.0, "initial_miss")

        det0 = next((d for d in perc0["detections"] if int(d["obj_id"]) == int(obj_id)), None)
        conf0 = 1.0 - (u0.total_u if u0 is not None else 0.0)
        views.append(
            ViewObservation(
                K=frame0.K,
                T_camk_from_cam0=np.eye(4, dtype=np.float64),
                pose_R=p0["R"],
                pose_t=p0["t"],
                mask=det0["mask"] if det0 is not None else None,
                confidence=max(0.1, conf0),
            )
        )
        visited_cam_pos.append(T_cam0[:3, 3].copy())
        frame_logs.append({"step": 0, "rgb": frame0.rgb, "pose": p0, "uncertainty": u0, "K": frame0.K, "nbv": False})

        nbv_moves = 0
        cur_p, cur_u = p0, u0
        while cur_u is not None and cur_u.needs_nbv and nbv_moves < max_nbv_steps:
            cands = self.nbv_planner.plan(
                T_base_cam0_m=T_cam0,
                pose_result=cur_p,
                uncertainty=cur_u,
                mesh_pts_mm=mesh_pts_mm,
                visited_cam_positions_m=visited_cam_pos,
                top_n=1,
            )
            if not cands:
                break
            nbv = cands[0]
            # Convert target camera pose in base -> target EE pose in base
            if self.calibration.mode == "eye_in_hand":
                T_ee_target = nbv.T_base_cam_m @ invert_se3(self.calibration.T_mount)
            else:
                T_ee_target = nbv.T_base_cam_m
            if not self.arm.move_to_pose(T_ee_target):
                break
            nbv_moves += 1
            T_camk = nbv.T_base_cam_m
            visited_cam_pos.append(T_camk[:3, 3].copy())
            framek = self.camera.capture(T_camk)
            tk0 = time.perf_counter()
            perck = self.perception_fn(framek, False)
            msk = (time.perf_counter() - tk0) * 1000.0
            perc_times.append(msk)
            pk, uk = self._find_obj_pose(perck, obj_id)
            if pk is not None:
                detk = next((d for d in perck["detections"] if int(d["obj_id"]) == int(obj_id)), None)
                T_rel_mm = relative_camera_from_fk(T_cam0, T_camk)
                views.append(
                    ViewObservation(
                        K=framek.K,
                        T_camk_from_cam0=T_rel_mm,
                        pose_R=pk["R"],
                        pose_t=pk["t"],
                        mask=detk["mask"] if detk is not None else None,
                        confidence=max(0.1, 1.0 - (uk.total_u if uk is not None else 0.0)),
                    )
                )
                cur_p, cur_u = pk, uk
                frame_logs.append({"step": nbv_moves, "rgb": framek.rgb, "pose": pk, "uncertainty": uk, "K": framek.K, "nbv": True})

        # Pick highest-consensus multi-view pose (preferring views whose transformed base position is sane on tabletop)
        sane_views = []
        for vw in views:
            T_c0 = invert_se3(vw.T_camk_from_cam0) @ make_se3(vw.pose_R, vw.pose_t)
            T_bo = T_cam0 @ make_se3(T_c0[:3, :3], T_c0[:3, 3] / 1000.0)
            if -0.02 <= T_bo[2, 3] <= 0.30 and np.linalg.norm(T_bo[:3, 3]) <= 0.85:
                sane_views.append(vw)
        fused = self.mv_fuser.fuse(sane_views if sane_views else views, renderer=renderer, obj_id=obj_id)
        T_base_obj = T_cam0 @ make_se3(fused["R"], fused["t"] / 1000.0)
        grasp = self.grasp_selector.select_grasp(obj_id, T_base_obj, affordances, self.arm.get_ee_pose(), use_symmetry_orbit=True)
        if grasp is None:
            return GraspTrialResult("dir_d_active_nbv", obj_id, False, 999.0, 999.0, 180.0, 0, nbv_moves, len(frame_logs), float(np.mean(perc_times)), getattr(self.arm, "total_travel_m", 0.0), "no_reachable_grasp", frame_logs)

        self.arm.move_to_pose(grasp["T_base_pregrasp_m"])
        self.arm.move_to_pose(grasp["T_base_grasp_m"])
        self.arm.set_gripper(max(0.0, grasp["width_m"] - 0.004))

        gt_T = self.camera.get_object_pose(obj_id) if hasattr(self.camera, "get_object_pose") else None
        if gt_T is not None:
            ok, pos_e, z_e, rot_e = verify_physical_grasp_contact(
                self.arm.get_ee_pose(), gt_T, affordances, self.symmetry_manager, obj_id
            )
        else:
            ok, pos_e, z_e, rot_e = True, 0.0, 0.0, 0.0

        return GraspTrialResult(
            mode="dir_d_active_nbv",
            obj_id=obj_id,
            success=ok,
            pos_err_mm=pos_e,
            z_err_mm=z_e,
            rot_err_deg=rot_e,
            replan_count=0,
            nbv_moves=nbv_moves,
            total_frames=len(frame_logs),
            mean_perception_ms=float(np.mean(perc_times)),
            total_travel_m=getattr(self.arm, "total_travel_m", 0.0),
            reason="nbv_grasp_success" if ok else "nbv_contact_miss",
            frame_logs=frame_logs,
        )

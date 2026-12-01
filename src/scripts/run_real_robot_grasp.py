"""
Plug-and-Play Real Hardware Runner for Closed-Loop Robotic Grasping & Live HUD Video Recording.

Ready to run the moment a real RGB-D camera (`realsense` / `opencv`) and 6-DoF arm REST bridge
(`--arm_url`) are connected — ZERO algorithm code edits needed!
Also supports `--camera mock --arm_url mock` for dry-run verification without hardware.
"""
import argparse
import json
import os
import os.path as osp
from typing import Optional

import numpy as np

from src.model.sam2 import load_sam2
from src.next.batched_refiner import BatchedPoseConfig
from src.next.custom_6d import CustomObjectSpec, UnifiedCustom6DPipeline
from src.next.decoupled_refine import DecoupledRefineConfig
from src.next.shared_features import SharedDINOv3Encoder
from src.robot.closed_loop import ClosedLoopGraspRunner
from src.robot.grasp_planner import CADGraspSynthesizer, SymmetryAwareGraspSelector
from src.robot.hud_video import draw_oriented_bbox_and_axes, render_hud_panel, write_mp4_h264
from src.robot.interfaces import (
    HTTPJSONRobotArmAdapter,
    MockRobotArm6DoF,
    OpenCVUSBCamera,
    RealSenseRGBDCamera,
    SyntheticTabletopCamera,
)
from src.robot.transforms import HandEyeCalibration, make_se3


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--camera", choices=("realsense", "opencv", "mock"), default="realsense")
    p.add_argument("--camera_id", type=int, default=0, help="OpenCV device index if --camera opencv")
    p.add_argument("--arm_url", default="http://127.0.0.1:8080", help="REST bridge URL, or 'mock'")
    p.add_argument("--hand_eye", required=True, help="Path to HandEyeCalibration JSON")
    p.add_argument("--manifest", default="assets/complex_objects/manifest.json")
    p.add_argument("--obj_id", type=int, required=True)
    p.add_argument("--mode", choices=("open_loop", "closed_loop", "active_nbv"), default="closed_loop")
    p.add_argument("--sam2_size", choices=("small", "large"), default="small")
    p.add_argument("--use_rgbd", action="store_true", default=True)
    p.add_argument("--specular", action="store_true", default=True)
    p.add_argument("--save_video", default=None, help="Optional output H.264 MP4 path for HUD recording")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    with open(args.manifest) as f:
        manifest = json.load(f)

    cal = HandEyeCalibration.load(args.hand_eye)
    specs = [
        CustomObjectSpec(obj_id=o["obj_id"], name=o["name"], mesh_path=o["ply_path"], unit=o.get("unit", "mm"), metallic=bool(o.get("metallic", False)))
        for o in manifest["objects"]
    ]
    sam_cfg = "configs/sam2.1/sam2.1_hiera_s.yaml" if args.sam2_size == "small" else "configs/sam2.1/sam2.1_hiera_l.yaml"
    sam_ckpt = "sam2_repo/checkpoints/sam2.1_hiera_small.pt" if args.sam2_size == "small" else "sam2_repo/checkpoints/sam2.1_hiera_large.pt"
    sam_m = load_sam2(sam_cfg, sam_ckpt, "cuda")
    encoder = SharedDINOv3Encoder(device="cuda", amp=True)

    pipe = UnifiedCustom6DPipeline(
        specs=specs, sam_model=sam_m, encoder=encoder,
        pose_cfg=BatchedPoseConfig(
            n_hyp=3, refine_iters=2, batch_refine=True, pnp_workers=6,
            use_symmetry_diversity=True, use_decoupled_refine=True,
            decoupled_use_rgbd=args.use_rgbd, use_specular_weights=args.specular,
            adaptive_thin_cover=True,
        ),
        decoupled_cfg=DecoupledRefineConfig(sil_weight=0.30, use_rgbd=args.use_rgbd, depth_weight=0.30),
        points_per_side=16, conf_thresh=0.35, use_specular_preprocess=args.specular, device="cuda",
    )

    synth = CADGraspSynthesizer(max_jaw_width_m=0.085)
    mesh_mm = pipe.renderer.trimesh_mm(args.obj_id)
    affs = synth.synthesize(mesh_mm, max_grasps=12)
    ext_mm = np.asarray(mesh_mm.extents, dtype=np.float64)
    selector = SymmetryAwareGraspSelector(symmetry_manager=pipe.symmetry)

    if args.camera == "realsense":
        cam = RealSenseRGBDCamera()
    elif args.camera == "opencv":
        cam = OpenCVUSBCamera(device_index=args.camera_id, K=cal.K)
    else:
        spec_d = next(o for o in manifest["objects"] if o["obj_id"] == args.obj_id)
        cam = SyntheticTabletopCamera({args.obj_id: {"mesh_path": spec_d["ply_path"], "unit": "mm", "T_base_obj_m": make_se3(np.eye(3), [0.45, 0.0, 0.04])}}, K=cal.K)

    arm = MockRobotArm6DoF() if args.arm_url == "mock" else HTTPJSONRobotArmAdapter(args.arm_url)

    def perc_fn(frame, use_stream: bool):
        return pipe.detect_and_estimate(frame.rgb, frame.K, depth_mm=frame.depth_mm, use_streaming=use_stream)

    runner = ClosedLoopGraspRunner(cam, arm, cal, perc_fn, selector, pipe.symmetry)
    try:
        if args.mode == "active_nbv":
            res = runner.run_active_nbv_trial(args.obj_id, affs, max_nbv_steps=2, mesh_pts_mm=np.asarray(mesh_mm.vertices), renderer=pipe.renderer)
        else:
            res = runner.run_dynamic_grasp_trial(args.obj_id, affs, closed_loop=(args.mode == "closed_loop"))
        print(
            f"[RealRobotGrasp] mode={res.mode} obj={args.obj_id} success={res.success} "
            f"pos_err={res.pos_err_mm:.1f}mm z_err={res.z_err_mm:.1f}mm replans={res.replan_count} "
            f"nbv={res.nbv_moves} mean_perc={res.mean_perception_ms:.1f}ms"
        )
        if args.save_video and res.frame_logs:
            frames = []
            for item in res.frame_logs:
                vis = draw_oriented_bbox_and_axes(item["rgb"], item["pose"]["R"], item["pose"]["t"], item["K"], ext_mm)
                vis = render_hud_panel(
                    vis,
                    title=f"StreamSym-6D Real Robot ({args.mode}) | obj {args.obj_id}",
                    metrics_lines=[f"Step {item['step']} | Perc: {item.get('perc_ms', 0.0):.1f} ms | Replan: {item.get('replanned', False)}"],
                    badge_text="ACTIVE" if args.mode != "open_loop" else "OPEN-LOOP",
                )
                frames.append(vis)
            write_mp4_h264(frames, args.save_video, fps=10.0)
            print(f"Saved real-robot HUD video to {args.save_video}")
    finally:
        cam.close()
        pipe.close()


if __name__ == "__main__":
    main()

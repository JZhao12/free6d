import argparse
import os
import os.path as osp

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
import pyrender
import trimesh
from PIL import Image

from src.utils.bop_meta import seg_template_hw
from src.utils.trimesh_utils import as_mesh, get_obj_diameter


def render(
    mesh,
    output_dir,
    obj_poses,
    img_size,
    intrinsic,
    light_itensity=0.6,
    is_tless=False,
    re_center_transform=np.eye(4),
):
    # camera pose is fixed as np.eye(4)
    cam_pose = np.eye(4)
    # convert openCV camera
    cam_pose[1, 1] = -1
    cam_pose[2, 2] = -1
    # create scene config
    ambient_light = np.array([0.02, 0.02, 0.02, 1.0])
    if light_itensity != 0.6:
        ambient_light = np.array([1.0, 1.0, 1.0, 1.0])
    scene = pyrender.Scene(
        bg_color=np.array([0.0, 0.0, 0.0, 0.0]), ambient_light=ambient_light
    )
    light = pyrender.SpotLight(
        color=np.ones(3),
        intensity=light_itensity,
        innerConeAngle=np.pi / 16.0,
        outerConeAngle=np.pi / 6.0,
    )
    scene.add(light, pose=cam_pose)

    # create camera and render engine
    fx, fy, cx, cy = intrinsic[0][0], intrinsic[1][1], intrinsic[0][2], intrinsic[1][2]
    camera = pyrender.IntrinsicsCamera(
        fx=fx, fy=fy, cx=cx, cy=cy, znear=0.05, zfar=100000
    )
    scene.add(camera, pose=cam_pose)
    render_engine = pyrender.OffscreenRenderer(img_size[1], img_size[0])
    try:
        cad_node = scene.add(mesh, pose=np.eye(4), name="cad")

        for idx_frame in range(obj_poses.shape[0]):
            scene.set_pose(cad_node, obj_poses[idx_frame] @ re_center_transform)
            rgb, depth = render_engine.render(scene, pyrender.constants.RenderFlags.RGBA)
            rgb = Image.fromarray(np.uint8(rgb))
            rgb.save(osp.join(output_dir, f"{idx_frame:06d}.png"))
    finally:
        render_engine.delete()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cad_path", nargs="?", help="Path to the model file")
    parser.add_argument("obj_pose", nargs="?", help="Path to the pose file")
    parser.add_argument(
        "output_dir", nargs="?", help="Path to where the final files will be saved"
    )
    parser.add_argument("gpus_devices", nargs="?", help="GPU devices")
    parser.add_argument("disable_output", nargs="?", help="Disable output of blender")
    parser.add_argument("light_itensity", nargs="?", type=float, default=0.6, help="Light itensity")
    parser.add_argument("radius", nargs="?", type=float, default=1, help="Distance from camera to object")
    parser.add_argument(
        "--unit",
        choices=["auto", "mm", "m"],
        default="auto",
        help=(
            "Unit of the CAD model: mm (all BOP datasets), m, or auto "
            "(guess from the size: models larger than 100 in twice the norm of their extents "
            "are taken as mm; wrong for parts smaller than about 29 mm)"
        ),
    )
    args = parser.parse_args()
    print(args)
    is_hot3d = "hot3d" in args.output_dir
    if args.gpus_devices is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpus_devices)
    poses = np.load(args.obj_pose)
    # Convert predefined pose translations from mm to metres
    poses[:, :3, 3] = poses[:, :3, 3] / 1000.0
    if args.radius != 1:
        poses[:, :3, 3] = poses[:, :3, 3] * args.radius
    img_size = seg_template_hw(args.output_dir)
    if "tless" in args.output_dir:
        intrinsic = np.asarray(
            [1075.65091572, 0.0, 360, 0.0, 1073.90347929, 270, 0.0, 0.0, 1.0]
        ).reshape(3, 3)
        is_tless = True
    else:
        intrinsic = np.array(
            [[572.4114, 0.0, 325.2611], [0.0, 573.57043, 242.04899], [0.0, 0.0, 1.0]]
        )
        is_tless = False

    # Load mesh (preserving all geometries, node transforms, textures, and colors for Scenes)
    mesh = as_mesh(trimesh.load_mesh(args.cad_path))

    if args.unit == "auto":
        # custom CAD models of unknown unit: size heuristic (fails for parts smaller than ~29 mm)
        in_mm = get_obj_diameter(args.cad_path) > 100
    else:
        in_mm = args.unit == "mm"

    # Renderer works in metres. HOT3D obj_000023 is already in metres; other HOT3D models are in mm.
    scale_to_m = ("obj_000023" not in args.cad_path) if is_hot3d else in_mm
    if scale_to_m:
        mesh.apply_scale(0.001)

    # Re-center object at the origin after scaling to metres so centroid is in metres
    re_center_transform = np.eye(4)
    re_center_transform[:3, 3] = -mesh.bounding_box.centroid
    print(f"Object center at {mesh.bounding_box.centroid}")

    if is_tless:
        # setting uniform colors for mesh
        color = 0.4
        mesh.visual.face_colors = np.ones((len(mesh.faces), 3)) * color
        mesh.visual.vertex_colors = np.ones((len(mesh.vertices), 3)) * color
        py_mesh = pyrender.Mesh.from_trimesh(mesh, smooth=False)
    else:
        smooth = getattr(mesh.visual, "kind", None) != "face"
        py_mesh = pyrender.Mesh.from_trimesh(mesh, smooth=smooth)

    os.makedirs(args.output_dir, exist_ok=True)
    render(
        output_dir=args.output_dir,
        mesh=py_mesh,
        obj_poses=poses,
        intrinsic=intrinsic,
        img_size=img_size,
        light_itensity=args.light_itensity,
        re_center_transform=re_center_transform,
    )

import logging
import os

import numpy as np
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

from src.utils.inout import get_root_project


def opencv2opengl(cam_matrix_world):
    transform = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
    if len(cam_matrix_world.shape) == 2:
        return np.matmul(transform, cam_matrix_world)
    transform = np.tile(transform, (cam_matrix_world.shape[0], 1, 1))
    return np.matmul(transform, cam_matrix_world)


def combine_R_and_T(R, T, scale_translation=1.0):
    matrix4x4 = np.eye(4)
    matrix4x4[:3, :3] = np.array(R).reshape(3, 3)
    matrix4x4[:3, 3] = np.array(T).reshape(-1) * scale_translation
    return matrix4x4


def geodesic_numpy(R1, R2):
    theta = (np.trace(R2.dot(R1.T)) - 1) / 2
    theta = np.clip(theta, -1, 1)
    return np.degrees(np.arccos(theta))


def get_obj_poses_from_template_level(
    level, pose_distribution, return_cam=False, return_index=False
):
    root_project = get_root_project()
    if return_cam:
        obj_poses_path = os.path.join(
            root_project, f"src/poses/predefined_poses/cam_poses_level{level}.npy"
        )
        obj_poses = np.load(obj_poses_path)
    else:
        obj_poses_path = os.path.join(
            root_project, f"src/poses/predefined_poses/obj_poses_level{level}.npy"
        )
        obj_poses = np.load(obj_poses_path)

    if pose_distribution == "all":
        if return_index:
            index = np.arange(len(obj_poses))
            return index, obj_poses
        return obj_poses
    elif pose_distribution == "upper":
        cam_poses_path = os.path.join(
            root_project, f"src/poses/predefined_poses/cam_poses_level{level}.npy"
        )
        cam_poses = np.load(cam_poses_path)
        mask = cam_poses[:, 2, 3] >= 0
        if return_index:
            index = np.arange(len(obj_poses))[mask]
            return index, obj_poses[mask]
        return obj_poses[mask]
    raise ValueError(f"Unknown pose_distribution '{pose_distribution}', expected 'all' or 'upper'")


def load_index_level_in_level2(level, pose_distribution):
    root_repo = get_root_project()
    index_path = os.path.join(
        root_repo,
        f"src/poses/predefined_poses/idx_{pose_distribution}_level{level}_in_level2.npy",
    )
    return np.load(index_path)


def extract_inplane_from_pose(pose):
    return Rotation.from_matrix(pose).as_euler("zyx", degrees=True)[0]


def convert_inplane_to_rotation(inplane):
    return Rotation.from_euler("z", -inplane, degrees=True).as_matrix()


def compute_inplane(rot_query_openCV, rot_template_openCV):
    delta = rot_template_openCV.dot(rot_query_openCV.T)
    inp = extract_inplane_from_pose(delta)
    R_inp = convert_inplane_to_rotation(inp)
    recovered_R1 = R_inp.dot(rot_template_openCV)
    err = geodesic_numpy(recovered_R1, rot_query_openCV)
    if err >= 15:
        logging.warning(f"Error of recovered in-plane pose is >= 15 deg: err={err:.2f}")
    return inp


class NearestTemplateFinder(object):
    def __init__(
        self,
        level_templates,
        pose_distribution,
        return_inplane,
        normalize_query_translation=True,
    ):
        self.level_templates = level_templates
        self.normalize_query_translation = normalize_query_translation
        self.pose_distribution = pose_distribution
        self.return_inplane = return_inplane

        self.avail_index, self.obj_template_poses = get_obj_poses_from_template_level(
            level_templates, pose_distribution, return_cam=False, return_index=True
        )

        # we use the location to find the nearest template on the sphere
        self.obj_template_openGL_poses = opencv2opengl(self.obj_template_poses)

    def search_nearest_template(self, obj_query_pose):
        obj_query_openGL_pose = opencv2opengl(obj_query_pose)
        obj_query_openGL_location = obj_query_openGL_pose[:, 2, :3]  # Mx3
        obj_template_openGL_locations = self.obj_template_openGL_poses[:, 2, :3]  # Nx3

        distances = cdist(obj_query_openGL_location, obj_template_openGL_locations)
        best_index_in_pose_distribution = np.argmin(distances, axis=-1)  # M
        if self.return_inplane:
            nearest_poses = self.obj_template_poses[best_index_in_pose_distribution]
            inplanes = np.zeros(len(obj_query_pose))
            for idx in range(len(obj_query_pose)):
                rot_query_openCV = obj_query_pose[idx, :3, :3]
                rot_template_openCV = nearest_poses[idx, :3, :3]
                inplanes[idx] = compute_inplane(rot_query_openCV, rot_template_openCV)
            return self.avail_index[best_index_in_pose_distribution], inplanes
        return self.avail_index[best_index_in_pose_distribution]

    def search_nearest_query(self, obj_query_pose):
        """Search nearest query closest to each template pose."""
        obj_query_openGL_pose = opencv2opengl(obj_query_pose)
        obj_query_openGL_location = obj_query_openGL_pose[:, 2, :3]  # Mx3
        obj_template_openGL_locations = self.obj_template_openGL_poses[:, 2, :3]  # Nx3
        distances = cdist(obj_template_openGL_locations, obj_query_openGL_location)
        return np.argmin(distances, axis=-1)

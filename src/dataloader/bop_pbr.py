"""
Reference templates picked from the BlenderProc4BOP `train_pbr` split of a BOP dataset,
replicating the template selection of the CNOS baseline with BlenderProc templates (row 7
of Table 1 of its paper). Selected with `model.onboarding_config.rendering_type=pbr` in
run_inference.py.

Visual check (one grid of templates per object):
    python -m src.dataloader.bop_pbr ycbv [--root datasets/bop23_challenge] [--level 0] [--out logs/pbr_templates]
"""
import argparse
import logging
import os
import os.path as osp
import time

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image
from tqdm import tqdm

from src.dataloader.base_bop import BaseBOP
from src.dataloader.bop import load_rgb_uint8
from src.poses.utils import (
    combine_R_and_T,
    get_obj_poses_from_template_level,
)
from src.utils.bbox_utils import CropResizePad
from src.utils.inout import load_json, save_json


def _view_direction(R, t):
    """Unit camera-centre direction in object coordinates: c = -R^T t / ||t||."""
    c = -np.einsum("...ji,...j->...i", R, t)
    norm = np.linalg.norm(t, axis=-1, keepdims=True)
    return c / np.clip(norm, 1e-12, None)


class BOPTemplatePBR(BaseBOP):
    """
    For every viewpoint of the template level, the template of an object is the instance
    of the first `max_num_scenes` scenes (x `max_num_frames` frames) of `<root_dir>/train_pbr`
    whose camera-to-object viewing direction `-R^T t / ||t||` is the closest, among the
    instances that are more than `min_visib_fract` visible. Each template is cropped to
    `mask_visib`, ImageNet-normalized, and zeroed outside the mask so its normalized
    background equals 0.0, matching `BOPTemplate` and `CustomDINOv3`.

    Template selection is lazy: `select_templates()` is deferred until the first
    `__getitem__` or an explicit `ensure_selected()` call so runs with cached descriptors
    skip scanning `train_pbr` annotations.

    `template_dir` is the pyrender template folder of the dataset; it is only used to find
    the object ids and to store the descriptor cache next to the pyrender descriptors.
    """

    def __init__(
        self,
        root_dir,
        template_dir,
        obj_ids,
        processing_config,
        level_templates,
        pose_distribution,
        split="train_pbr",
        max_num_scenes=10,
        max_num_frames=1000,
        min_visib_fract=0.8,
        **kwargs,
    ):
        super().__init__(root_dir=root_dir, split=split)
        self.template_dir = template_dir
        self.obj_ids = list(obj_ids) if obj_ids is not None else self.find_obj_ids()
        assert len(self.obj_ids) > 0, f"No object found for {root_dir}"
        self.level_templates = level_templates
        self.pose_distribution = pose_distribution
        self.max_num_scenes = max_num_scenes
        self.max_num_frames = max_num_frames
        self.min_visib_fract = min_visib_fract
        self.processing_config = processing_config
        self.rgb_transform = T.Compose(
            [T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))]
        )
        self.proposal_processor = CropResizePad(self.processing_config.image_size)
        self.load_template_poses(level_templates, pose_distribution)
        self.list_scenes = None
        self.metaData = None

    def find_obj_ids(self):
        """Object ids from the pyrender template folders, else from models_info.json."""
        if osp.isdir(self.template_dir):
            obj_ids = sorted(
                int(name[4:10])
                for name in os.listdir(self.template_dir)
                if name.startswith("obj_")
                and osp.isdir(osp.join(self.template_dir, name))
            )
            if len(obj_ids) > 0:
                return obj_ids
        for cad_dir in ["models", "models_cad"]:
            models_info = osp.join(self.root_dir, cad_dir, "models_info.json")
            if osp.exists(models_info):
                return sorted(int(obj_id) for obj_id in load_json(models_info))
        raise FileNotFoundError(
            f"Neither obj_XXXXXX folders in {self.template_dir} nor models_info.json in {self.root_dir}"
        )

    def __len__(self):
        return len(self.obj_ids)

    def load_template_poses(self, level_templates, pose_distribution):
        if pose_distribution != "all":
            raise NotImplementedError
        self.template_poses = get_obj_poses_from_template_level(
            level_templates, pose_distribution
        )

    def _ensure_scenes(self):
        if self.list_scenes is None:
            split_dir = osp.join(self.root_dir, self.split)
            assert osp.isdir(split_dir), (
                f"{split_dir} not found: download the BlenderProc4BOP split with "
                f"src/scripts/download_train_pbr.sh"
            )
            self.load_list_scene(self.split)
            self.list_scenes = self.list_scenes[: self.max_num_scenes]

    def ensure_selected(self):
        """Lazily run `select_templates()` once and populate `self.metaData`."""
        if self.metaData is None:
            self._ensure_scenes()
            logging.info(
                f"Picking {len(self.template_poses)} PBR templates per object for "
                f"{len(self.obj_ids)} objects from the first {len(self.list_scenes)} scenes of "
                f"{osp.join(self.root_dir, self.split)}"
            )
            self.metaData = self.select_templates()
        return self.metaData

    def load_candidates(self):
        """
        Every instance of the selected scenes that is more than `min_visib_fract` visible:
        a DataFrame (scene_id, frame_id, idx_obj, obj_id, visib_fract, rgb_path) and the
        matching N x 4 x 4 object poses (cam_R_m2c, cam_t_m2c).
        """
        self._ensure_scenes()
        obj_ids = set(self.obj_ids)
        rows, poses = [], []
        for scene_path in tqdm(self.list_scenes, desc="Reading train_pbr annotations"):
            scene_id = int(osp.basename(scene_path))
            image_dir, ext = self.find_image_dir(scene_path)
            scene_gt = load_json(osp.join(scene_path, "scene_gt.json"))
            scene_gt_info = load_json(osp.join(scene_path, "scene_gt_info.json"))
            frame_ids = sorted(int(frame_id) for frame_id in scene_gt)[
                : self.max_num_frames
            ]
            for frame_id in frame_ids:
                rgb_path = osp.relpath(
                    osp.join(image_dir, f"{frame_id:06d}{ext}"), self.root_dir
                )
                frame_gt, frame_info = (
                    scene_gt[str(frame_id)],
                    scene_gt_info[str(frame_id)],
                )
                for idx_obj, (gt, info) in enumerate(zip(frame_gt, frame_info)):
                    if (
                        int(gt["obj_id"]) not in obj_ids
                        or float(info["visib_fract"]) <= self.min_visib_fract
                    ):
                        continue
                    rows.append(
                        (
                            scene_id,
                            frame_id,
                            idx_obj,
                            int(gt["obj_id"]),
                            float(info["visib_fract"]),
                            rgb_path,
                        )
                    )
                    poses.append(combine_R_and_T(gt["cam_R_m2c"], gt["cam_t_m2c"]))
        candidates = pd.DataFrame(
            rows,
            columns=[
                "scene_id",
                "frame_id",
                "idx_obj",
                "obj_id",
                "visib_fract",
                "rgb_path",
            ],
        )
        return candidates, np.stack(poses) if len(poses) else np.zeros((0, 4, 4))

    def select_templates(self):
        """
        One candidate per template viewpoint and object: the one whose camera-to-object
        viewing direction `-R^T t / ||t||` is closest to the template viewpoint.
        The selection is written atomically to `<root_dir>/<split>_templates_level<L>.json`
        for inspection (ignored if the dataset directory is read-only).
        """
        start_time = time.time()
        self._ensure_scenes()
        candidates, poses = self.load_candidates()
        template_dirs = _view_direction(
            self.template_poses[:, :3, :3], self.template_poses[:, :3, 3]
        )
        selected = []
        for obj_id in self.obj_ids:
            index_obj = np.flatnonzero(candidates["obj_id"].values == obj_id)
            assert len(index_obj) > 0, (
                f"obj {obj_id}: no instance with visib_fract > {self.min_visib_fract} in the "
                f"first {len(self.list_scenes)} scenes of {self.split}, increase max_num_scenes"
            )
            obj_poses = poses[index_obj]
            candidate_dirs = _view_direction(
                obj_poses[:, :3, :3], obj_poses[:, :3, 3]
            )
            cos_sim = template_dirs @ candidate_dirs.T  # (N_templates, N_candidates)
            nearest = np.argmax(cos_sim, axis=1)
            cosines = cos_sim[np.arange(len(template_dirs)), nearest]
            angles = np.degrees(np.arccos(np.clip(cosines, -1.0, 1.0)))
            for template_id, (idx, angle) in enumerate(zip(nearest, angles)):
                row = candidates.iloc[index_obj[idx]]
                selected.append(
                    {
                        "obj_id": int(obj_id),
                        "template_id": int(template_id),
                        "scene_id": int(row.scene_id),
                        "frame_id": int(row.frame_id),
                        "idx_obj": int(row.idx_obj),
                        "visib_fract": float(row.visib_fract),
                        "rgb_path": str(row.rgb_path),
                        "angle_deg": float(angle),
                    }
                )
            logging.info(
                f"obj {obj_id:3d}: {len(index_obj):6d} candidates, viewing-direction error "
                f"mean {angles.mean():.1f} deg, max {angles.max():.1f} deg, "
                f"{len(np.unique(nearest))} distinct frames"
            )
        metaData = pd.DataFrame(selected)
        selection_path = osp.join(
            self.root_dir, f"{self.split}_templates_level{self.level_templates}.json"
        )
        tmp_path = f"{selection_path}.tmp.{os.getpid()}"
        try:
            save_json(tmp_path, selected)
            os.replace(tmp_path, selection_path)
            logging.info(
                f"Selected {len(metaData)} PBR templates from {len(candidates)} candidates in "
                f"{time.time() - start_time:.1f}s, written to {selection_path}"
            )
        except OSError as exc:
            if osp.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            logging.warning(
                f"Selected {len(metaData)} PBR templates in {time.time() - start_time:.1f}s "
                f"but could not write {selection_path} ({exc}); continuing in memory"
            )
        return metaData

    def __getitem__(self, idx):
        self.ensure_selected()
        obj_id = self.obj_ids[idx]
        rows = self.metaData[self.metaData["obj_id"] == obj_id].sort_values(
            "template_id"
        )
        assert len(rows) == len(
            self.template_poses
        ), f"obj {obj_id}: {len(rows)} templates"
        templates, masks, boxes = [], [], []
        for row in rows.itertuples():
            mask_path = osp.join(
                self.root_dir,
                self.split,
                f"{row.scene_id:06d}",
                "mask_visib",
                f"{row.frame_id:06d}_{row.idx_obj:06d}.png",
            )
            with Image.open(mask_path) as mask_img:
                mask_gray = mask_img.convert("L")
                bbox = mask_gray.getbbox()
                if bbox is None:
                    logging.warning(f"Empty mask {mask_path}")
                    bbox = (0, 0, mask_gray.size[0], mask_gray.size[1])
                mask_np = np.array(mask_gray, dtype=np.float32) / 255.0
            boxes.append(bbox)

            rgb_np = load_rgb_uint8(osp.join(self.root_dir, row.rgb_path))
            # Zero cluttered scene background before bilinear resizing; normalized
            # background is then set to exact 0.0 below to match BOPTemplate/CustomDINOv3.
            rgb_t = torch.from_numpy(rgb_np.astype(np.float32) / 255.0) * (
                mask_np[..., None] > 0.5
            )
            templates.append(rgb_t)
            masks.append(torch.from_numpy(mask_np).unsqueeze(-1))

        templates = torch.stack(templates).permute(0, 3, 1, 2)
        masks = torch.stack(masks).permute(0, 3, 1, 2)
        boxes = torch.tensor(np.array(boxes), dtype=torch.long)
        templates_cropped = self.proposal_processor(images=templates, boxes=boxes)
        masks_cropped = self.proposal_processor(images=masks, boxes=boxes)
        fg_mask = (masks_cropped > 0.5).float()
        templates_norm = self.rgb_transform(templates_cropped) * fg_mask
        return {
            "templates": templates_norm,
            "template_masks": masks_cropped[:, 0, :, :],
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from omegaconf import OmegaConf
    from torchvision.utils import save_image

    parser = argparse.ArgumentParser(
        description="save a grid of the selected PBR templates per object"
    )
    parser.add_argument("dataset_name")
    parser.add_argument("--root", default="./datasets/bop23_challenge")
    parser.add_argument("--level", type=int, default=0)
    parser.add_argument("--out", default="./logs/pbr_templates")
    args = parser.parse_args()

    dataset = BOPTemplatePBR(
        root_dir=osp.join(args.root, "datasets", args.dataset_name),
        template_dir=osp.join(
            args.root, "datasets", "templates_pyrender", args.dataset_name
        ),
        obj_ids=None,
        processing_config=OmegaConf.create({"image_size": 224}),
        level_templates=args.level,
        pose_distribution="all",
    )
    dataset.ensure_selected()
    inv_rgb_transform = T.Normalize(
        mean=[-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225],
        std=[1 / 0.229, 1 / 0.224, 1 / 0.225],
    )
    out_dir = osp.join(args.out, args.dataset_name)
    os.makedirs(out_dir, exist_ok=True)
    for idx in tqdm(range(len(dataset)), desc="Saving template grids"):
        templates = inv_rgb_transform(dataset[idx]["templates"]).clamp(0, 1)
        save_image(
            templates, osp.join(out_dir, f"obj_{dataset.obj_ids[idx]:06d}.png"), nrow=7
        )
    angles = dataset.metaData["angle_deg"]
    print(
        f"{args.dataset_name}: {len(dataset)} objects x {len(dataset.template_poses)} templates, "
        f"viewing-direction error mean {angles.mean():.1f} deg, max {angles.max():.1f} deg; grids in {out_dir}"
    )

import copy
import logging

import numpy as np
import torch
import torchvision
from torchvision.ops.boxes import box_area

from src.utils.bbox_utils import force_binary_mask, xywh_to_xyxy, xyxy_to_xywh
from src.utils.inout import save_npz

lmo_object_ids = np.array(
    [
        1,
        5,
        6,
        8,
        9,
        10,
        11,
        12,
    ]
)  # object ID of occlusionLINEMOD is different


def mask_to_rle(binary_mask):
    """
    Uncompressed COCO RLE (column-major, counts start with the number of zeros),
    as expected by bop_toolkit / pycocotools. Vectorized version of the original
    per-pixel loop, same output.
    """
    binary_mask = np.asarray(binary_mask)
    rle = {"counts": [], "size": list(binary_mask.shape)}
    flat = binary_mask.ravel(order="F").astype(bool)
    if flat.size == 0:
        rle["counts"] = [0]
        return rle
    change = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [flat.size]])
    counts = (ends - starts).tolist()
    if flat[0]:  # mask starts with a foreground pixel: leading run of zeros is empty
        counts.insert(0, 0)
    rle["counts"] = counts
    return rle


def rle_to_mask(rle):
    """Compute a binary mask from an uncompressed RLE.

    Same semantics as `sam2.utils.amg.rle_to_mask`. Kept local so importing it does
    not pull in the SAM2 package (whose import registers its own Hydra config module).
    """
    h, w = rle["size"]
    mask = np.empty(h * w, dtype=bool)
    idx = 0
    parity = False
    for count in rle["counts"]:
        mask[idx : idx + count] = parity
        idx += count
        parity ^= True
    mask = mask.reshape(w, h)
    return mask.transpose()  # Put in C order


class BatchedData:
    """
    A structure for storing data in batched format.
    Implements basic filtering and concatenation.
    """

    def __init__(self, batch_size, data=None, **kwargs) -> None:
        self.batch_size = batch_size
        if data is not None:
            self.data = data
        else:
            self.data = []

    def __len__(self):
        assert self.batch_size is not None, "batch_size is not defined"
        return np.ceil(len(self.data) / self.batch_size).astype(int)

    def __getitem__(self, idx):
        assert self.batch_size is not None, "batch_size is not defined"
        return self.data[idx * self.batch_size : (idx + 1) * self.batch_size]

    def cat(self, data, dim=0):
        if len(self.data) == 0:
            self.data = data
        else:
            self.data = torch.cat([self.data, data], dim=dim)

    def append(self, data):
        self.data.append(data)

    def stack(self, dim=0):
        self.data = torch.stack(self.data, dim=dim)


class Detections:
    """
    A structure for storing detections.
    """

    def __init__(self, data, obj_ids=None) -> None:
        if isinstance(data, str):
            data = self.load_from_file(data, obj_ids=obj_ids)
        for key, value in data.items():
            setattr(self, key, value)
        self.keys = list(data.keys())
        if "boxes" in self.keys:
            if isinstance(self.boxes, np.ndarray):
                self.to_torch()
            self.boxes = self.boxes.long()

    def remove_very_small_detections(self, config):
        img_area = self.masks.shape[1] * self.masks.shape[2]
        box_areas = box_area(self.boxes) / img_area
        mask_areas = self.masks.sum(dim=(1, 2)) / img_area
        keep_idxs = torch.logical_and(
            box_areas > config.min_box_size**2, mask_areas > config.min_mask_size
        )
        for key in self.keys:
            setattr(self, key, getattr(self, key)[keep_idxs])

    def apply_nms_per_object_id(self, nms_thresh=0.5):
        if len(self.object_ids) == 0:
            keep_idxs = torch.empty((0,), dtype=torch.long, device=self.boxes.device)
        else:
            keep_idxs = BatchedData(None)
            all_indexes = torch.arange(len(self.object_ids), device=self.boxes.device)
            for object_id in torch.unique(self.object_ids):
                idx = self.object_ids == object_id
                idx_object_id = all_indexes[idx]
                keep_idx = torchvision.ops.nms(
                    self.boxes[idx].float(), self.scores[idx].float(), nms_thresh
                )
                keep_idxs.cat(idx_object_id[keep_idx])
            keep_idxs = keep_idxs.data
        for key in self.keys:
            setattr(self, key, getattr(self, key)[keep_idxs])
        return keep_idxs

    def apply_nms(self, nms_thresh=0.5):
        keep_idx = torchvision.ops.nms(
            self.boxes.float(), self.scores.float(), nms_thresh
        )
        for key in self.keys:
            setattr(self, key, getattr(self, key)[keep_idx])

    def add_attribute(self, key, value):
        setattr(self, key, value)
        if key not in self.keys:
            self.keys.append(key)

    def __len__(self):
        return len(self.boxes)

    def check_size(self):
        mask_size = len(self.masks)
        box_size = len(self.boxes)
        score_size = len(self.scores)
        object_id_size = len(self.object_ids)
        assert (
            mask_size == box_size == score_size == object_id_size
        ), f"Size mismatch {mask_size} {box_size} {score_size} {object_id_size}"

    def to_numpy(self):
        for key in self.keys:
            val = getattr(self, key)
            if isinstance(val, torch.Tensor):
                setattr(self, key, val.detach().cpu().numpy())

    def to_torch(self):
        for key in self.keys:
            val = getattr(self, key)
            if isinstance(val, np.ndarray):
                setattr(self, key, torch.from_numpy(val))

    def save_to_file(
        self,
        scene_id,
        frame_id,
        runtime,
        file_path,
        dataset_name,
        return_results=False,
        save_mask=True,
        save_score_distribution=False,
        obj_ids=None,
    ):
        """
        scene_id, image_id, category_id, bbox, time

        `obj_ids`: BOP object ids of the reference objects, indexed by `object_ids`
        (e.g. [1, 5, 6, 8, ...] for LM-O). Without it, falls back to `object_ids + 1`
        (or the hard-coded LM-O table).
        """
        boxes = xyxy_to_xywh(self.boxes)
        if obj_ids is not None:
            category_id = np.asarray(obj_ids)[
                np.asarray(self.object_ids, dtype=np.int64)
            ]
        elif dataset_name == "lmo":
            category_id = lmo_object_ids[self.object_ids]
        else:
            category_id = self.object_ids + 1
        results = {
            "scene_id": scene_id,
            "image_id": frame_id,
            "category_id": category_id,
            "score": self.scores,
            "bbox": boxes,
            "time": runtime,
        }
        if save_mask:
            results["segmentation"] = self.masks
        if save_score_distribution:
            assert hasattr(
                self, "score_distribution"
            ), "score_distribution is not defined"
            results["score_distribution"] = self.score_distribution
        save_npz(file_path, results)
        if return_results:
            return results

    def load_from_file(self, file_path, obj_ids=None):
        with np.load(file_path) as data:
            boxes = xywh_to_xyxy(np.array(data["bbox"]))
            category_id = np.array(data["category_id"])
            if obj_ids is not None:
                id_to_idx = {int(oid): idx for idx, oid in enumerate(obj_ids)}
                try:
                    object_ids = np.array(
                        [id_to_idx[int(cid)] for cid in category_id],
                        dtype=np.int64,
                    )
                except KeyError as exc:
                    raise ValueError(
                        f"category_id {exc.args[0]} not found in obj_ids={list(obj_ids)}"
                    ) from exc
            else:
                object_ids = category_id - 1
            output = {
                "object_ids": object_ids,
                # attribute name must be `boxes`: Detections.__init__/__len__/filter/
                # save_to_file all read self.boxes (the file on disk keeps BOP's "bbox")
                "boxes": boxes,
                "scores": np.array(data["score"]),
            }
            if "segmentation" in data.files:
                output["masks"] = np.array(data["segmentation"])
            if "score_distribution" in data.files:
                output["score_distribution"] = np.array(data["score_distribution"])
        logging.info(f"Loaded {file_path}")
        return output

    def filter(self, idxs):
        for key in self.keys:
            setattr(self, key, getattr(self, key)[idxs])

    def clone(self):
        """
        Deep-clone the detection fields listed in `self.keys`, preserving
        torch or numpy storage state.
        """
        cloned = type(self).__new__(type(self))
        cloned.keys = list(self.keys)
        for key in self.keys:
            val = getattr(self, key)
            if isinstance(val, torch.Tensor):
                setattr(cloned, key, val.clone())
            elif isinstance(val, np.ndarray):
                setattr(cloned, key, val.copy())
            else:
                setattr(cloned, key, copy.deepcopy(val))
        return cloned


def convert_npz_to_json(idx, list_npz_paths, save_segmentation_results=True):
    npz_path = list_npz_paths[idx]
    results = []
    results_with_score_distribution = []
    with np.load(npz_path) as detections:
        has_seg = save_segmentation_results and "segmentation" in detections.files
        has_dist = "score_distribution" in detections.files
        scene_id = int(detections["scene_id"])
        image_id = int(detections["image_id"])
        runtime = float(detections["time"])
        bboxes = detections["bbox"]
        category_ids = detections["category_id"]
        scores = detections["score"]
        segs = detections["segmentation"] if has_seg else None
        dists = detections["score_distribution"] if has_dist else None
        for idx_det in range(len(bboxes)):
            result = {
                "scene_id": scene_id,
                "image_id": image_id,
                "category_id": int(category_ids[idx_det]),
                "bbox": bboxes[idx_det].tolist(),
                "score": float(scores[idx_det]),
                "time": runtime,
            }
            if has_seg:
                result["segmentation"] = mask_to_rle(
                    force_binary_mask(segs[idx_det])
                )
            results.append(result)

            if has_dist:
                result_with_score_distribution = result.copy()
                result_with_score_distribution["score_distribution"] = dists[
                    idx_det
                ].tolist()
                results_with_score_distribution.append(
                    result_with_score_distribution
                )
    return results, results_with_score_distribution

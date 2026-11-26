import numpy as np
import torch
import torch.nn.functional as F


class CropResizePad:
    """Crop half-open `[x1, y1, x2, y2]` boxes, aspect-preserving resize, and center-pad."""

    def __init__(self, target_size, pad_value=0.0):
        if isinstance(target_size, int):
            target_size = (target_size, target_size)
        self.target_size = tuple(target_size)
        self.target_h, self.target_w = self.target_size
        self.target_ratio = self.target_w / self.target_h
        self.target_max = max(self.target_h, self.target_w)
        self.pad_value = pad_value

    def resize_pad(self, crop: torch.Tensor) -> torch.Tensor:
        """Resize a `(C, h, w)` crop in a single exact interpolation and pad to `target_size`."""
        crop_h, crop_w = crop.shape[-2], crop.shape[-1]
        if crop_h <= 0 or crop_w <= 0:
            raise ValueError(f"Degenerate crop shape: ({crop_h}, {crop_w})")

        if crop_h * self.target_w >= crop_w * self.target_h:
            new_h = self.target_h
            new_w = max(1, min(self.target_w, round(crop_w * self.target_h / crop_h)))
        else:
            new_w = self.target_w
            new_h = max(1, min(self.target_h, round(crop_h * self.target_w / crop_w)))

        if not crop.is_floating_point():
            crop = crop.float()

        if (crop_h, crop_w) != (new_h, new_w):
            crop = F.interpolate(
                crop.unsqueeze(0),
                size=(new_h, new_w),
                mode="bilinear",
                align_corners=False,
            )[0]

        pad_h = self.target_h - new_h
        pad_w = self.target_w - new_w
        if pad_h > 0 or pad_w > 0:
            pad_top = pad_h // 2
            pad_bottom = pad_h - pad_top
            pad_left = pad_w // 2
            pad_right = pad_w - pad_left
            crop = F.pad(
                crop,
                (pad_left, pad_right, pad_top, pad_bottom),
                value=self.pad_value,
            )
        return crop

    def _crop_one(self, image: torch.Tensor, box) -> torch.Tensor:
        img_h, img_w = image.shape[-2], image.shape[-1]
        x1 = max(0, min(int(box[0]), img_w))
        y1 = max(0, min(int(box[1]), img_h))
        x2 = max(0, min(int(box[2]), img_w))
        y2 = max(0, min(int(box[3]), img_h))
        if x2 <= x1 or y2 <= y1:
            raise ValueError(
                f"Degenerate bounding box ({box[0]}, {box[1]}, {box[2]}, {box[3]}) "
                f"for image of shape ({img_h}, {img_w})"
            )
        return self.resize_pad(image[:, y1:y2, x1:x2])

    def __call__(self, images: torch.Tensor, boxes) -> torch.Tensor:
        if images.ndim == 3:
            if len(boxes) == 0:
                return images.new_zeros((0, images.shape[0], self.target_h, self.target_w))
            return torch.stack([self._crop_one(images, box) for box in boxes], dim=0)
        if images.ndim == 4:
            if len(boxes) == 0:
                return images.new_zeros((0, images.shape[1], self.target_h, self.target_w))
            if len(images) != len(boxes):
                raise ValueError(
                    f"Mismatched batch sizes: {len(images)} images vs {len(boxes)} boxes"
                )
            return torch.stack(
                [self._crop_one(image, box) for image, box in zip(images, boxes)],
                dim=0,
            )
        raise ValueError(
            f"Expected images with shape (C, H, W) or (N, C, H, W), got {tuple(images.shape)}"
        )


def xyxy_to_xywh(bbox):
    """Convert half-open `[x1, y1, x2, y2]` box(es) to `[x, y, w, h]` (`w = x2 - x1`)."""
    arr = np.asarray(bbox)
    if arr.ndim == 1 and arr.shape[0] == 4:
        x1, y1, x2, y2 = arr
        return np.array([x1, y1, x2 - x1, y2 - y1], dtype=arr.dtype)
    elif arr.ndim == 2 and arr.shape[1] == 4:
        x1, y1, x2, y2 = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
        return np.stack([x1, y1, x2 - x1, y2 - y1], axis=1)
    else:
        raise ValueError("bbox must be an array of shape (4,) or (N, 4)")


def xywh_to_xyxy(bbox):
    """Convert `[x, y, w, h]` box(es) to half-open `[x1, y1, x2, y2]` (`x2 = x + w`)."""
    arr = np.asarray(bbox)
    if arr.ndim == 1 and arr.shape[0] == 4:
        x, y, w, h = arr
        return np.array([x, y, x + w, y + h], dtype=arr.dtype)
    elif arr.ndim == 2 and arr.shape[1] == 4:
        x, y, w, h = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
        return np.stack([x, y, x + w, y + h], axis=1)
    else:
        raise ValueError("bbox must be an array of shape (4,) or (N, 4)")


def get_bbox_size(bbox):
    return [bbox[2] - bbox[0], bbox[3] - bbox[1]]


def make_bbox_dividable(bbox_size, dividable_size, ceil=True):
    if ceil:
        new_size = np.ceil(np.array(bbox_size) / dividable_size) * dividable_size
    else:
        new_size = np.floor(np.array(bbox_size) / dividable_size) * dividable_size
    return new_size


def make_bbox_square(old_bbox):
    new_bbox = np.array(old_bbox, copy=True)
    w = new_bbox[2] - new_bbox[0]
    h = new_bbox[3] - new_bbox[1]
    size_to_fit = max(w, h)
    is_float = np.issubdtype(new_bbox.dtype, np.floating)

    diff_y = size_to_fit - h
    pad_top = diff_y / 2 if is_float else diff_y // 2
    pad_bottom = diff_y - pad_top
    new_bbox[1] = new_bbox[1] - pad_top
    new_bbox[3] = new_bbox[3] + pad_bottom

    diff_x = size_to_fit - w
    pad_left = diff_x / 2 if is_float else diff_x // 2
    pad_right = diff_x - pad_left
    new_bbox[0] = new_bbox[0] - pad_left
    new_bbox[2] = new_bbox[2] + pad_right
    return new_bbox


def crop_image(image, bbox, format="xyxy"):
    if format == "xyxy":
        return image[bbox[1] : bbox[3], bbox[0] : bbox[2], :]
    elif format == "xywh":
        return image[
            bbox[1] : bbox[1] + bbox[3], bbox[0] : bbox[0] + bbox[2], :
        ]
    else:
        raise ValueError(
            f"Unsupported bbox format: {format!r} (expected 'xyxy' or 'xywh')"
        )


def force_binary_mask(mask, threshold=0.0):
    return np.where(mask > threshold, 1, 0)

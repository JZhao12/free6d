import argparse
import glob
import logging
import os

import cv2
import distinctipy
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from hydra import compose, initialize
from hydra.utils import instantiate
from skimage.feature import canny
from skimage.morphology import binary_dilation
from torchvision.utils import save_image

from src.model.loss import Similarity
from src.model.utils import Detections, convert_npz_to_json, rle_to_mask
from src.utils.bbox_utils import CropResizePad
from src.utils.inout import save_json_bop23

# set level logging
logging.basicConfig(level=logging.INFO)


def visualize(rgb, detections):
    """
    Draw the selected detections on top of the query image.

    `detections` is the flat list of BOP-style dicts produced by
    `convert_npz_to_json` (one entry per detection).
    """
    rgb_pil = rgb if isinstance(rgb, Image.Image) else Image.fromarray(np.asarray(rgb, dtype=np.uint8))
    img = np.array(rgb_pil).copy()
    height, width = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

    num_colors = max(len(detections), 1)
    colors = distinctipy.get_colors(num_colors)
    alpha = 0.33

    mask = np.zeros((height, width), dtype=bool)
    for idx, det in enumerate(detections):
        det_mask = rle_to_mask(det["segmentation"])
        mask |= det_mask
        edge = canny(det_mask)
        edge = binary_dilation(edge, np.ones((2, 2)))
        color_idx = idx % len(colors)

        r = int(255 * colors[color_idx][0])
        g = int(255 * colors[color_idx][1])
        b = int(255 * colors[color_idx][2])
        img[det_mask, 0] = alpha * r + (1 - alpha) * img[det_mask, 0]
        img[det_mask, 1] = alpha * g + (1 - alpha) * img[det_mask, 1]
        img[det_mask, 2] = alpha * b + (1 - alpha) * img[det_mask, 2]
        img[edge, :] = 255

    prediction = Image.fromarray(np.uint8(img))
    mask_pil = Image.fromarray(mask)

    # concat side by side in PIL (in memory, no temporary file on disk)
    concat = Image.new("RGB", (rgb_pil.width + prediction.width, rgb_pil.height))
    concat.paste(rgb_pil, (0, 0))
    concat.paste(prediction, (rgb_pil.width, 0))
    return concat, mask_pil


def load_and_preprocess_templates(template_paths, image_size, save_grid_path=None):
    """
    Load RGBA (or RGB) templates, skip empty views, crop/resize/pad to `image_size`,
    optionally save the unnormalized template grid, and apply ImageNet normalization
    with zeroed background (matching `BOPTemplate` and `CustomDINOv3`).
    """
    boxes, templates, masks = [], [], []
    for path in template_paths:
        with Image.open(path) as image:
            bbox = image.getbbox()
            if bbox is None:
                logging.warning(f"Skipping empty template: {path}")
                continue
            if "A" in image.getbands():
                alpha = image.getchannel("A")
                alpha_bbox = alpha.getbbox()
                if alpha_bbox is None:
                    logging.warning(f"Skipping fully transparent template: {path}")
                    continue
                bbox = alpha_bbox
                mask = torch.from_numpy(np.array(alpha, dtype=np.float32) / 255.0).unsqueeze(-1)
            else:
                rgb_np = np.array(image.convert("RGB"))
                mask = torch.from_numpy((rgb_np.max(axis=-1) > 0).astype(np.float32)).unsqueeze(-1)
            rgb_tensor = torch.from_numpy(np.array(image.convert("RGB"), dtype=np.float32) / 255.0)
            boxes.append(bbox)
            masks.append(mask)
            templates.append(rgb_tensor)

    if len(templates) == 0:
        raise ValueError("All template images are empty")

    templates = torch.stack(templates).permute(0, 3, 1, 2)
    masks = torch.stack(masks).permute(0, 3, 1, 2)
    boxes = torch.tensor(np.array(boxes), dtype=torch.long)

    proposal_processor = CropResizePad(image_size)
    templates_cropped = proposal_processor(images=templates, boxes=boxes)
    masks_cropped = proposal_processor(images=masks, boxes=boxes)

    if save_grid_path is not None:
        save_image(templates_cropped, save_grid_path, nrow=7)

    rgb_normalize = T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    return rgb_normalize(templates_cropped) * (masks_cropped > 0.5).float()


def run_inference(template_dir, rgb_path, mask_path, num_max_dets, conf_threshold, stability_score_thresh):
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required to run Free6D custom inference, but no CUDA device is available."
        )
    device = torch.device("cuda")

    results_dir = os.path.join(template_dir, "free6d_results")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(mask_path)), exist_ok=True)

    with initialize(version_base=None, config_path="../../configs"):
        cfg = compose(config_name="inference_custom.yaml")
    # only the SAM2 segmentor is supported
    cfg.model.segmentor_model.stability_score_thresh = stability_score_thresh
    metric = Similarity()
    logging.info("Initializing model")
    model = instantiate(cfg.model)
    # DINOv3 randomly rescales its RoPE coordinates in train mode, which makes the
    # descriptors non-deterministic; switch every submodule to inference behaviour
    model.eval()
    model.move_to_device(device)

    logging.info("Initializing template")
    # render_custom.sh writes the templates as "%06d.png"; restrict the
    # glob to digit-prefixed names so masks or visualisations written into
    # template_dir by earlier runs can never be picked up as templates
    mask_abs = os.path.abspath(mask_path)
    template_paths = sorted(
        path
        for path in glob.glob(f"{template_dir}/[0-9]*.png")
        if os.path.abspath(path) != mask_abs
    )
    if len(template_paths) == 0:
        raise FileNotFoundError(f"No template (*.png) found in {template_dir}")

    templates = load_and_preprocess_templates(
        template_paths,
        image_size=cfg.model.descriptor_model.image_size,
        save_grid_path=os.path.join(results_dir, "templates.png"),
    ).to(device)
    ref_feats = model.descriptor_model.compute_features(
        templates, token_name=cfg.model.descriptor_model.token_name
    )
    logging.info(f"Ref feats: {ref_feats.shape}")

    # run inference
    rgb = Image.open(rgb_path).convert("RGB")
    rgb_np = np.array(rgb)
    detections = model.segmentor_model.generate_masks(rgb_np)
    detections = Detections(detections)
    if len(detections) > 0:
        detections.remove_very_small_detections(
            cfg.model.post_processing_config.mask_post_processing
        )

    save_path = os.path.join(results_dir, "detection")

    # get scores per proposal
    if len(detections) > 0:
        descriptors = model.descriptor_model.forward(rgb_np, detections)
        scores = metric(descriptors[:, None, :], ref_feats[None, :, :])
        k_templates = min(5, ref_feats.shape[0])
        score_per_detection = torch.topk(scores, k=k_templates, dim=-1)[0]
        score_per_detection = torch.mean(score_per_detection, dim=-1)

        keep = score_per_detection > conf_threshold
        detections.filter(keep)
        scores = score_per_detection[keep]
        detections.add_attribute("scores", scores)
        detections.add_attribute("object_ids", torch.zeros_like(scores, dtype=torch.long))
        if len(detections) > 0:
            detections.apply_nms(cfg.model.post_processing_config.nms_thresh)
        if len(detections) > num_max_dets:
            k_dets = max(0, num_max_dets)
            _, top_idx = torch.topk(detections.scores, k=k_dets, dim=-1)
            detections.filter(top_idx)
        detections.to_numpy()
    else:
        logging.info("No proposal was generated, writing empty predictions")
        detections = Detections(
            {
                "masks": torch.zeros((0, rgb_np.shape[0], rgb_np.shape[1]), dtype=torch.bool),
                "boxes": torch.zeros((0, 4), dtype=torch.long),
            }
        )
        detections.add_attribute("scores", torch.zeros((0,), dtype=torch.float32))
        detections.add_attribute("object_ids", torch.zeros((0,), dtype=torch.long))
        detections.to_numpy()

    detections.save_to_file(0, 0, 0, save_path, "custom", return_results=False)
    detections = convert_npz_to_json(idx=0, list_npz_paths=[save_path + ".npz"])
    # convert_npz_to_json returns (detections, detections_with_score_distribution)
    detections, _ = detections
    save_json_bop23(save_path + ".json", detections)
    vis_img, mask_img = visualize(rgb, detections)
    vis_img.save(os.path.join(results_dir, "vis.png"))

    mask_img.save(mask_path)
    logging.info(f"Saved results to {results_dir}")


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--template_dir", nargs="?", help="Path to root directory of the template")
    parser.add_argument("--rgb_path", nargs="?", help="Path to RGB image")
    parser.add_argument(
        "--mask_path",
        nargs="?",
        default=None,
        help="Path where the predicted mask is written (default: <template_dir>/free6d_results/mask.png)",
    )
    parser.add_argument("--num_max_dets", nargs="?", default=1, type=int, help="Number of max detections")
    parser.add_argument(
        "--conf_threshold",
        "--confg_threshold",
        dest="conf_threshold",
        default=0.5,
        type=float,
        help="Confidence threshold (--confg_threshold kept as backwards-compatible alias)",
    )
    parser.add_argument(
        "--stability_score_thresh",
        nargs="?",
        default=0.85,
        type=float,
        help="stability_score_thresh of SAM2 (0.97 of SAM v1 is too strict for SAM2)",
    )
    return parser


def parse_args(argv=None):
    return build_parser().parse_args(argv)


if __name__ == "__main__":
    args = parse_args()

    os.makedirs(f"{args.template_dir}/free6d_results", exist_ok=True)
    mask_path = args.mask_path or f"{args.template_dir}/free6d_results/mask.png"
    mask_dir = os.path.dirname(os.path.abspath(mask_path))
    os.makedirs(mask_dir, exist_ok=True)
    run_inference(
        args.template_dir,
        args.rgb_path,
        mask_path,
        num_max_dets=args.num_max_dets,
        conf_threshold=args.conf_threshold,
        stability_score_thresh=args.stability_score_thresh,
    )

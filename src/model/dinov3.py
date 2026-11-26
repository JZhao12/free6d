import logging

import pytorch_lightning as pl
import torch
import torchvision.transforms as T

from src.model.utils import BatchedData
from src.utils.bbox_utils import CropResizePad


class CustomDINOv3(pl.LightningModule):
    def __init__(
        self,
        model_name,
        model,
        token_name,
        image_size,
        chunk_size,
        descriptor_width_size=None,
        patch_size=16,
    ):
        super().__init__()
        self.model_name = model_name
        self.model = model
        # DINOv3 jitters RoPE coordinates in train mode; force deterministic eval mode
        self.model.eval()
        self.token_name = token_name
        self.chunk_size = chunk_size
        self.patch_size = patch_size
        self.proposal_size = image_size
        self.descriptor_width_size = descriptor_width_size
        self.rgb_normalize = T.Compose(
            [
                T.ToTensor(),
                T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )
        self.rgb_proposal_processor = CropResizePad(self.proposal_size)
        logging.info(
            f"Init CustomDINOv3 with proposal size={self.proposal_size} done!"
        )

    def process_rgb_proposals(self, image_np, masks, boxes):
        """
        1. Normalize image with DINOv3 transform
        2. Locally crop each proposal from `rgb` and `masks`, setting background to 0.0
           in normalized space without repeating the full image across proposals
        3. Resize and zero-pad each proposal to `self.proposal_size`
        """
        num_proposals = len(masks)
        target_h, target_w = self.rgb_proposal_processor.target_size
        if num_proposals == 0:
            return torch.zeros(
                (0, 3, target_h, target_w),
                dtype=torch.float32,
                device=masks.device,
            )
        rgb = self.rgb_normalize(image_np).to(masks.device).float()
        img_h, img_w = rgb.shape[1], rgb.shape[2]
        processed = []
        for mask, box in zip(masks, boxes):
            x1 = max(0, min(int(box[0]), img_w))
            y1 = max(0, min(int(box[1]), img_h))
            x2 = max(0, min(int(box[2]), img_w))
            y2 = max(0, min(int(box[3]), img_h))
            if x2 <= x1 or y2 <= y1:
                raise ValueError(
                    f"Degenerate proposal box ({box[0]}, {box[1]}, {box[2]}, {box[3]}) "
                    f"for image of shape ({img_h}, {img_w})"
                )
            rgb_crop = rgb[:, y1:y2, x1:x2]
            mask_crop = (mask[y1:y2, x1:x2].float() > 0.5).to(dtype=rgb.dtype)
            masked_crop = rgb_crop * mask_crop.unsqueeze(0)
            processed.append(self.rgb_proposal_processor.resize_pad(masked_crop))
        return torch.stack(processed, dim=0)

    @torch.no_grad()
    def compute_features(self, images, token_name):
        """
        DINOv3's backbone returns a dict when `is_training=True` and the class token
        tensor by default; both are handled here.
        """
        if token_name != "x_norm_clstoken":
            raise NotImplementedError("Only x_norm_clstoken is supported currently.")

        if images.shape[0] > self.chunk_size:
            return self.forward_by_chunk(images)

        out = self.model(images)

        # DINOv3 returns a dict when called with is_training=True.
        if isinstance(out, dict):
            if token_name not in out:
                raise KeyError(
                    f"Token '{token_name}' not found in model output keys: {list(out.keys())}"
                )
            out = out[token_name]

        return out

    @torch.no_grad()
    def forward_by_chunk(self, processed_rgbs):
        if len(processed_rgbs) == 0:
            return torch.zeros(
                (0, self.model.embed_dim),
                dtype=torch.float32,
                device=processed_rgbs.device,
            )
        batch_rgbs = BatchedData(batch_size=self.chunk_size, data=processed_rgbs)
        del processed_rgbs  # free memory
        features = BatchedData(batch_size=self.chunk_size)
        for idx_batch in range(len(batch_rgbs)):
            feats = self.compute_features(
                batch_rgbs[idx_batch], token_name=self.token_name
            )
            features.cat(feats)
        return features.data

    @torch.no_grad()
    def forward_cls_token(self, image_np, proposals):
        if len(proposals.masks) == 0:
            # no proposal: return a well-formed empty descriptor batch
            return torch.zeros(
                (0, self.model.embed_dim),
                dtype=torch.float32,
                device=proposals.masks.device,
            )
        processed_rgbs = self.process_rgb_proposals(
            image_np, proposals.masks, proposals.boxes
        )
        return self.forward_by_chunk(processed_rgbs)

    @torch.no_grad()
    def forward(self, image_np, proposals):
        return self.forward_cls_token(image_np, proposals)

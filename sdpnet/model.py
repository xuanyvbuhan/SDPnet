"""Five-channel, four-class SDPnet predictor for MSLCC."""

from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from transformers import SegformerConfig, SegformerForSemanticSegmentation


class SDPnet(nn.Module):
    """Early fusion with a MiT-B2 encoder and a multiscale SegFormer head.

    Construction is offline. For training, call initialize_encoder with the
    ImageNet checkpoint. For inference, load the trained SDPnet state dict.
    """

    def __init__(self) -> None:
        super().__init__()
        config = SegformerConfig(
            num_channels=5,
            num_labels=4,
            depths=[3, 4, 6, 3],
            hidden_sizes=[64, 128, 320, 512],
            decoder_hidden_size=768,
            num_attention_heads=[1, 2, 5, 8],
            patch_sizes=[7, 3, 3, 3],
            strides=[4, 2, 2, 2],
            sr_ratios=[8, 4, 2, 1],
            mlp_ratios=[4, 4, 4, 4],
            layer_norm_eps=1e-6,
            drop_path_rate=0.1,
            classifier_dropout_prob=0.1,
        )
        self.model = SegformerForSemanticSegmentation(config)

    def initialize_encoder(self, path: Path) -> None:
        """Load the MiT-B2 encoder from the nvidia/mit-b2 pytorch_model.bin file."""
        weights = torch.load(path, map_location="cpu", weights_only=True)
        encoder = {
            key.removeprefix("segformer."): value
            for key, value in weights.items()
            if key.startswith("segformer.")
        }
        stem = "encoder.patch_embeddings.0.proj.weight"
        if stem not in encoder or encoder[stem].shape != (64, 3, 7, 7):
            raise ValueError("Expected an RGB MiT-B2 checkpoint from nvidia/mit-b2.")
        rgb = encoder[stem]
        # Preserve the RGB filters in MSLCC band order. NIR and SAR start at zero.
        projection = rgb.new_zeros((rgb.shape[0], 5, *rgb.shape[2:]))
        projection[:, :3] = rgb[:, (2, 1, 0)]
        encoder[stem] = projection
        self.model.segformer.load_state_dict(encoder, strict=True)

    def forward(self, optical: Tensor, sar: Tensor) -> Tensor:
        """Return full-resolution class logits for aligned BGR/NIR and SAR tiles."""
        if optical.ndim != 4 or sar.ndim != 4 or optical.shape[1] != 4 or sar.shape[1] != 1:
            raise ValueError("Expected optical [B, 4, H, W] and SAR [B, 1, H, W].")
        if optical.shape[0] != sar.shape[0] or optical.shape[-2:] != sar.shape[-2:]:
            raise ValueError("The optical and SAR batches must have matching tile grids.")
        pixels = torch.cat((optical, sar), dim=1)
        logits = self.model(pixel_values=pixels).logits
        return F.interpolate(logits, size=pixels.shape[-2:], mode="bilinear", align_corners=False)

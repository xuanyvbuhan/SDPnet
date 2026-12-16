"""Two-expert local-risk model for optical/SAR land-cover mapping."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass
class ModelOutput:
    reference_logits: Tensor
    robust_logits: Tensor
    fused_log_probs: Tensor
    expert_weights: Tensor
    expert_risks: Tensor
    degradation_strengths: Dict[str, Tensor]


def _group_count(channels: int, maximum: int = 8) -> int:
    return math.gcd(channels, maximum)


class ConvNormAct(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3,
                 stride: int = 1) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride,
                      padding=padding, bias=False),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.GELU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.layers(x)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = ConvNormAct(in_channels, out_channels, stride=stride)
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_group_count(out_channels), out_channels),
        )
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(_group_count(out_channels), out_channels),
            )
        else:
            self.shortcut = nn.Identity()
        self.activation = nn.GELU()

    def forward(self, x: Tensor) -> Tensor:
        return self.activation(self.conv2(self.conv1(x)) + self.shortcut(x))


class TwoStreamExpert(nn.Module):
    """Independent full-capacity optical/SAR encoder-decoder expert."""

    def __init__(self, optical_channels: int, sar_channels: int, num_classes: int,
                 width: int = 32) -> None:
        super().__init__()
        self.optical_stem = ConvNormAct(optical_channels, width)
        self.sar_stem = ConvNormAct(sar_channels, width)
        self.cross_modal_fusion = ConvNormAct(width * 4, width, kernel_size=1)
        self.encoder1 = ResidualBlock(width, width * 2, stride=2)
        self.encoder2 = ResidualBlock(width * 2, width * 4, stride=2)
        self.decoder1 = ResidualBlock(width * 6, width * 2)
        self.decoder0 = ResidualBlock(width * 3, width)
        self.classifier = nn.Conv2d(width, num_classes, kernel_size=1)

    def forward(self, optical: Tensor, sar: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        optical_features = self.optical_stem(optical)
        sar_features = self.sar_stem(sar)
        interaction = torch.cat((
            optical_features,
            sar_features,
            torch.abs(optical_features - sar_features),
            optical_features * sar_features,
        ), dim=1)
        fused0 = self.cross_modal_fusion(interaction)

        encoded1 = self.encoder1(fused0)
        encoded2 = self.encoder2(encoded1)
        up1 = F.interpolate(encoded2, size=encoded1.shape[-2:], mode="bilinear",
                             align_corners=False)
        decoded1 = self.decoder1(torch.cat((up1, encoded1), dim=1))
        up0 = F.interpolate(decoded1, size=fused0.shape[-2:], mode="bilinear",
                             align_corners=False)
        decoded0 = self.decoder0(torch.cat((up0, fused0), dim=1))
        logits = self.classifier(decoded0)
        return logits, optical_features, sar_features


class BoundedViewDegradation(nn.Module):
    """Differentiable, bounded feature-view corruption for the robust expert."""

    def __init__(self, sigma_min: float = 0.05, sigma_max: float = 0.50,
                 initial_sigma: float = 0.25, clean_probability: float = 0.25) -> None:
        super().__init__()
        if not sigma_min < initial_sigma < sigma_max:
            raise ValueError("initial_sigma must lie strictly inside its bounds")
        if not 0.0 <= clean_probability <= 1.0:
            raise ValueError("clean_probability must be in [0, 1]")
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)
        self.clean_probability = float(clean_probability)
        fraction = (initial_sigma - sigma_min) / (sigma_max - sigma_min)
        initial_logit = math.log(fraction / (1.0 - fraction))
        self.raw_optical_strength = nn.Parameter(torch.tensor(initial_logit))
        self.raw_sar_strength = nn.Parameter(torch.tensor(initial_logit))

    def strengths(self) -> Dict[str, Tensor]:
        span = self.sigma_max - self.sigma_min
        return {
            "optical": self.sigma_min + span * torch.sigmoid(self.raw_optical_strength),
            "sar": self.sigma_min + span * torch.sigmoid(self.raw_sar_strength),
        }

    @staticmethod
    def _spatial_mask(batch: int, height: int, width: int, device: torch.device,
                      probability: float = 0.20) -> Tensor:
        grid_height = max(1, math.ceil(height / 16))
        grid_width = max(1, math.ceil(width / 16))
        coarse = (torch.rand(batch, 1, grid_height, grid_width, device=device) < probability)
        return F.interpolate(coarse.float(), size=(height, width), mode="nearest")

    def forward(self, optical: Tensor, sar: Tensor, apply: bool) -> tuple[Tensor, Tensor, Dict[str, Tensor]]:
        strengths = self.strengths()
        if not apply:
            return optical, sar, strengths

        batch, optical_channels, height, width = optical.shape
        optical_spatial = self._spatial_mask(batch, height, width, optical.device)
        optical_bands = (torch.rand(batch, optical_channels, 1, 1,
                                    device=optical.device) < 0.10).float()
        optical_mask = 0.5 * optical_spatial + 0.5 * optical_bands
        optical_noise = torch.randn_like(optical) * 0.10
        optical_view = optical * (1.0 - strengths["optical"] * optical_mask)
        optical_view = optical_view + strengths["optical"] * optical_noise

        sar_spatial = self._spatial_mask(batch, height, width, sar.device)
        sar_mask = 0.75 * sar_spatial
        sar_noise = torch.randn_like(sar) * (0.10 + 0.10 * sar.abs())
        sar_view = sar * (1.0 - strengths["sar"] * sar_mask)
        sar_view = sar_view + strengths["sar"] * sar_noise

        if self.clean_probability > 0.0:
            use_degraded = (torch.rand(batch, 1, 1, 1, device=optical.device)
                            >= self.clean_probability)
            optical_view = torch.where(use_degraded, optical_view, optical)
            sar_view = torch.where(use_degraded, sar_view, sar)
        return optical_view, sar_view, strengths


class LocalRiskRouter(nn.Module):
    def __init__(self, num_classes: int, hidden_channels: int = 32,
                 local_window: int = 5, temperature: float = 1.0) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError("risk routing requires at least two classes")
        if local_window < 1 or local_window % 2 == 0:
            raise ValueError("local_window must be a positive odd number")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.local_window = int(local_window)
        self.temperature = float(temperature)
        self.risk_head = nn.Sequential(
            nn.Conv2d(9, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_group_count(hidden_channels), hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, 2, kernel_size=1),
        )

    @staticmethod
    def _entropy_and_margin(probabilities: Tensor) -> tuple[Tensor, Tensor]:
        entropy = -(probabilities * probabilities.clamp_min(1e-8).log()).sum(dim=1, keepdim=True)
        entropy = entropy / math.log(probabilities.shape[1])
        top_two = probabilities.topk(k=2, dim=1).values
        margin = top_two[:, :1] - top_two[:, 1:2]
        return entropy, margin

    @staticmethod
    def _feature_gap(optical_features: Tensor, sar_features: Tensor) -> Tensor:
        optical_unit = F.normalize(optical_features, p=2, dim=1, eps=1e-6)
        sar_unit = F.normalize(sar_features, p=2, dim=1, eps=1e-6)
        return torch.abs(optical_unit - sar_unit).mean(dim=1, keepdim=True)

    def _local_variance(self, x: Tensor) -> Tensor:
        padding = self.local_window // 2
        mean = F.avg_pool2d(x, kernel_size=self.local_window, stride=1, padding=padding)
        second_moment = F.avg_pool2d(x.square(), kernel_size=self.local_window,
                                     stride=1, padding=padding)
        variance = (second_moment - mean.square()).clamp_min(0.0)
        return torch.log1p(variance.mean(dim=1, keepdim=True))

    def forward(self, reference_logits: Tensor, robust_logits: Tensor,
                reference_optical: Tensor, reference_sar: Tensor,
                robust_optical: Tensor, robust_sar: Tensor,
                optical_input: Tensor, sar_input: Tensor) -> tuple[Tensor, Tensor]:
        reference_probs = reference_logits.softmax(dim=1)
        robust_probs = robust_logits.softmax(dim=1)
        entropy_ref, margin_ref = self._entropy_and_margin(reference_probs)
        entropy_rob, margin_rob = self._entropy_and_margin(robust_probs)

        mean_probs = 0.5 * (reference_probs + robust_probs)
        js = 0.5 * (
            (reference_probs * (reference_probs.clamp_min(1e-8).log()
                                - mean_probs.clamp_min(1e-8).log())).sum(dim=1, keepdim=True)
            + (robust_probs * (robust_probs.clamp_min(1e-8).log()
                               - mean_probs.clamp_min(1e-8).log())).sum(dim=1, keepdim=True)
        )
        js = js / math.log(2.0)
        gaps = (
            self._feature_gap(reference_optical, reference_sar),
            self._feature_gap(robust_optical, robust_sar),
        )
        quality = (self._local_variance(optical_input), self._local_variance(sar_input))
        features = torch.cat((entropy_ref, margin_ref, entropy_rob, margin_rob, js,
                              gaps[0], gaps[1], quality[0], quality[1]), dim=1)
        risks = self.risk_head(features)
        weights = torch.softmax(-risks / self.temperature, dim=1)
        return risks, weights


class TwoExpertRiskRoutingModel(nn.Module):
    """Reference/robust experts with local, fixed, or global fusion."""

    def __init__(self, optical_channels: int, sar_channels: int, num_classes: int,
                 width: int = 32, sigma_min: float = 0.05, sigma_max: float = 0.50,
                 initial_sigma: float = 0.25, clean_probability: float = 0.25,
                 route_temperature: float = 1.0) -> None:
        super().__init__()
        if optical_channels < 1 or sar_channels < 1:
            raise ValueError("both modalities must have at least one channel")
        self.reference_expert = TwoStreamExpert(optical_channels, sar_channels,
                                                num_classes, width)
        self.robust_expert = TwoStreamExpert(optical_channels, sar_channels,
                                             num_classes, width)
        self.degradation = BoundedViewDegradation(
            sigma_min=sigma_min,
            sigma_max=sigma_max,
            initial_sigma=initial_sigma,
            clean_probability=clean_probability,
        )
        self.router = LocalRiskRouter(num_classes, temperature=route_temperature)

    def forward(self, optical: Tensor, sar: Tensor, routing: str = "local",
                apply_degradation: Optional[bool] = None) -> ModelOutput:
        if optical.ndim != 4 or sar.ndim != 4:
            raise ValueError("optical and SAR inputs must have NCHW shape")
        if optical.shape[0] != sar.shape[0] or optical.shape[-2:] != sar.shape[-2:]:
            raise ValueError("optical and SAR batches must share batch and spatial dimensions")
        if apply_degradation is None:
            apply_degradation = self.training

        robust_optical, robust_sar, strengths = self.degradation(
            optical, sar, apply=bool(apply_degradation))
        reference_logits, ref_optical_features, ref_sar_features = self.reference_expert(
            optical, sar)
        robust_logits, rob_optical_features, rob_sar_features = self.robust_expert(
            robust_optical, robust_sar)
        risks, local_weights = self.router(
            reference_logits,
            robust_logits,
            ref_optical_features,
            ref_sar_features,
            rob_optical_features,
            rob_sar_features,
            optical,
            sar,
        )

        if routing == "local":
            weights = local_weights
        elif routing == "fixed_average":
            weights = torch.full_like(local_weights, 0.5)
        elif routing == "global_gate":
            global_risks = risks.mean(dim=(-2, -1), keepdim=True)
            weights = torch.softmax(-global_risks / self.router.temperature, dim=1)
            weights = weights.expand_as(local_weights)
        elif routing == "reference_only":
            weights = torch.zeros_like(local_weights)
            weights[:, 0] = 1.0
        elif routing == "robust_only":
            weights = torch.zeros_like(local_weights)
            weights[:, 1] = 1.0
        else:
            raise ValueError(f"unknown routing mode: {routing}")

        reference_probs = reference_logits.softmax(dim=1)
        robust_probs = robust_logits.softmax(dim=1)
        fused_probs = (weights[:, 0:1] * reference_probs
                       + weights[:, 1:2] * robust_probs)
        fused_log_probs = fused_probs.clamp_min(1e-8).log()
        return ModelOutput(
            reference_logits=reference_logits,
            robust_logits=robust_logits,
            fused_log_probs=fused_log_probs,
            expert_weights=weights,
            expert_risks=risks,
            degradation_strengths=strengths,
        )


def compute_training_loss(output: ModelOutput, target: Tensor, ignore_index: int = 255,
                          expert_weight: float = 0.25, risk_weight: float = 0.10,
                          risk_target_temperature: float = 0.20) -> Dict[str, Tensor]:
    """Compute segmentation and detached pixel-wise expert-risk supervision."""
    if target.ndim != 3:
        raise ValueError("target must have NHW shape")
    if risk_target_temperature <= 0:
        raise ValueError("risk_target_temperature must be positive")

    fused_loss = F.nll_loss(output.fused_log_probs, target.long(),
                            ignore_index=ignore_index)
    reference_loss = F.cross_entropy(output.reference_logits, target.long(),
                                     ignore_index=ignore_index)
    robust_loss = F.cross_entropy(output.robust_logits, target.long(),
                                  ignore_index=ignore_index)
    pixel_ref = F.cross_entropy(output.reference_logits, target.long(),
                                ignore_index=ignore_index, reduction="none")
    pixel_rob = F.cross_entropy(output.robust_logits, target.long(),
                                ignore_index=ignore_index, reduction="none")
    valid = target != ignore_index
    if not torch.any(valid):
        raise ValueError("training target contains no labeled pixels")
    risk_target = torch.sigmoid((pixel_ref - pixel_rob) / risk_target_temperature).detach()
    robust_weight = output.expert_weights[:, 1].clamp(1e-6, 1.0 - 1e-6)
    risk_loss = F.binary_cross_entropy(robust_weight[valid], risk_target[valid])
    total = fused_loss + expert_weight * (reference_loss + robust_loss) + risk_weight * risk_loss
    return {
        "total": total,
        "fused_segmentation": fused_loss,
        "reference_segmentation": reference_loss,
        "robust_segmentation": robust_loss,
        "risk_supervision": risk_loss,
    }

"""Training-only sensor perturbations for paired optical and SAR tiles."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class WarmupMask(nn.Module):
    """Sample fixed-distribution rectangular gaps during source initialization."""

    @staticmethod
    def _rectangle(image: Tensor) -> Tensor:
        batch, _, height, width = image.shape

        def axis(length: int) -> tuple[Tensor, Tensor]:
            draw = torch.rand(batch, 1, 1, device=image.device)
            span = (length * (0.18 + 0.37 * draw)).round().clamp(1, length)
            start = (torch.rand_like(span) * (length - span + 1)).floor()
            return start, start + span

        y0, y1 = axis(height)
        x0, x1 = axis(width)
        y = torch.arange(height, device=image.device).view(1, height, 1)
        x = torch.arange(width, device=image.device).view(1, 1, width)
        return ((y >= y0) & (y < y1) & (x >= x0) & (x < x1)).unsqueeze(1)

    def forward(self, optical: Tensor, sar: Tensor) -> tuple[Tensor, Tensor]:
        # Isolate mask sampling from the network's stochastic layers.
        devices = [optical.device] if optical.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            shape = (len(optical), 1, 1, 1)
            active = torch.rand(shape, device=optical.device) >= 0.25
            sensor = torch.randint(3, shape, device=optical.device)
            optical_mask = self._rectangle(optical) & active & (sensor != 1)
            sar_mask = self._rectangle(sar) & active & (sensor != 0)
            return optical.masked_fill(optical_mask, 0.0), sar.masked_fill(sar_mask, 0.0)


class SensorPerturbation(nn.Module):
    """Vary radiometry, gap size and fill during source continuation."""

    def __init__(self) -> None:
        super().__init__()
        self.area_logits = nn.Parameter(torch.zeros(2, dtype=torch.float32))

    def penalty(self) -> Tensor:
        """Return the unweighted area penalty on the original logits."""
        return (self.area_logits.sigmoid() - 0.5).square().mean()

    @staticmethod
    def _radiometry(
        image: Tensor,
        generator: torch.Generator,
        gain: float,
        shift: float,
        band_shift: float,
        noise: float,
    ) -> Tensor:
        batch, channels = image.shape[:2]
        common = (batch, 1, 1, 1)
        per_band = (batch, channels, 1, 1)
        lattice = (batch, channels, 6, 6)
        params = {"device": image.device, "generator": generator}
        scale = (torch.randn(common, **params) * gain).clamp(-0.5, 0.5).exp()
        offset = torch.randn(common, **params) * shift
        band_offset = torch.randn(per_band, **params) * band_shift
        coarse = torch.randn(lattice, **params) * noise
        field = F.interpolate(coarse, size=image.shape[-2:], mode="bilinear", align_corners=False)
        return image * scale + offset + band_offset + field

    @staticmethod
    def _mask(image: Tensor, draws: Tensor, active: Tensor, logit: Tensor) -> Tensor:
        height, width = image.shape[-2:]
        area = 0.08 + (0.60 - 0.08) * (logit + 1.8 * (draws[0] - 0.5)).sigmoid()
        aspect = (0.30 * (draws[1] - 0.5)).exp()
        extent_y, extent_x = height * area.sqrt() * aspect, width * area.sqrt() / aspect
        span_y, span_x = extent_y.detach().round(), extent_x.detach().round()
        y0 = (draws[2] * (height - span_y + 1)).floor()
        x0 = (draws[3] * (width - span_x + 1)).floor()

        rows = torch.arange(height, device=image.device)
        cols = torch.arange(width, device=image.device)
        y = rows[None, :, None] - y0[:, None, None]
        x = cols[None, None, :] - x0[:, None, None]
        hard = (y >= 0) & (y < span_y[:, None, None]) & (x >= 0) & (x < span_x[:, None, None])

        # The soft boundary carries gradients through the continuous side
        # lengths. Its center is fixed by the sampled hard rectangle.
        yc = y0 + 0.5 * (span_y - 1.0)
        xc = x0 + 0.5 * (span_x - 1.0)
        dy = (rows[None, :] - yc[:, None]).abs()
        dx = (cols[None, :] - xc[:, None]).abs()
        soft_y = ((0.5 * extent_y[:, None] - dy) / 1.25).sigmoid()
        soft_x = ((0.5 * extent_x[:, None] - dx) / 1.25).sigmoid()
        soft = soft_y[:, :, None] * soft_x[:, None, :]
        mask = hard.to(image.dtype) + (soft - soft.detach())
        return image * (1.0 - (mask * active[:, None, None])[:, None])

    def forward(
        self, optical: Tensor, sar: Tensor, generator: torch.Generator
    ) -> tuple[Tensor, Tensor]:
        batch, device = len(optical), optical.device
        optical = self._radiometry(optical, generator, 0.20, 0.22, 0.07, 0.11)
        sar = self._radiometry(sar, generator, 0.16, 0.24, 0.0, 0.09)
        # Optical only, both sensors, SAR only, or neither (55%, 15%, 8%, 22%).
        event = torch.rand((batch,), generator=generator, device=device)
        draws = torch.rand((2, 4, batch), generator=generator, device=device)

        # Reverse only the segmentation gradient of the two area logits.
        fixed = self.area_logits.detach()
        reversed_logits = fixed - (self.area_logits - fixed)
        keep = self._mask(
            torch.ones_like(optical[:, :1]), draws[0], event < 0.70, reversed_logits[0]
        )
        with torch.no_grad():
            choose_mean = torch.rand((batch, 1, 1, 1), generator=generator, device=device)
            visible_sum = (optical * keep).sum((-2, -1), keepdim=True)
            mean_fill = visible_sum / keep.sum((-2, -1), keepdim=True)
            fill = mean_fill * (choose_mean < 0.20)
        optical = optical * keep + fill * (1.0 - keep)
        sar = self._mask(sar, draws[1], (event >= 0.55) & (event < 0.78), reversed_logits[1])
        return optical, sar

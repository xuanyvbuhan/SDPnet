"""项目二：非完备光学–SAR 地物分割。独立 PyTorch 实现；不依赖旧项目。

forward(optical, sar) 返回概率、路由权重和两位专家的输出。
training_loss(optical, sar, target) 额外训练有界退化支路。
约定：输入是已配准、按源训练统计标准化的 BCHW 浮点张量。
"""
import math
from typing import Optional, Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F


def _block(cin, cout, k=3, stride=1):
    # 每组至少两个通道；不使用旧项目的 BN 启动或 EMA 状态。
    groups = next(g for g in (8, 4, 2, 1) if cout % g == 0 and cout // g >= 2)
    return nn.Sequential(nn.Conv2d(cin, cout, k, stride, k // 2, bias=False),
                         nn.GroupNorm(groups, cout), nn.SiLU())


def _up(x, hw):
    return F.interpolate(x, size=hw, mode="bilinear", align_corners=False)


def _local_mean(x, k):
    r = k // 2
    return F.avg_pool2d(F.pad(x, (r, r, r, r), mode="replicate"), k, stride=1)


def _local_std(x, k):
    # Float32 variance avoids overflow in mixed precision.
    x = x.float()
    return (_local_mean(x.square(), k) - _local_mean(x, k).square()).clamp_min(0).add(1e-6).sqrt()


class ModalityStage(nn.Module):
    """每一级独立处理光学与 SAR；下采样后保留多感受野残差。"""
    def __init__(self, cin, width, optical):
        super().__init__()
        self.optical = optical
        self.down = _block(cin, width, stride=2)
        if optical:
            self.context = nn.Conv2d(width, width, 5, padding=2, groups=width)
            self.detail = nn.Sequential(
                nn.Conv2d(width, width, (1, 7), padding=(0, 3), groups=width),
                nn.SiLU(), nn.Conv2d(width, width, (7, 1), padding=(3, 0), groups=width))
        else:
            self.context = nn.Conv2d(width, width, 3, padding=2, dilation=2, groups=width)
            self.detail = nn.Conv2d(2 * width, width, 1)
        self.reduce = _block(3 * width, width, k=1)

    def forward(self, x):
        z = self.down(x)
        if self.optical:
            detail = self.detail(z)
        else:
            stat = torch.cat((_local_mean(z, 3), _local_std(z, 3).to(z.dtype)), 1)
            detail = self.detail(stat)
        return z + self.reduce(torch.cat((z, self.context(z), detail), 1))


class CrossModalExchange(nn.Module):
    """同尺度的差异、乘积与余弦相似度指导双向残差交换。"""
    def __init__(self, width):
        super().__init__()
        self.opt_proj = nn.Conv2d(width, width, 1)
        self.sar_proj = nn.Conv2d(width, width, 1)
        self.gates = nn.Conv2d(2 * width + 1, 2 * width, 1)
        self.fuse = _block(2 * width, width, k=1)

    def forward(self, optical, sar):
        u, v = self.opt_proj(optical), self.sar_proj(sar)
        cos = F.cosine_similarity(u.float(), v.float(), dim=1, eps=1e-6).unsqueeze(1)
        cues = torch.cat(((u - v).abs(), u * v, cos.to(u.dtype)), 1)
        go, gs = self.gates(cues).sigmoid().chunk(2, 1)
        o, s = optical + go * v, sar + gs * u
        return o, s, self.fuse(torch.cat((o, s), 1)), 1.0 - cos


class SegmentationExpert(nn.Module):
    """完整专家：三个模态专属尺度、三个交换块、跳连解码器和独立分割头。"""
    def __init__(self, optical_channels, sar_channels, num_classes, widths):
        super().__init__()
        w1, w2, w3 = widths
        self.optical = nn.ModuleList(ModalityStage(i, o, True)
                                     for i, o in zip((optical_channels, w1, w2), widths))
        self.sar = nn.ModuleList(ModalityStage(i, o, False)
                                 for i, o in zip((sar_channels, w1, w2), widths))
        self.exchanges = nn.ModuleList(CrossModalExchange(w) for w in widths)
        self.decode2, self.decode1 = _block(w3 + w2, w2), _block(w2 + w1, w1)
        self.head = nn.Sequential(_block(w1, w1), nn.Conv2d(w1, num_classes, 1))

    def forward(self, optical, sar):
        hw = optical.shape[-2:]
        o, s = optical, sar
        skips = []
        for j, (ob, sb, exchange) in enumerate(zip(self.optical, self.sar, self.exchanges)):
            o, s, skip, distance = exchange(ob(o), sb(s))
            skips.append(skip)
            if j == 0:
                near_distance = distance
        s1, s2, s3 = skips
        d2 = self.decode2(torch.cat((_up(s3, s2.shape[-2:]), s2), 1))
        d1 = self.decode1(torch.cat((_up(d2, s1.shape[-2:]), s1), 1))
        return _up(self.head(d1), hw), _up(near_distance, hw)


class BoundedDegradation(nn.Module):
    """仅在训练启用。局部遮挡/波段缺损和噪声；两种模态各有一个强度。

    默认不假定 SAR 特征具有线性辐射单位，用局部噪声和缺测测试信息受损。
    仅当输入确为线性强度时才选 linear_intensity，并提供标准化所用的源均值/标准差。
    """
    def __init__(self, sar_channels, mode="learned", sigma_bounds=((0.04, 0.30), (0.04, 0.35)),
                 clean_probability=0.25, sar_noise="feature",
                 sar_mean: Optional[Sequence[float]] = None,
                 sar_std: Optional[Sequence[float]] = None):
        super().__init__()
        if mode not in ("learned", "fixed", "off") or sar_noise not in ("feature", "linear_intensity"):
            raise ValueError("Unknown degradation mode or SAR noise domain")
        if not 0 <= clean_probability <= 1:
            raise ValueError("clean_probability must be in [0,1]")
        bounds = torch.as_tensor(sigma_bounds, dtype=torch.float32)
        if (bounds.shape != (2, 2) or not bounds.isfinite().all()
                or not ((bounds[:, 1] > bounds[:, 0]) & (bounds[:, 0] >= 0)).all()):
            raise ValueError("sigma_bounds: ((opt_min,opt_max),(sar_min,sar_max)) with 0 <= min < max")
        self.register_buffer("bounds", bounds)
        self.raw_strength = nn.Parameter(torch.zeros(2), requires_grad=mode == "learned")
        self.mode, self.clean_probability, self.sar_noise = mode, clean_probability, sar_noise
        if sar_noise == "linear_intensity":
            if sar_mean is None or sar_std is None:
                raise ValueError("Linear-intensity speckle needs source sar_mean and sar_std")
            mu, sd = (torch.tensor(a, dtype=torch.float32) for a in (sar_mean, sar_std))
            if (mu.shape != (sar_channels,) or sd.shape != mu.shape or
                    not torch.isfinite(mu).all() or not torch.isfinite(sd).all()
                    or (mu < 0).any() or (sd <= 0).any()):
                raise ValueError("Invalid per-channel SAR source statistics")
            offset = mu / sd
        else:
            offset = torch.zeros(sar_channels)
        self.register_buffer("sar_offset", offset.reshape(1, -1, 1, 1))

    def strengths(self):
        lo, hi = self.bounds.unbind(1)
        return lo + (hi - lo) * self.raw_strength.sigmoid()

    @staticmethod
    def _rectangle(x):
        b, _, h, w = x.shape
        def axis(n):
            span = (n * (0.18 + 0.37 * torch.rand(b, 1, 1, device=x.device))).round().clamp(1, n)
            start = (torch.rand_like(span) * (n - span + 1)).floor()
            return start, start + span
        y0, y1 = axis(h)
        x0, x1 = axis(w)
        y = torch.arange(h, device=x.device).view(1, h, 1)
        xcol = torch.arange(w, device=x.device).view(1, 1, w)
        return ((y >= y0) & (y < y1) & (xcol >= x0) & (xcol < x1)).unsqueeze(1)

    def forward(self, optical, sar):
        if not self.training or self.mode == "off":
            return optical, sar
        b, c = optical.shape[:2]
        dev = optical.device
        active = torch.rand(b, 1, 1, 1, device=dev) >= self.clean_probability
        which = torch.randint(3, (b, 1, 1, 1), device=dev)  # optical, SAR, both
        mo = self._rectangle(optical) & active & (which != 1)
        ms = self._rectangle(sar) & active & (which != 0)
        so, ss = self.strengths()
        # Fill masked cells with the source mean (0 in standardized space).
        optical_mode = torch.randint(3, (b, 1, 1, 1), device=dev)
        channel = torch.randint(c, (b, 1, 1, 1), device=dev)
        band = torch.arange(c, device=dev).view(1, c, 1, 1) == channel
        o_noise = optical + so * torch.randn_like(optical)
        o_bad = torch.where((optical_mode == 1) | ((optical_mode == 2) & band), 0.0, o_noise)
        if self.sar_noise == "linear_intensity":
            # Log-normal speckle of mean 1, applied BEFORE standardization algebraically.
            gain = (ss * torch.randn_like(sar) - 0.5 * ss.square()).exp()
            s_noise = (sar + self.sar_offset) * gain - self.sar_offset
        else:
            s_noise = sar + ss * torch.randn_like(sar)
        s_bad = torch.where(torch.rand(b, 1, 1, 1, device=dev) < 0.25, 0.0, s_noise)
        return torch.where(mo, o_bad, optical), torch.where(ms, s_bad, sar)


class LocalExpertRiskRouter(nn.Module):
    """路由两位双模态专家，顺序始终是 (reference, robust)。"""
    def __init__(self, temperature, routing):
        super().__init__()
        if not math.isfinite(temperature) or temperature <= 0 or routing not in ("local", "global", "mean"):
            raise ValueError("Use T > 0 and local/global/mean routing")
        self.temperature, self.routing = float(temperature), routing
        self.score = nn.Sequential(nn.Conv2d(8, 16, 3, padding=1), nn.SiLU(), nn.Conv2d(16, 2, 1))

    @staticmethod
    def _uncertainty(log_p):
        p = log_p.exp()
        entropy = -(p * log_p).sum(1, keepdim=True) / math.log(p.size(1))
        top = p.topk(2, dim=1).values
        return entropy, top[:, :1] - top[:, 1:]

    def forward(self, ref, rob, optical, sar):
        zr, dr = ref
        zb, db = rob
        lr, lb = zr.float().log_softmax(1), zb.float().log_softmax(1)
        # The scorer sees observables only. Detach evidence so experts cannot lower
        # their routing target just by changing their reported confidence.
        with torch.no_grad():
            ur, mr = self._uncertainty(lr)
            ub, mb = self._uncertainty(lb)
            delta = (lr.exp() - lb.exp()).abs().sum(1, keepdim=True) * 0.5
            qo, qs = (_local_std(x, 5).mean(1, keepdim=True).log1p() for x in (optical, sar))
            evidence = torch.cat((ur, ub, mr, mb, delta, (dr + db) * 0.5, qo, qs), 1)
        if self.routing == "mean":
            risks = torch.zeros_like(evidence[:, :2])
        else:
            risks = self.score(evidence).float()
            if self.routing == "global":
                risks = risks.mean((-2, -1), keepdim=True).expand_as(risks)
        log_w = (-risks / self.temperature).log_softmax(1)
        # Mix class probabilities, NOT raw logits. Log space keeps sparse NLL stable.
        log_mix = torch.logaddexp(lr + log_w[:, :1], lb + log_w[:, 1:])
        return {"prob": log_mix.exp(), "log_prob": log_mix, "weights": log_w.exp(),
                "log_weights": log_w, "risks": risks, "ref_prob": lr.exp(), "rob_prob": lb.exp(),
                "u_ref": ur, "u_rob": ub}


class Project2Net(nn.Module):
    """项目二主模型。widths、强度范围和损失系数是可复现的初始值，不是选模结果。"""
    def __init__(self, optical_channels, sar_channels, num_classes,
                 widths=(16, 32, 64), routing="local", temperature=1.0,
                 degradation="learned", sigma_bounds=((0.04, 0.30), (0.04, 0.35)),
                 clean_probability=0.25, sar_noise="feature", sar_mean=None, sar_std=None):
        super().__init__()
        if min(optical_channels, sar_channels) < 1 or num_classes < 2 or len(widths) != 3 or min(widths) < 2:
            raise ValueError("Need positive input channels, >=2 classes and three widths of >=2")
        self.optical_channels, self.sar_channels, self.num_classes = optical_channels, sar_channels, num_classes
        args = (optical_channels, sar_channels, num_classes, widths)
        self.reference = SegmentationExpert(*args)
        self.robust = SegmentationExpert(*args)  # same architecture; no parameter sharing
        self.degradation = BoundedDegradation(sar_channels, degradation, sigma_bounds, clean_probability,
                                             sar_noise, sar_mean, sar_std)
        self.router = LocalExpertRiskRouter(temperature, routing)

    def _check(self, o, s):
        if (o.ndim != 4 or s.ndim != 4 or o.shape[0] != s.shape[0] or
                o.shape[-2:] != s.shape[-2:] or o.shape[1] != self.optical_channels or
                s.shape[1] != self.sar_channels or o.device != s.device or
                o.dtype != s.dtype or not o.is_floating_point()):
            raise ValueError("Expected registered floating BCHW inputs with configured channels on the same device")

    def forward(self, optical: Tensor, sar: Tensor):
        """部署路径：只需实际输入的两张图，不读取标签、掩码或退化位置。"""
        self._check(optical, sar)
        return self.router(self.reference(optical, sar), self.robust(optical, sar), optical, sar)

    def training_loss(self, optical: Tensor, sar: Tensor, target: Tensor, *,
                      ignore_index=255, expert_weight=1.0, rank_weight=0.2,
                      rank_temperature=1.0, strength_prior_weight=0.01):
        """参考专家在原观测上学；鲁棒专家在训练视图上学；路由比较同一观测。

        返回 (标量损失, 分项字典)。target 为 BHW、int64、类别 0..K-1，未标注置 255。
        整个 batch 没有标签时损失为 0；调用方应跳过 optimizer.step()。
        """
        if not self.training:
            raise RuntimeError("Call model.train() before training_loss()")
        if not math.isfinite(rank_temperature) or rank_temperature <= 0:
            raise ValueError("rank_temperature must be positive")
        self._check(optical, sar)
        if target.shape != (optical.size(0), *optical.shape[-2:]) or target.dtype != torch.long or target.device != optical.device:
            raise ValueError("Expected sparse int64 labels BHW on the same device as inputs")
        valid = target != ignore_index
        n = valid.sum()
        def avg(loss):
            return (loss * valid).sum() / n.clamp_min(1)
        def ce(logits):
            return F.cross_entropy(logits.float(), target, ignore_index=ignore_index, reduction="none")

        clean_ref = self.reference(optical, sar)
        o_obs, s_obs = self.degradation(optical, sar)
        rob = self.robust(o_obs, s_obs)
        with torch.no_grad():
            # Same-view comparator. No second reference update from a synthetic
            # corruption; the reference is optimized only on the original pair.
            if o_obs is optical and s_obs is sar:
                paired_ref = tuple(t.detach() for t in clean_ref)
            else:
                paired_ref = self.reference(o_obs.detach(), s_obs.detach())
        out = self.router(paired_ref, rob, o_obs, s_obs)
        rob_err = ce(rob[0])
        l_ref, l_rob = avg(ce(clean_ref[0])), avg(rob_err)
        l_mix = avg(F.nll_loss(out["log_prob"], target, ignore_index=ignore_index, reduction="none"))
        with torch.no_grad():
            errors = torch.stack((ce(paired_ref[0]), rob_err.detach()), dim=1)
            preferred = (-errors / rank_temperature).softmax(1)
        l_rank = avg(-(preferred * out["log_weights"]).sum(1))
        if self.router.routing == "mean":
            l_rank = l_mix.new_zeros(())  # the fixed average has no scorer to supervise
        l_prior = (self.degradation.raw_strength.sigmoid() - 0.5).square().mean() * (n > 0)
        loss = l_mix + expert_weight * (l_ref + l_rob) * 0.5 + rank_weight * l_rank + strength_prior_weight * l_prior
        return loss, {"fused_nll": l_mix.detach(), "ref_ce": l_ref.detach(), "rob_ce": l_rob.detach(),
                      "rank": l_rank.detach(), "strength_prior": l_prior.detach(), "labelled": n.detach()}

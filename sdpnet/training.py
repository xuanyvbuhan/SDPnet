"""Source training for SDPnet. The target city never enters model selection."""

from __future__ import annotations

import csv
from copy import deepcopy
import math
import random

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import IGNORE
from .evaluation import batch_to_device, checkpoint_objective, evaluate, source_folds
from .model import SDPnet
from .perturbations import SensorPerturbation, WarmupMask


def seed_run(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def geometric_transform(optical, sar, labels, rng):
    """Apply a single random dihedral transform to the aligned batch."""
    angle = rng.randrange(4)
    flip = rng.getrandbits(1)

    def transform(field):
        rotated = field.rot90(angle, (-2, -1))
        return rotated.flip((-1,)) if flip else rotated

    return transform(optical), transform(sar), transform(labels)


def fit_stage(train, validation, seed, device, initial, output, *, warmup):
    """Initialize from ImageNet or continue from the best source initialization."""
    seed_run(seed)
    model = SDPnet()
    if warmup:
        model.initialize_encoder(initial)
    else:
        model.load_state_dict(torch.load(initial, weights_only=True, map_location="cpu"))
    model.to(device)
    batch_size = 16
    epochs = 4 if warmup else 5
    lrs = (1e-4, 1e-3) if warmup else (6e-5, 2.4e-4)
    groups = [
        {"params": model.model.segformer.parameters(), "lr": lrs[0]},
        {"params": model.model.decode_head.parameters(), "lr": lrs[1]},
    ]
    use_cuda = device.type == "cuda"
    bf16 = use_cuda and torch.cuda.is_bf16_supported()
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01, fused=True if use_cuda and not warmup else None)
    if warmup:
        perturb = WarmupMask()
        candidate = model
    else:
        perturb = SensorPerturbation().to(device)
        area_optimizer = torch.optim.Adam(perturb.parameters(), lr=0.005)
        generator = torch.Generator(device=device).manual_seed(seed + 710)
        geometry = random.Random(seed + 230)
        candidate = deepcopy(model).eval().requires_grad_(False)
        folds = source_folds(validation)

    total_steps = epochs * math.ceil(len(train) / batch_size)
    expected = sum(len(pixels) for pixels in train.positions)
    best, step = None, 0
    history = []
    with output.with_suffix(".csv").open("x", newline="", encoding="utf-8") as stream:
        log = csv.writer(stream)
        log.writerow(["epoch", "step", "labeled_pixels", "cross_entropy", "encoder_lr"])
        for epoch in range(1, epochs + 1):
            model.train()
            loader = DataLoader(
                train, batch_size=batch_size, shuffle=True, pin_memory=use_cuda,
                generator=torch.Generator().manual_seed(seed + epoch - 1),
            )
            seen = 0
            for batch in loader:
                step += 1
                optical, sar, target = batch_to_device(batch, device)
                labeled = int(target.ne(IGNORE).sum())
                if labeled == 0:
                    raise ValueError("Batch contains no supervised pixels.")
                seen += labeled
                if warmup:
                    torch.manual_seed(seed * 100_000 + step)
                    optical, sar = perturb(optical, sar)
                else:
                    optical, sar, target = geometric_transform(optical, sar, target, geometry)
                    optical, sar = perturb(optical, sar, generator)
                    factor = 0.20 + 0.40 * (1 + math.cos(math.pi * (step - 1) / total_steps))
                    for group, base_lr in zip(optimizer.param_groups, lrs, strict=True):
                        group["lr"] = base_lr * factor
                    area_optimizer.zero_grad(set_to_none=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                    logits = model(optical, sar)
                    ce = F.cross_entropy(
                        logits, target, ignore_index=IGNORE, label_smoothing=0.0 if warmup else 0.025
                    )
                loss = ce if warmup else ce + 0.02 * perturb.penalty()
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss at step {step}.")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                optimizer.step()
                if not warmup:
                    area_optimizer.step()
                    with torch.no_grad():
                        torch._foreach_lerp_(list(candidate.parameters()), list(model.parameters()), 0.035)
                log.writerow((epoch, step, labeled, ce.item(), optimizer.param_groups[0]["lr"]))
            stream.flush()
            if seen != expected:
                raise ValueError(f"Expected {expected} labels per epoch, observed {seen}.")

            if warmup:
                result = evaluate(candidate, validation, validation.city, include_clean=False)
                score = (result[0.0]["masked"]["miou"],)
            else:
                # EMA averages parameters only. Carry the current batch-normalization buffers.
                for dst, src in zip(candidate.buffers(), model.buffers(), strict=True):
                    dst.copy_(src)
                score = checkpoint_objective(candidate, validation, folds)

            history.append({"epoch": epoch, "source_objective": score})
            print(f"{output.stem} {epoch}/{epochs}  source objective {score}", flush=True)
            if best is None or score > best:
                best, selected_epoch = score, epoch
                torch.save(candidate.state_dict(), output)
    return {"selected_epoch": selected_epoch, "history": history, "updates": step}

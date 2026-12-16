"""Deterministic optical gaps, spatial validation and MSLCC scoring."""

from __future__ import annotations

import hashlib
import math
from statistics import mean

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .data import BLOCK, CLASSES, IGNORE


GAMMAS = (0.0, 0.15, 0.30, 0.45, 0.60)
NUM_CLASSES = len(CLASSES)


def optical_gap(optical, tile, city):
    """Mask the same approximately 50% of each standardized tile for every run."""
    height, width = optical.shape[-2:]
    dy, dx = (round(n * math.sqrt(0.5)) for n in (height, width))
    mask = np.zeros((len(optical), 1, height, width), dtype=bool)
    positions = zip(tile["y0"].tolist(), tile["x0"].tolist(), strict=True)
    for i, (y0, x0) in enumerate(positions):
        key = f"9303|{city}|{y0}|{x0}|s2".encode()
        digest = hashlib.sha256(key).digest()
        y = round(int.from_bytes(digest[:8], "big") / (2**64 - 1) * (height - dy))
        x = round(int.from_bytes(digest[8:16], "big") / (2**64 - 1) * (width - dx))
        mask[i, :, y:y + dy, x:x + dx] = True
    return optical.masked_fill(torch.from_numpy(mask).to(optical.device), 0.0)


def source_folds(validation):
    """Exclude the central 384-pixel block column from both validation folds."""
    center = validation.tiles[0]["spatial_shape"][1] // (2 * BLOCK)
    folds = {"west": [], "east": []}
    for i, tile in enumerate(validation.tiles):
        col = tile["x0"] // BLOCK
        if col != center:
            folds["west" if col < center else "east"].append(i)
    if not all(folds.values()):
        raise ValueError("Source validation requires labeled tiles in both folds.")
    return folds


def class_counts(validation, indices):
    counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    for i in indices:
        tile = validation.tiles[i]
        patch = validation.labels[tile["y0"]:tile["y1"], tile["x0"]:tile["x1"]]
        counts += np.bincount(patch[patch != IGNORE], minlength=NUM_CLASSES)
    return counts


def score_weights(counts, gamma, device):
    """Compute the class multipliers in float64, then apply them in float32."""
    if gamma == 0:
        return torch.ones((1, NUM_CLASSES, 1, 1), device=device)
    counts = np.asarray(counts, dtype=np.float64)
    if (counts.shape != (NUM_CLASSES,) or not np.isfinite(counts).all()
            or np.any(counts < 0) or counts.sum() <= 0):
        raise ValueError("Expected four nonnegative source counts with positive total.")
    weights = (counts / counts.sum()).clip(0.015, 1.0) ** gamma
    return torch.as_tensor(weights, dtype=torch.float32, device=device)[None, :, None, None]


def metrics(matrix):
    """Rows are true classes. Average recalls over present classes and IoU over four."""
    matrix = np.asarray(matrix, dtype=np.int64)
    support, predicted = matrix.sum(1), matrix.sum(0)
    if matrix.sum() == 0:
        raise ValueError("No labeled pixels in the evaluation split.")
    tp = matrix.diagonal()
    union = support + predicted - tp
    present = support > 0
    iou = np.divide(tp, union, out=np.zeros_like(tp, dtype=float), where=union > 0)
    return {
        "oa": 100 * float(tp.sum() / matrix.sum()),
        "aa": 100 * float(np.mean(tp[present] / support[present])),
        "miou": 100 * float(iou.mean()),
        "confusion_matrix": matrix.tolist(),
    }


def batch_to_device(batch, device):
    return tuple(batch[name].to(device, non_blocking=True) for name in ("optical", "sar", "target"))


@torch.inference_mode()
def evaluate(model, data, city, *, counts=None, gammas=(0.0,), include_clean=True):
    """Accumulate integer counts before computing metrics. One pass per input view."""
    model.eval()
    device = next(model.parameters()).device
    loader = DataLoader(data, batch_size=24, pin_memory=device.type == "cuda")
    weights = {g: score_weights(counts, g, device) for g in gammas}
    names = ("clean", "masked") if include_clean else ("masked",)
    matrices = {
        g: {name: np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64) for name in names}
        for g in gammas
    }
    for batch in loader:
        optical, sar, labels = batch_to_device(batch, device)
        valid = labels != IGNORE
        truth = labels[valid].cpu().numpy()
        masked = optical_gap(optical, batch["tile"], city)
        for name in names:
            view = optical if name == "clean" else masked
            probabilities = model(view, sar).float().softmax(1)
            for gamma, multiplier in weights.items():
                pred = (probabilities * multiplier).argmax(1)[valid].cpu().numpy()
                codes = NUM_CLASSES * truth + pred
                matrices[gamma][name] += np.bincount(
                    codes, minlength=NUM_CLASSES**2
                ).reshape(NUM_CLASSES, NUM_CLASSES)
    return {g: {k: metrics(m) for k, m in cases.items()} for g, cases in matrices.items()}


def checkpoint_objective(model, validation, folds):
    """Rank continuation epochs by unadjusted masked OA/AA, then masked mIoU."""
    rows = [
        evaluate(model, Subset(validation, ids), validation.city, include_clean=False)[0.0]["masked"]
        for ids in folds.values()
    ]
    return mean((r["oa"] + r["aa"]) / 2 for r in rows), mean(r["miou"] for r in rows)


def select_scores(model, validation):
    """Fit the exponent with opposite-fold counts, then pool both folds for deployment."""
    folds = source_folds(validation)
    counts = {name: class_counts(validation, ids) for name, ids in folds.items()}
    grid = {}
    for side, opposite in (("west", "east"), ("east", "west")):
        grid[side] = evaluate(
            model, Subset(validation, folds[side]), validation.city,
            counts=counts[opposite], gammas=GAMMAS,
        )

    def objective(gamma):
        rows = [scores[gamma] for scores in grid.values()]
        return (
            mean(r["masked"]["miou"] for r in rows),
            mean((r["masked"]["oa"] + r["masked"]["aa"]) / 2 for r in rows),
            mean(r["clean"]["miou"] for r in rows),
        )

    best = max(GAMMAS, key=objective)
    return {
        "gamma": best,
        "prior_counts": (counts["west"] + counts["east"]).tolist(),
        "source_objectives": {str(g): list(objective(g)) for g in GAMMAS},
    }

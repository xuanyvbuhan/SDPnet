"""Evaluate trained project-two checkpoints on deterministic local damage."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))

from project2_model import TwoExpertRiskRoutingModel
from train_project2_mslcc import (
    CLASS_NAMES,
    IGNORE_INDEX,
    N_CLASSES,
    MSLCCSourceDataset,
    _confusion_matrix,
    metrics_from_confusion,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _box_mask(batch_size: int, height: int, width: int, severity: float,
              seed: int, batch_index: int, offset: int, device: torch.device) -> torch.Tensor:
    box_height = max(1, round(height * severity ** 0.5))
    box_width = max(1, round(width * severity ** 0.5))
    masks = torch.zeros((batch_size, 1, height, width), dtype=torch.bool, device=device)
    for sample_index in range(batch_size):
        rng = random.Random(seed + batch_index * 1009 + sample_index * 9176 + offset)
        top = rng.randrange(height - box_height + 1)
        left = rng.randrange(width - box_width + 1)
        masks[sample_index, :, top:top + box_height, left:left + box_width] = True
    return masks


def _empty_condition() -> dict:
    return {
        "confusions": {
            head: {region: np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
                   for region in ("all", "damaged", "undamaged")}
            for head in ("fused", "reference", "robust")
        },
        "robust_weight_sum": {region: 0.0 for region in ("all", "damaged", "undamaged")},
        "robust_weight_count": {region: 0 for region in ("all", "damaged", "undamaged")},
        "damage_pixels": 0,
        "total_pixels": 0,
    }


def _add_predictions(accumulator: dict, output, target: torch.Tensor,
                     damage_mask: torch.Tensor | None) -> None:
    valid = target != IGNORE_INDEX
    predictions = {
        "fused": output.fused_log_probs.argmax(dim=1),
        "reference": output.reference_logits.argmax(dim=1),
        "robust": output.robust_logits.argmax(dim=1),
    }
    for head, prediction in predictions.items():
        accumulator["confusions"][head]["all"] += _confusion_matrix(
            prediction, target, N_CLASSES
        )
        if damage_mask is not None:
            damaged = damage_mask[:, 0] & valid
            undamaged = ~damage_mask[:, 0] & valid
            accumulator["confusions"][head]["damaged"] += _confusion_matrix(
                prediction[damaged], target[damaged], N_CLASSES
            )
            accumulator["confusions"][head]["undamaged"] += _confusion_matrix(
                prediction[undamaged], target[undamaged], N_CLASSES
            )

    robust_weights = output.expert_weights[:, 1]
    accumulator["robust_weight_sum"]["all"] += float(robust_weights.sum().cpu())
    accumulator["robust_weight_count"]["all"] += robust_weights.numel()
    if damage_mask is not None:
        damaged = damage_mask[:, 0]
        undamaged = ~damaged
        accumulator["robust_weight_sum"]["damaged"] += float(robust_weights[damaged].sum().cpu())
        accumulator["robust_weight_count"]["damaged"] += int(damaged.sum().item())
        accumulator["robust_weight_sum"]["undamaged"] += float(robust_weights[undamaged].sum().cpu())
        accumulator["robust_weight_count"]["undamaged"] += int(undamaged.sum().item())
        accumulator["damage_pixels"] += int(damaged.sum().item())
        accumulator["total_pixels"] += damaged.numel()
    else:
        accumulator["total_pixels"] += robust_weights.numel()


def _finish_condition(accumulator: dict) -> dict:
    result = {
        "damage_fraction": (
            accumulator["damage_pixels"] / accumulator["total_pixels"]
            if accumulator["total_pixels"] else 0.0
        ),
        "heads": {},
        "robust_weight_mean": {},
    }
    for head, regions in accumulator["confusions"].items():
        result["heads"][head] = {}
        for region, matrix in regions.items():
            if region == "all" or matrix.sum() > 0:
                result["heads"][head][region] = metrics_from_confusion(matrix)
    for region, total in accumulator["robust_weight_sum"].items():
        count = accumulator["robust_weight_count"][region]
        if region == "all" or count > 0:
            result["robust_weight_mean"][region] = total / count if count else None
    return result


def evaluate(args: argparse.Namespace) -> dict:
    checkpoint_path = args.checkpoint.resolve()
    protocol_path = args.protocol.resolve()
    root = args.root.resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    device = torch.device(args.device)
    routing = args.routing or config["routing"]

    dataset = MSLCCSourceDataset(
        root=root,
        protocol=protocol,
        split="val",
        ratio=float(config["ratio"]),
        seed=int(config["seed"]),
        max_tiles=args.max_tiles,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    model = TwoExpertRiskRoutingModel(
        optical_channels=4,
        sar_channels=1,
        num_classes=N_CLASSES,
        width=int(config["width"]),
        sigma_min=float(config["sigma_min"]),
        sigma_max=float(config["sigma_max"]),
        initial_sigma=float(config["initial_sigma"]),
        clean_probability=float(config["clean_probability"]),
        route_temperature=float(config["route_temperature"]),
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    condition_names = ("clean", "optical_box_50", "sar_box_50", "dual_box_25")
    accumulators = {name: _empty_condition() for name in condition_names}
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader):
            optical = batch["optical"].to(device, non_blocking=True)
            sar = batch["sar"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            batch_size, _, height, width = optical.shape

            optical_mask_50 = _box_mask(
                batch_size, height, width, 0.50, args.corruption_seed,
                batch_index, 11, device
            )
            sar_mask_50 = _box_mask(
                batch_size, height, width, 0.50, args.corruption_seed,
                batch_index, 29, device
            )
            optical_mask_25 = _box_mask(
                batch_size, height, width, 0.25, args.corruption_seed,
                batch_index, 47, device
            )
            sar_mask_25 = _box_mask(
                batch_size, height, width, 0.25, args.corruption_seed,
                batch_index, 71, device
            )

            views = (
                ("clean", optical, sar, None),
                ("optical_box_50", optical.masked_fill(optical_mask_50, 0.0), sar, optical_mask_50),
                ("sar_box_50", optical, sar.masked_fill(sar_mask_50, 0.0), sar_mask_50),
                (
                    "dual_box_25",
                    optical.masked_fill(optical_mask_25, 0.0),
                    sar.masked_fill(sar_mask_25, 0.0),
                    optical_mask_25 | sar_mask_25,
                ),
            )
            for name, optical_view, sar_view, damage_mask in views:
                output = model(
                    optical_view,
                    sar_view,
                    routing=routing,
                    apply_degradation=False,
                )
                _add_predictions(accumulators[name], output, target, damage_mask)

    return {
        "status": "ok",
        "dataset": protocol["dataset"],
        "source_city": protocol["source_city"],
        "target_city_not_loaded": protocol["target_city"],
        "split": "source validation",
        "routing": routing,
        "training_routing": config["routing"],
        "seed": int(config["seed"]),
        "ratio": float(config["ratio"]),
        "steps": int(checkpoint["step"]),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "protocol": str(protocol_path),
        "protocol_sha256": _sha256(protocol_path),
        "corruption_seed": args.corruption_seed,
        "box_fill_value": "zero in source-training-standardized feature space",
        "conditions": {
            name: _finish_condition(accumulators[name]) for name in condition_names
        },
    }


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--root", type=Path,
                        default=Path(r"D:\datasets\MSLCC\extracted\multi_sensor_landcover_classification"))
    parser.add_argument("--protocol", type=Path,
                        default=project_root / "protocols" / "mslcc_berlin_to_munich_equal_class.json")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-tiles", type=int, default=None)
    parser.add_argument("--corruption-seed", type=int, default=9303)
    parser.add_argument("--routing", choices=("reference_only", "robust_only", "fixed_average",
                                                "global_gate", "local"), default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = evaluate(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({
        "status": result["status"],
        "routing": result["routing"],
        "training_routing": result["training_routing"],
        "seed": result["seed"],
        "steps": result["steps"],
        "out": str(args.out.resolve()),
        "clean_miou": result["conditions"]["clean"]["heads"]["fused"]["all"]["miou"],
        "optical_masked_miou": result["conditions"]["optical_box_50"]["heads"]["fused"]["all"]["miou"],
        "sar_masked_miou": result["conditions"]["sar_box_50"]["heads"]["fused"]["all"]["miou"],
        "dual_masked_miou": result["conditions"]["dual_box_25"]["heads"]["fused"]["all"]["miou"],
    }, indent=2))


if __name__ == "__main__":
    main()

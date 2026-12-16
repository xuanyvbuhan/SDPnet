"""Score predeclared corruptions and expert preference with frozen MSLCC weights."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from run_mslcc_experiments import (
    RELEASE, MSLCCSourceDataset, batches, coord_box, init_experts,
    init_routers, inputs, write_json,
)
from score_mslcc_target import TargetWindows, verify_queue
from summarize_mslcc_release import collect, read_json, sha256
from train_project2_mslcc import N_CLASSES, metrics_from_confusion


FRACTIONS = (0.10, 0.25, 0.50, 0.70, 0.90)
NOISE_LEVELS = (0.10, 0.20, 0.35, 0.55, 0.80)
CONDITIONS = {
    "clean": (0,),
    "optical_box": FRACTIONS,
    "sar_box": FRACTIONS,
    "dual_box": (0.05, 0.10, 0.15, 0.20, 0.25),
    "optical_band_drop": (1, 2, 3, 4),
    "sar_feature_noise": NOISE_LEVELS,
}
ROUTERS = ("learned_global", "learned_local")
METHODS = ("reference", "learned", "learned_mean", *ROUTERS)
REGIONS = ("all", "damaged", "undamaged")


def tile_seeds(tiles, city, purpose):
    for y, x in zip(tiles["y0"].tolist(), tiles["x0"].tolist(), strict=True):
        digest = hashlib.sha256(f"9303|{city}|{y}|{x}|{purpose}".encode()).digest()
        yield int.from_bytes(digest[:8], "big")


def corrupt(optical, sar, tiles, city, kind, level):
    height, width = optical.shape[-2:]
    if kind == "clean":
        return optical, sar, None
    if kind == "optical_band_drop":
        channels = optical.shape[1]
        selected = [np.random.default_rng(seed).permutation(channels)[:level]
                    for seed in tile_seeds(tiles, city, kind)]
        drop = np.zeros((len(optical), channels), dtype=bool)
        drop[np.arange(len(optical))[:, None], selected] = True
        return optical.masked_fill(torch.from_numpy(drop).to(optical.device)[:, :, None, None], 0.), sar, None
    if kind == "sar_feature_noise":
        noise = np.stack([np.random.default_rng(seed).standard_normal(sar.shape[1:], dtype=np.float32)
                          for seed in tile_seeds(tiles, city, kind)])
        return optical, sar + level * torch.from_numpy(noise).to(sar.device), None
    o_box = coord_box(tiles, city, height, width, level, "s2", optical.device) if kind != "sar_box" else None
    s_box = coord_box(tiles, city, height, width, level, "s1", sar.device) if kind != "optical_box" else None
    boxes = [box[:, 0] for box in (o_box, s_box) if box is not None]
    union = boxes[0] if len(boxes) == 1 else boxes[0] | boxes[1]
    if o_box is not None:
        optical = optical.masked_fill(o_box, 0.)
    if s_box is not None:
        sar = sar.masked_fill(s_box, 0.)
    return optical, sar, union


def make_totals():
    return {
        "matrices": np.zeros((len(METHODS), len(REGIONS), N_CLASSES, N_CLASSES), dtype=np.int64),
        "weight_sums": np.zeros((len(ROUTERS), len(REGIONS), 2), dtype=np.float64),
        "preference_hits": np.zeros((len(ROUTERS), len(REGIONS), 2), dtype=np.float64),
        "one_correct": np.zeros((len(REGIONS), 2), dtype=np.int64),
        "oracle": np.zeros(len(REGIONS), dtype=np.int64),
    }


def add(totals, pred, weights, target, mask):
    valid = (target >= 0) & (target < N_CLASSES)
    regions = (valid,) if mask is None else (valid, valid & mask, valid & ~mask)
    reference_correct = pred[0] == target
    robust_correct = pred[1] == target
    exclusive = (reference_correct & ~robust_correct, robust_correct & ~reference_correct)
    for i, region in enumerate(regions):
        label = target[region].astype(np.int64)
        for j, method in enumerate(pred):
            codes = label * N_CLASSES + method[region]
            totals["matrices"][j, i] += np.bincount(codes, minlength=N_CLASSES**2).reshape(N_CLASSES, N_CLASSES)
        totals["oracle"][i] += (region & (reference_correct | robust_correct)).sum()
        for j, only_right in enumerate(exclusive):
            selection = region & only_right
            totals["one_correct"][i, j] += selection.sum()
            trust = weights[:, selection] if j == 1 else 1. - weights[:, selection]
            totals["weight_sums"][:, i, j] += trust.sum(axis=1, dtype=np.float64)
            totals["preference_hits"][:, i, j] += (trust > .5).sum(axis=1) + .5 * (trust == .5).sum(axis=1)


def point_summary(totals):
    result = {}
    for i, region in enumerate(REGIONS):
        size = totals["matrices"][0, i].sum()
        if not size:
            continue
        counts = totals["one_correct"][i]
        preference = {}
        for j, name in enumerate(ROUTERS):
            by_expert = {}
            for k, key in enumerate(("reference_only_correct", "robust_only_correct")):
                count = int(counts[k])
                by_expert[key] = {
                    "pixels": count,
                    "weight": float(totals["weight_sums"][j, i, k] / count) if count else None,
                    "preference_accuracy": float(totals["preference_hits"][j, i, k] / count) if count else None,
                }
            preference[name] = {
                "by_correct_expert": by_expert,
                "balanced_preference_accuracy": float((totals["preference_hits"][j, i] / counts).mean())
                if np.all(counts) else None,
            }
        result[region] = {
            "oracle_oa": float(totals["oracle"][i] / size),
            "metrics": {method: metrics_from_confusion(totals["matrices"][j, i]) for j, method in enumerate(METHODS)},
            "routing": preference,
        }
    return result


@torch.inference_mode()
def score(experts, routers, dataset, city, device, batch_size, schedule):
    selected = (experts["reference"], experts["learned"])
    for model in (*selected, *routers.values()):
        model.eval()
    totals = {kind: {level: make_totals() for level in levels} for kind, levels in schedule.items()}
    for step, batch in enumerate(batches(dataset, batch_size, device), 1):
        optical, sar, _ = inputs(batch, device)
        target = batch["target"].numpy()
        for kind, levels in totals.items():
            for level, counters in levels.items():
                view_o, view_s, mask = corrupt(optical, sar, batch["tile"], city, kind, level)
                ref, rob = (model(view_o, view_s) for model in selected)
                p_ref, p_rob = ref[0].softmax(1), rob[0].softmax(1)
                outputs = [routers[name](ref, rob, view_o, view_s) for name in ROUTERS]
                pred = torch.stack([p.argmax(1) for p in (p_ref, p_rob, p_ref + p_rob,
                                                         *(row["prob"] for row in outputs))])
                weight = torch.stack([row["weights"][:, 1] for row in outputs])
                add(counters, pred.cpu().numpy(), weight.cpu().numpy(), target,
                    mask.cpu().numpy() if mask is not None else None)
        if step % 40 == 0 or step * batch_size >= len(dataset):
            print(f"{min(step * batch_size, len(dataset))}/{len(dataset)} windows", flush=True)
    return {kind: {str(level): point_summary(counters) for level, counters in levels.items()}
            for kind, levels in totals.items()}


def evaluate(folder, out, split, maximum, batch_size, target_data=None):
    config = read_json(folder / "config.json")
    info = read_json(folder / "training_summary.json")
    checkpoint = folder / "weights.pt"
    protocol_path = Path(config["protocol"])
    dependencies = {"model": RELEASE / "model.py", "protocol": protocol_path,
                    "loader": Path(__file__).with_name("train_project2_mslcc.py"),
                    "runner": Path(__file__).with_name("run_mslcc_experiments.py"),
                    "dataset_manifest": protocol_path.with_name("mslcc_dataset_manifest.json")}
    for name, path in dependencies.items():
        if sha256(path) != config[f"{name}_sha256"]:
            raise ValueError(f"Checksum mismatch for {path}")
    weight_hash = sha256(checkpoint)
    if weight_hash != info["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint checksum mismatch: {checkpoint}")
    if out.exists():
        raise FileExistsError(out)
    protocol = read_json(protocol_path)
    device = torch.device(config["device"])
    root = Path(config["root"])
    if split == "val":
        city = config["source_city"]
        dataset = MSLCCSourceDataset(root, protocol, "val", config["ratio"], config["seed"], max_tiles=maximum)
    else:
        city = config["target_city"]
        freeze = {row["dir"]: row for row in read_json(folder.parent / "pre_target_freeze.json")}
        sealed = freeze[folder.name]
        if (sealed["weights_sha256"] != weight_hash or sealed["config_sha256"] != sha256(folder / "config.json")
                or sealed["validation_sha256"] != sha256(folder / "score_val.json")):
            raise ValueError(f"Pre-target freeze checksum mismatch: {folder}")
        main_score = read_json(folder / "score_target.json")
        if main_score["checkpoint_sha256"] != weight_hash:
            raise ValueError("Main target score did not verify this checkpoint")
        dataset = target_data if target_data is not None else TargetWindows(root, protocol)
        if maximum is not None:
            dataset = torch.utils.data.Subset(dataset, range(min(maximum, len(dataset))))
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    experts = init_experts(config["seed"], device)
    for name in ("reference", "learned"):
        experts[name].load_state_dict(saved["experts"][name])
    available_routers = init_routers(config["seed"], device)
    routers = {name: available_routers[name] for name in ROUTERS}
    for name, router in routers.items():
        router.load_state_dict(saved["routers"][name])
    results = score(experts, routers, dataset, city, device, batch_size, CONDITIONS)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, {
        "checkpoint_sha256": weight_hash, "protocol_sha256": config["protocol_sha256"],
        "score_code_sha256": sha256(Path(__file__)), "run": str(folder), "split": split, "city": city,
        "seed": config["seed"], "label_ratio": config["ratio"], "tiles": len(dataset),
        "max_tiles_requested": maximum, "schedule": CONDITIONS,
        "notes": {
            "box_level": "Nominal fraction within each affected modality; dual modalities use separate boxes",
            "replacement": "Zero in the source-normalized feature space",
            "optical_band_drop": "Number of bands set to zero in each tile, nested within a hashed band order",
            "sar_feature_noise": "Additive Gaussian noise in normalized feature units",
            "noise_and_mask_seeding": "Experiment seed 9303 and physical tile coordinates with sensor or operation",
            "routing_score": "Equal weight to pixels where each expert alone is correct; ties count as half",
        },
        "scores": results,
    })


def score_queue(run, out, batch_size):
    queue, _ = verify_queue(run)
    _, _, pending = collect(run, "target")
    if pending:
        raise ValueError(f"Main target scores are missing for {pending}")
    protocol_path = Path(queue["protocol"])
    protocol = read_json(protocol_path)
    root = Path(queue["root"])
    for entry in read_json(protocol_path.with_name("mslcc_dataset_manifest.json"))["files"]:
        if protocol["target_city"].lower() in entry["relative_path"].lower():
            path = root / entry["relative_path"]
            if sha256(path) != entry["sha256"]:
                raise ValueError(f"Dataset file checksum mismatch: {path}")
    dataset = TargetWindows(root, protocol)
    for job in queue["jobs"]:
        folder = run / job["dir"]
        output = out / f"{job['dir']}.json"
        if output.exists():
            saved = read_json(output)
            if (saved["max_tiles_requested"] is not None or saved["split"] != "target"
                    or saved["score_code_sha256"] != sha256(Path(__file__))
                    or saved["checkpoint_sha256"] != sha256(folder / "weights.pt")):
                raise ValueError(f"Existing scores use a different setup: {output}")
            continue
        print(f"Scoring {queue['direction']} {job['dir']} on {len(dataset)} windows", flush=True)
        evaluate(folder, output, "target", None, batch_size, target_data=dataset)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--split", choices=("val", "target"), required=True)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--max-tiles", type=int)
    parser.add_argument("--queue", action="store_true", help="Score every sealed job in a target queue.")
    args = parser.parse_args()
    if args.batch_size <= 0 or (args.max_tiles is not None and args.max_tiles <= 0):
        parser.error("batch size and tile limit must be positive")
    if args.queue:
        if args.split != "target" or args.max_tiles is not None:
            parser.error("queue scoring requires a full target split")
        score_queue(args.folder, args.out, args.batch_size)
    else:
        evaluate(args.folder, args.out, args.split, args.max_tiles, args.batch_size)


if __name__ == "__main__":
    main()

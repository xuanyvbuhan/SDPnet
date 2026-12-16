"""Fit expert-switch utilities on sparse training labels and audit spatial transfer."""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch.utils.data import Subset

from audit_mslcc_router_errors import ROUTER_RUN
from audit_mslcc_router_threshold import (
    CLEAN_TOLERANCE, DEVICE, FOLDS, N_CLASSES, N_INTERVALS, THRESHOLDS, confusion,
    spatial_folds, switching_histogram,
)
from diagnose_mslcc_rectangle_routing import ARM, CONDITIONS
from run_mslcc_experiments import IGNORE_INDEX, LocalExpertRiskRouter, MSLCCSourceDataset, batches, inputs, write_json
from run_mslcc_wide_fixed import DIRECTIONS, RELEASE, init_experts
from score_mslcc_robustness import corrupt
from summarize_mslcc_release import describe, read_json, sha256
from summarize_project2_results import RECTANGLE, ROOT, require, verify_files
from train_project2_mslcc import metrics_from_confusion


METHODS = ("local_weight", "correctness_utility", "miou_utility")
FIT_TILES = 384
FIT_SEED = 43169
RIDGE = 30.0
PRIMARY = "optical_box_50"


@torch.inference_mode()
def observations(models, data, city):
    reference, robust, router = models
    for batch in batches(data, 16, DEVICE):
        optical, sar, labels = inputs(batch, DEVICE)
        valid = labels != IGNORE_INDEX
        truth = labels[valid].numpy()
        for case, kind, level in CONDITIONS:
            opt, radar, _ = corrupt(optical, sar, batch["tile"], city, kind, level)
            ref, rob = reference(opt, radar), robust(opt, radar)
            a, b = ref[0].argmax(1), rob[0].argmax(1)
            eligible = valid & (a != b)
            route = router(ref, rob, opt, radar)
            ref_p = route["ref_prob"].permute(0, 2, 3, 1)[eligible]
            rob_p = route["rob_prob"].permute(0, 2, 3, 1)[eligible]
            ref_top, rob_top = ref_p.topk(2).values, rob_p.topk(2).values
            features = torch.stack((
                route["weights"][:, 0][eligible],
                route["u_rob"][:, 0][eligible] - route["u_ref"][:, 0][eligible],
                (ref_top[:, 0] - ref_top[:, 1]) - (rob_top[:, 0] - rob_top[:, 1]),
                (ref_p - rob_p).abs().sum(1) * .5,
            ), dim=1).numpy()
            changed = tuple(field[eligible].numpy() for field in (labels, a, b))
            yield case, confusion(truth, b[valid].numpy()), changed, features


def design(features, center, scale):
    normalized = (features.astype(np.float64) - center) / scale
    return np.column_stack((np.ones(len(features)), normalized))


def predict(x, ref, rob, coefficients):
    return np.einsum("ni,nij->nj", x, coefficients[ref, rob])


def fit_utilities(models, data, city):
    matrices, truths, refs, robs, feature_batches = [], [], [], [], []
    for _, matrix, (truth, ref, rob), features in observations(models, data, city):
        matrices.append(matrix)
        truths.append(truth)
        refs.append(ref)
        robs.append(rob)
        feature_batches.append(features)
    matrix = np.sum(matrices, axis=0)
    truth, ref, rob, features = map(np.concatenate, (truths, refs, robs, feature_batches))
    require(len(features) > 0, "No expert disagreements on fitting labels")
    center, scale = features.mean(axis=0), features.std(axis=0).clip(.001)
    x = design(features, center, scale)

    tp = matrix.diagonal()
    union = (matrix.sum(0) + matrix.sum(1) - tp).clip(1)
    correct_value = matrix.sum() / (N_CLASSES * union)
    wrong_value = -correct_value * tp / union
    correct_ref, correct_rob = truth == ref, truth == rob
    gain = (np.where(correct_ref, correct_value[ref], wrong_value[ref])
            - np.where(correct_rob, correct_value[rob], wrong_value[rob]))
    y = np.column_stack((correct_ref.astype(float) - correct_rob, gain))
    prior = RIDGE * np.eye(x.shape[1])
    pooled = np.linalg.solve(x.T @ x + prior, x.T @ y)
    coefficients = np.broadcast_to(pooled, (N_CLASSES, N_CLASSES, *pooled.shape)).copy()
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            same_pair = (ref == i) & (rob == j)
            group = x[same_pair]
            coefficients[i, j] = np.linalg.solve(group.T @ group + prior, group.T @ y[same_pair] + prior @ pooled)

    scores = predict(x, ref, rob, coefficients)
    cutoffs = [THRESHOLDS[:-1]]
    for column in scores.T:
        positive = column[column > 0]
        cutoffs.append(np.r_[0., np.quantile(positive, np.arange(1, N_INTERVALS) / N_INTERVALS)]
                       if len(positive) else [float("inf")] * N_INTERVALS)
    return (center, scale, coefficients, np.asarray(cutoffs)), {
        "label_exposures": int(matrix.sum()), "disagreement_exposures": len(features),
        "robust_confusion": matrix.tolist(), "feature_center": center.tolist(), "feature_scale": scale.tolist(),
        "coefficients": coefficients.tolist(),
        "thresholds": {key: [float(v) if np.isfinite(v) else None for v in values]
                       for key, values in zip(METHODS, cutoffs, strict=True)},
    }


def evaluate(models, data, city, fit):
    center, scale, coefficients, cutoffs = fit
    totals = {case: np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64) for case, *_ in CONDITIONS}
    changes = {case: np.zeros((len(METHODS), 2, N_INTERVALS, N_CLASSES, N_CLASSES), dtype=np.int64)
               for case in totals}
    for case, matrix, (truth, ref, rob), features in observations(models, data, city):
        totals[case] += matrix
        estimated = predict(design(features, center, scale), ref, rob, coefficients)
        estimates = (features[:, 0], *estimated.T)
        for hist, limits, estimate in zip(changes[case], cutoffs, estimates, strict=True):
            buckets = np.searchsorted(limits, estimate, side="right") - 1
            keep = buckets >= 0
            for counts, predicted in zip(hist, (ref, rob), strict=True):
                counts += switching_histogram(truth[keep], predicted[keep], buckets[keep])

    result = {}
    for case, robust in totals.items():
        support = robust.sum(axis=1)
        result[case] = {"robust": metrics_from_confusion(robust), "candidates": {}}
        for method, (ref_hist, rob_hist) in zip(METHODS, changes[case], strict=True):
            require(np.array_equal(ref_hist.sum(axis=2), rob_hist.sum(axis=2)), "Switch support changed")
            delta = np.cumsum((ref_hist - rob_hist)[::-1], axis=0)[::-1]
            candidates = np.concatenate((robust + delta, robust[None]))
            require(np.all(candidates >= 0) and np.all(candidates.sum(axis=2) == support),
                    "Invalid switch confusion matrices")
            counts = np.r_[rob_hist.sum(axis=(1, 2))[::-1].cumsum()[::-1], 0]
            result[case]["candidates"][method] = [
                {**metrics_from_confusion(matrix), "switched_pixels": int(count)}
                for matrix, count in zip(candidates, counts, strict=True)
            ]
    return result


def summarize(records):
    def gain(row, fold, case, method, index):
        condition = row[fold][case]
        return condition["candidates"][method][index]["miou"] - condition["robust"]["miou"]

    result = {}
    for assessment, calibration in (FOLDS, FOLDS[::-1]):
        result[assessment] = {}
        for method in METHODS:
            feasible = [i for i in range(N_INTERVALS + 1)
                        if mean(gain(row, calibration, "clean", method, i) for row in records.values()) >= -CLEAN_TOLERANCE]
            selected = max(feasible, key=lambda i: (
                mean(gain(row, calibration, PRIMARY, method, i) for row in records.values()), i))
            result[assessment][method] = {
                "calibration_fold": calibration, "selected_index": selected,
                "paired_miou": {case: describe({seed: gain(row, assessment, case, method, selected)
                                                for seed, row in records.items()}) for case, *_ in CONDITIONS},
            }
    return result


def source_models(device, direction, job, original, original_hash, rectangle_index):
    name, seed = job["dir"], job["seed"]
    rectangle, routed = (folder / direction / name for folder in (RECTANGLE, ROUTER_RUN))
    verify_files(original, {"weights.pt": original_hash})
    verify_files(rectangle, {"source_freeze.json": rectangle_index[f"{direction}/{name}"]})
    robust_hash = read_json(rectangle / "source_freeze.json")["weights.pt"]
    verify_files(rectangle, {"weights.pt": robust_hash})
    seal = read_json(routed / "source_freeze.json")
    verify_files(routed, seal)
    config = read_json(routed / "config.json")
    require(config["seed"] == seed and config["checkpoint_sha256"] == {"reference": original_hash, "robust": robust_hash},
            "Frozen experts differ from router training")

    reference = init_experts(seed, device)[ARM].eval()
    reference.load_state_dict(torch.load(original / "weights.pt", map_location=device, weights_only=True)["experts"][ARM])
    robust = deepcopy(reference)
    robust.load_state_dict(torch.load(rectangle / "weights.pt", map_location=device, weights_only=True))
    router = LocalExpertRiskRouter(1., "local").eval()
    router.load_state_dict(torch.load(routed / "router_weights.pt", map_location=device, weights_only=True)["local"])
    return (reference, robust, router), {"reference": original_hash, "robust": robust_hash, "router": seal["router_weights.pt"]}


def run(args):
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=False)
    source_index = RECTANGLE / "pre_target_freeze.json"
    rectangle_index = read_json(source_index)
    code = Path(__file__).resolve().parent
    write_json(args.out / "plan.json", {
        "scope": "Exploratory source-only switch-utility experiment at 1% labels after earlier target scoring",
        "primary": "Paired full evaluated area mIoU versus the frozen robust rectangle expert, 50% optical mask",
        "directions": DIRECTIONS[:1] if args.smoke else DIRECTIONS, "seeds": [123] if args.smoke else [123, 456, 789],
        "fitting": "Same selected source training tiles and observable features for both utilities, sparse labels only",
        "features": ["frozen local weight", "entropy difference", "top-two margin difference", "total variation"],
        "conditioning": "Ordered predicted class pair, ridge shrinkage to a shared regression",
        "miou_population": "First-order confusion-matrix gain based on the balanced sparse fitting labels in both conditions",
        "validation": "Fit thresholds using dense labels from one source fold and score on the other, each city independently",
        "selection": "Maximize mean masked improvement subject to mean clean loss no greater than 0.005. Ties favor fewer switches.",
        "methods": METHODS, "conditions": CONDITIONS, "threshold_intervals": N_INTERVALS,
        "fit_tiles": 48 if args.smoke else FIT_TILES, "fit_seed_offset": FIT_SEED, "ridge": RIDGE,
        "device": str(DEVICE), "threads": args.threads, "torch": str(torch.__version__), "numpy": np.__version__,
        "sha256": {p.relative_to(ROOT).as_posix(): sha256(p) for p in (
            Path(__file__).resolve(), RELEASE / "model.py", source_index, ROUTER_RUN / "queue.json",
            *(code / name for name in ("audit_mslcc_router_threshold.py", "score_mslcc_robustness.py",
                                      "train_project2_mslcc.py", "run_mslcc_experiments.py")),
        )},
    })

    result = {}
    for direction in DIRECTIONS[:1] if args.smoke else DIRECTIONS:
        release = ROOT / "main_results" / f"released_{direction}_20261203"
        queue = read_json(release / "queue.json")
        raw, protocol_path = Path(queue["root"]), Path(queue["protocol"])
        verify_files(protocol_path.parent, {protocol_path.name: queue["protocol_sha256"]})
        protocol = read_json(protocol_path)
        city = protocol["source_city"]
        manifest = read_json(protocol_path.with_name("mslcc_dataset_manifest.json"))
        source_files = {r["relative_path"]: r["sha256"] for r in manifest["files"] if city in r["relative_path"].lower()}
        require(len(source_files) == 3, f"Expected three source TIFFs: {city}")
        verify_files(raw, source_files)
        seals = {entry["dir"]: entry["weights_sha256"] for entry in read_json(release / "pre_target_freeze.json")}
        jobs = [job for job in queue["jobs"] if float(job["ratio"]) == .01]
        records = {}
        for job in jobs[:1] if args.smoke else jobs:
            name, seed = job["dir"], job["seed"]
            models, hashes = source_models(DEVICE, direction, job, release / name, seals[name], rectangle_index)
            train = MSLCCSourceDataset(raw, protocol, "train", .01, seed)
            labelled = [i for i, tile_id in enumerate(train.tile_ids) if tile_id in train.selected_by_tile]
            selected = np.random.default_rng(FIT_SEED + seed).choice(labelled, 48 if args.smoke else FIT_TILES, replace=False)
            fit, fitting = fit_utilities(models, Subset(train, selected.tolist()), city)
            del train

            val = MSLCCSourceDataset(raw, protocol, "val", .01, seed)
            folds, buffer = spatial_folds(val, args.smoke)
            records[seed] = {fold: evaluate(models, Subset(val, ids), city, fit) for fold, ids in folds.items()}
            write_json(args.out / f"{direction}_{name}.json", {
                "city": city, "seed": seed, "training_tile_indices": selected.tolist(), "fitting": fitting,
                "validation_tile_indices": folds, "buffer_column": buffer, "scores": records[seed],
                "checkpoint_sha256": hashes, "protocol_sha256": queue["protocol_sha256"],
            })
            print(f"Scored {city} seed {seed}: {len(selected)} fit / {sum(map(len, folds.values()))} validation tiles", flush=True)
        result[city] = summarize(records)
        write_json(args.out / "summary.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())

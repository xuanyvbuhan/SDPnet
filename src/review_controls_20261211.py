"""Audit fixed-weight inference controls without target-based model selection."""

from __future__ import annotations

import gc
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

import numpy as np
import torch

import refine_mslcc_miou_20261210 as refinement
import tune_mslcc_cross_city as tune


OUT = refinement.PROJECT / "main_results/review_controls_20261211"
METRICS = refinement.METRICS


def objective(folds):
    rows = list(folds.values())
    return (
        mean(row["optical_box_50"]["miou"] for row in rows),
        mean((row["optical_box_50"]["oa"] + row["optical_box_50"]["aa"]) / 2 for row in rows),
        mean(row["clean"]["miou"] for row in rows),
    )


def freeze():
    OUT.mkdir(parents=True, exist_ok=True)
    selections = {}
    for direction in tune.DIRECTIONS:
        for seed in tune.SEEDS:
            key = f"{direction}/1p0_s{seed}"
            folder = refinement.OUT / key
            tune.verify_files(folder, tune.read_json(folder / "source_freeze.json"))
            grid = tune.read_json(folder / "source_validation.json")["grid"]
            candidates = [name for name in grid if name.startswith("single/")]
            policy = max(candidates, key=lambda name: objective(grid[name]))
            current = tune.read_json(folder / "selection.json")
            selections[key] = {
                "single_policy": policy,
                "single_objective": objective(grid[policy]),
                "current_policy": current["policy"],
                "prior_counts": current["prior_counts"],
                "source_selection_sha256": tune.sha256(folder / "source_freeze.json"),
                "weights_sha256": current["robust_sha256"],
            }
    plan = {
        "date": "2026-12-11",
        "scope": "Retrospective matched inference ablation on previously examined MSLCC targets",
        "selection": "Best robust-only gamma using archived source folds and the current three-part mIoU objective",
        "controls": ["robust single with source-selected gamma", "robust single gamma zero", "current selected pipeline replay"],
        "training_updates": 0,
        "metrics": "Pooled integer confusion counts, same support and masks as the archived targets",
        "script_sha256": tune.sha256(Path(__file__)),
        "selections": selections,
    }
    path = OUT / "pre_target_freeze.json"
    if path.exists():
        assert tune.read_json(path) == plan
    else:
        refinement.atomic_json(path, plan)
    return plan


def describe(values):
    return {"mean": mean(values), "sample_sd": stdev(values), "per_seed": values}


def main():
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    plan = freeze()
    results = {}
    for direction in tune.DIRECTIONS:
        raw, protocol, _ = tune.find_source(direction, False)
        dataset = tune.TargetWindows(raw, protocol)
        for seed in tune.SEEDS:
            key = f"{direction}/1p0_s{seed}"
            chosen = plan["selections"][key]
            path = OUT / f"{direction}_s{seed}.json"
            if path.exists():
                record = tune.read_json(path)
                assert record["plan_sha256"] == tune.sha256(OUT / "pre_target_freeze.json")
                results[key] = record
                continue
            robust, reference, router = refinement.models(key, seed)
            mapping = {
                "single_calibrated": chosen["single_policy"],
                "single_uncalibrated": "single/0",
                "current": chosen["current_policy"],
            }
            specs = tuple(dict.fromkeys((name.split("/")[0], float(name.split("/")[1]))
                                        for name in mapping.values()))
            started = perf_counter()
            counts = tune.score_predictions(robust, dataset, dataset.city, specs, reference, router,
                                             np.asarray(chosen["prior_counts"]))
            scores = {}
            old = tune.read_json(refinement.OUT / key / "score_target.json")
            for label, policy in mapping.items():
                spec = policy.split("/")[0], float(policy.split("/")[1])
                scores[label] = {}
                for case in tune.CASES:
                    parts = counts[case][spec]
                    matrices = {"all": parts.sum(0)}
                    if case == "optical_box_50":
                        matrices.update(damaged=parts[1], undamaged=parts[0])
                    scores[label][case] = {}
                    for region, matrix in matrices.items():
                        expected = np.asarray(old["scores"][case][region]["confusion_matrix"])
                        assert np.array_equal(matrix.sum(1), expected.sum(1)), "Target support changed"
                        if label == "current":
                            assert np.array_equal(matrix, expected), "Headline replay differs"
                        scores[label][case][region] = dict(tune.metrics(matrix), confusion_matrix=matrix.tolist())
            record = {
                "plan_sha256": tune.sha256(OUT / "pre_target_freeze.json"),
                "policies": mapping,
                "weights_sha256": chosen["weights_sha256"],
                "tiles": len(dataset),
                "seconds": perf_counter() - started,
                "parameters_per_expert": sum(parameter.numel() for parameter in robust.parameters()),
                "headline_confusion_replay_exact": True,
                "scores": scores,
            }
            refinement.atomic_json(path, record)
            results[key] = record
            print("SCORED", key, mapping, {label: scores[label]["optical_box_50"]["all"]["miou"]
                                           for label in mapping}, flush=True)
            del robust, reference, router
            gc.collect()
            torch.cuda.empty_cache()
    summary = {}
    for direction in tune.DIRECTIONS:
        rows = [results[f"{direction}/1p0_s{seed}"] for seed in tune.SEEDS]
        summary[direction] = {}
        for case in tune.CASES:
            regions = ("all",) if case == "clean" else ("all", "damaged", "undamaged")
            summary[direction][case] = {}
            for region in regions:
                summary[direction][case][region] = {
                    label: {metric: describe([row["scores"][label][case][region][metric] for row in rows])
                            for metric in METRICS}
                    for label in ("single_calibrated", "single_uncalibrated", "current")
                }
                for label, left, right in (
                    ("current_minus_single", "current", "single_calibrated"),
                    ("single_calibration_effect", "single_calibrated", "single_uncalibrated"),
                ):
                    summary[direction][case][region][label] = {
                        metric: describe([row["scores"][left][case][region][metric]
                                          - row["scores"][right][case][region][metric] for row in rows])
                        for metric in METRICS
                    }
    refinement.atomic_json(OUT / "summary.json", summary)
    print("COMPLETE", OUT, flush=True)


if __name__ == "__main__":
    main()

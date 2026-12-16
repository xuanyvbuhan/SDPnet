"""Select inference calibration by source mIoU before a retrospective target test."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import Subset

import tune_mslcc_cross_city as tuned


PROJECT = Path(__file__).resolve().parents[1]
BASE = PROJECT / "main_results/mslcc_cross_city_tune_20261206"
OUT = PROJECT / "main_results/mslcc_miou_refine_20261210"
METHODS = ("single", "average", "local", "fitted_risk")
GAMMAS = (0., .15, .30, .45, .60)
METRICS = ("oa", "aa", "miou")
SPECS = tuple((method, gamma) for method in METHODS for gamma in GAMMAS)


def atomic_json(path, value):
    pending = path.with_suffix(".pending.json")
    tuned.write_json(pending, value)
    pending.replace(path)


def record_plan():
    OUT.mkdir(parents=True, exist_ok=True)
    plan = {
        "created": "2026-12-10",
        "experiment": "source-validation mIoU inference-calibration refinement",
        "backbone": "Existing December 6 SegFormer-B2 reference and robust checkpoints",
        "directions": list(tuned.DIRECTIONS), "seeds": list(tuned.SEEDS),
        "methods": list(METHODS), "prior_exponents": list(GAMMAS),
        "selection": "Maximum mean optical_box_50 whole-grid mIoU across the two buffered source folds. Source occluded mean OA-AA, then clean mIoU break ties. Earliest candidate wins exact ties.",
        "prior": "Opposite source fold for cross-fitted validation. Pooled two source folds for deployment. Floor 0.015.",
        "budget": "20 inference candidates per source run, no additional optimizer updates",
        "freezing": "Seal all six source selections before target scoring. Score one selected candidate per run.",
        "scope": "Retrospective MSLCC development prompted by previously observed target results. Target labels are excluded from the candidate selection function.",
        "comparison": "Report OA, AA, mIoU together, all three seeds, clean and optical_box_50 conditions.",
        "source_freeze_sha256": tuned.sha256(BASE / tuned.FREEZE),
        "script_sha256": tuned.sha256(Path(__file__)),
        "torch": str(torch.__version__),
    }
    path = OUT / "plan.json"
    if path.exists():
        assert tuned.read_json(path) == plan, "The refinement plan changed"
    else:
        atomic_json(path, plan)
    return plan


def models(key, seed):
    folder = BASE / "segformer" / key
    old_seals = tuned.read_json(BASE / tuned.FREEZE)["seals"]
    tuned.verify_files(folder, {"source_freeze.json": old_seals[key]})
    tuned.verify_files(folder, tuned.read_json(folder / "source_freeze.json"))
    robust, reference, _, _ = tuned.initialize_pair("segformer", key, seed)
    robust.load_state_dict(torch.load(folder / "weights.pt", map_location=tuned.DEVICE, weights_only=True))
    robust.eval()
    router = tuned.FittedRisk(tuned.read_json(folder / "risk.json")).to(tuned.DEVICE)
    return robust, reference, router


def source_run(direction, seed):
    key = f"{direction}/1p0_s{seed}"
    folder = OUT / key
    ready = folder / "source_freeze.json"
    if ready.exists():
        tuned.verify_files(folder, tuned.read_json(ready))
        return tuned.read_json(folder / "selection.json")
    folder.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    raw, protocol, protocol_hash = tuned.find_source(direction, False)
    validation = tuned.MSLCCSourceDataset(raw, protocol, "val", tuned.RATE, seed)
    folds, buffer = tuned.spatial_folds(validation, False)
    priors = {name: tuned.fold_prior(validation, ids) for name, ids in folds.items()}
    old = tuned.read_json(BASE / "segformer" / key / "policy_validation.json")
    assert folds == old["fold_windows"]
    assert {name: value.tolist() for name, value in priors.items()} == old["fold_class_counts"]
    robust, reference, router = models(key, seed)
    by_fold = {}
    for name, ids in folds.items():
        opposite = sum(value for side, value in priors.items() if side != name)
        counts = tuned.score_predictions(robust, Subset(validation, ids), validation.city,
                                         SPECS, reference, router, opposite)
        by_fold[name] = {
            tuned.policy_key(*spec): {
                case: dict(tuned.metrics(counts[case][spec].sum(0)),
                           confusion_matrix=counts[case][spec].sum(0).tolist())
                for case in tuned.CASES
            } for spec in SPECS
        }
    grid = {tuned.policy_key(*spec): {name: values[tuned.policy_key(*spec)] for name, values in by_fold.items()}
            for spec in SPECS}
    # Replaying the overlapping candidates verifies the normalization, views, weights and precision.
    replay_errors = []
    for name, values in grid.items():
        if name not in old["grid"]:
            continue
        for fold, cases in values.items():
            for case, entry in cases.items():
                for metric in METRICS:
                    replay_errors.append(abs(entry[metric] - old["grid"][name][fold][case][metric]))
    assert max(replay_errors) < 1e-7, max(replay_errors)

    def objective(spec):
        rows = grid[tuned.policy_key(*spec)].values()
        return (mean(row["optical_box_50"]["miou"] for row in rows),
                mean(.5 * (row["optical_box_50"]["oa"] + row["optical_box_50"]["aa"]) for row in rows),
                mean(row["clean"]["miou"] for row in rows))

    chosen = max(SPECS, key=objective)
    selection = {
        "method": chosen[0], "gamma": chosen[1], "policy": tuned.policy_key(*chosen),
        "source_objective": list(objective(chosen)),
        "prior_counts": sum(priors.values()).tolist(),
        "old_policy": tuned.read_json(BASE / "segformer" / key / "selection.json")["policy"],
        "protocol_sha256": protocol_hash,
        "robust_weights": str(BASE / "segformer" / key / "weights.pt"),
        "robust_sha256": tuned.sha256(BASE / "segformer" / key / "weights.pt"),
        "reference_sha256": tuned.read_json(BASE / "segformer" / key / "config.json")["reference_sha256"],
        "max_source_replay_error": max(replay_errors), "seconds": perf_counter() - started,
    }
    atomic_json(folder / "source_validation.json", {"folds": folds, "buffer": buffer, "grid": grid})
    atomic_json(folder / "selection.json", selection)
    atomic_json(ready, {name: tuned.sha256(folder / name) for name in ("source_validation.json", "selection.json")})
    print("SOURCE", key, selection["policy"], selection["source_objective"], flush=True)
    del robust, reference, router, validation
    gc.collect()
    torch.cuda.empty_cache()
    return selection


def source():
    selections = {}
    for direction in tuned.DIRECTIONS:
        for seed in tuned.SEEDS:
            key = f"{direction}/1p0_s{seed}"
            source_run(direction, seed)
            selections[key] = tuned.sha256(OUT / key / "source_freeze.json")
    atomic_json(OUT / tuned.FREEZE, {"plan_sha256": tuned.sha256(OUT / "plan.json"), "selections": selections})


def target():
    freeze = tuned.read_json(OUT / tuned.FREEZE)
    assert freeze["plan_sha256"] == tuned.sha256(OUT / "plan.json")
    records = {}
    for direction in tuned.DIRECTIONS:
        raw, protocol, _ = tuned.find_source(direction, False)
        dataset = tuned.TargetWindows(raw, protocol)
        for seed in tuned.SEEDS:
            key = f"{direction}/1p0_s{seed}"
            folder = OUT / key
            tuned.verify_files(folder, {"source_freeze.json": freeze["selections"][key]})
            tuned.verify_files(folder, tuned.read_json(folder / "source_freeze.json"))
            selected = tuned.read_json(folder / "selection.json")
            assert tuned.sha256(Path(selected["robust_weights"])) == selected["robust_sha256"]
            path = folder / "score_target.json"
            if path.exists():
                tuned.verify_files(folder, tuned.read_json(folder / "target_freeze.json"))
                record = tuned.read_json(path)
            else:
                robust, reference, router = models(key, seed)
                spec = selected["method"], selected["gamma"]
                counts = tuned.score_predictions(robust, dataset, dataset.city, (spec,),
                                                 reference, router, np.asarray(selected["prior_counts"]))
                original = tuned.read_json(BASE / "segformer" / key / "score_target.json")
                scores = {}
                for case in tuned.CASES:
                    parts = counts[case][spec]
                    matrices = {"all": parts.sum(0)}
                    if case == "optical_box_50":
                        matrices.update(damaged=parts[1], undamaged=parts[0])
                    scores[case] = {}
                    for region, matrix in matrices.items():
                        prior = original["scores"][original["policy"]][case][region]["confusion_matrix"]
                        assert matrix.sum(1).tolist() == list(map(sum, prior))
                        scores[case][region] = dict(tuned.metrics(matrix), confusion_matrix=matrix.tolist())
                record = dict(policy=selected["policy"], city=dataset.city, tiles=len(dataset), scores=scores,
                              source_freeze_sha256=freeze["selections"][key],
                              plan_sha256=freeze["plan_sha256"], weights_sha256=selected["robust_sha256"])
                atomic_json(path, record)
                atomic_json(folder / "target_freeze.json", {path.name: tuned.sha256(path)})
                del robust, reference, router
                gc.collect()
                torch.cuda.empty_cache()
            assert record["policy"] == selected["policy"]
            records[key] = record
            print("TARGET", key, record["policy"], {m: record["scores"]["optical_box_50"]["all"][m] for m in METRICS}, flush=True)
    summary = {}
    for direction in tuned.DIRECTIONS:
        summary[direction] = {}
        for case in tuned.CASES:
            rows = {str(seed): records[f"{direction}/1p0_s{seed}"]["scores"][case]["all"] for seed in tuned.SEEDS}
            summary[direction][case] = {
                "per_seed": rows,
                "mean": {m: mean(row[m] for row in rows.values()) for m in METRICS},
                "sample_sd": {m: stdev(row[m] for row in rows.values()) for m in METRICS},
            }
    atomic_json(OUT / "summary.json", summary)
    print("COMPLETE", json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("source", "target"), required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    record_plan()
    source() if args.stage == "source" else target()


if __name__ == "__main__":
    main()

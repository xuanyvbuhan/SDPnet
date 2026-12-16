"""Replay source-selected switches on both previously scored MSLCC target cities."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import Subset

from audit_spatial_uncertainty import paired_interval
from run_mslcc_experiments import write_json
from run_mslcc_wide_fixed import verify_queue
from score_mslcc_target import TargetWindows
from summarize_mslcc_release import describe, read_json, sha256
from summarize_project2_results import RECTANGLE, ROOT, require, verify_files
from sweep_mslcc_source_routing import (
    ARMS, CASES, DEVICE, DIRECTIONS, EVIDENCE, FOLDS, QUANTILES, REGIONS, UTILITIES,
    collect, design, load_experts, load_routers, predict, regions, switches,
)
from train_project2_mslcc import metrics_from_confusion


PRIMARY = "selected_correctness"
BLOCK = 768
METRICS = ("oa", "macro_f1", "miou")


def policies(selection):
    result = {f"selected_{utility}": rule for utility, rule in selection.items()}
    for name, features, ridge in (("legacy", "legacy", 30.), ("class_pair", "class_pair", 3.),
                                  ("confidence", "confidence", 3.), ("without_local_weight", "quality_without_local_weight", 3.)):
        result[f"{name}_correctness"] = {"features": features, "ridge": ridge, "utility": "correctness",
                                         "positive_quantile": 0., "never_switch": False}
    return result


def policy_models(saved, rules):
    indexed = {(row["features"], row["ridge"]): row for row in saved["models"]}
    result = {}
    for name, rule in rules.items():
        fit = indexed[rule["features"], rule["ridge"]]
        utility = UTILITIES.index(rule["utility"])
        cutoff = float("inf") if rule["never_switch"] else fit["thresholds"][utility][QUANTILES.index(rule["positive_quantile"])]
        result[name] = (EVIDENCE[rule["features"]], np.asarray(fit["center"]), np.asarray(fit["scale"]),
                        np.asarray(fit["coefficients"])[..., utility:utility + 1], cutoff)
    return result


def frozen_input(source, out, limit, threads):
    source_plan = read_json(source / "plan.json")
    require(source_plan["rates"] == [.01, .005] and not source_plan["smoke"], "Expected the complete source sweep")
    verify_files(ROOT, source_plan["sha256"])
    source_summary = read_json(source / "summary.json")
    selections = [source_summary[fold]["selected"] for fold in FOLDS]
    require(all(selection == selections[0] for selection in selections), "Source folds selected different rules")
    rules = policies(selections[0])
    sealed = {"scope": "Retrospective target replay. Model fitting and policy selection used source data only.",
              "primary": ["optical_box_50", "all", f"{PRIMARY}_minus_robust"], "spatial_block_pixels": BLOCK,
              "source": str(source.resolve()), "source_summary_sha256": sha256(source / "summary.json"),
              "source_plan_sha256": sha256(source / "plan.json"), "script_sha256": sha256(Path(__file__)),
              "conditions": [list(case) for case in CASES], "rules": rules, "jobs": {},
              "threads": threads, "torch": str(torch.__version__), "device": str(DEVICE), "tile_limit": limit}
    suites = {}
    rectangle_seal = read_json(RECTANGLE / "pre_target_freeze.json")
    for direction in DIRECTIONS[:1] if limit else DIRECTIONS:
        release = ROOT / "main_results" / f"released_{direction}_20261203"
        queue, seals = verify_queue(release)
        protocol_path = Path(queue["protocol"])
        protocol = read_json(protocol_path)
        data_root = Path(queue["root"])
        city = protocol["target_city"]
        target_data = {row["relative_path"]: row["sha256"] for row in read_json(
            protocol_path.with_name("mslcc_dataset_manifest.json"))["files"] if city in row["relative_path"].lower()}
        require(len(target_data) == 3, f"Incomplete target file list for {city}")
        verify_files(data_root, target_data)
        jobs = queue["jobs"][:1] if limit else queue["jobs"]
        for job in jobs:
            label = job["dir"]
            folder = source / direction / label
            verify_files(folder, read_json(folder / "score_freeze.json"))
            cache = read_json(folder / "cache_index.json")
            reference, robust, hashes = load_experts(direction, job, release, seals[label], rectangle_seal, DEVICE)
            local, global_gate, router_hash = load_routers(folder, direction, job, hashes,
                                                          (reference, robust, release), data_root, protocol, False)
            config = read_json(release / label / "config.json")
            require(cache["checkpoints_sha256"] == {**hashes, "router": router_hash}
                    and cache["protocol_sha256"] == queue["protocol_sha256"]
                    and cache["mask_sha256"] == config["label_summary"]["mask_sha256"]
                    and cache["seed"] == job["seed"] and cache["ratio"] == float(job["ratio"]),
                    f"Source router fitting inputs differ: {direction}/{label}")
            key = f"{direction}/{label}"
            sealed["jobs"][key] = {**cache["checkpoints_sha256"], "protocol": queue["protocol_sha256"],
                                   "mask": cache["mask_sha256"], "target_data": target_data,
                                   "fit": sha256(folder / "fit.json")}
            suites.setdefault(direction, (data_root, protocol, {}))[2][label] = (
                job, (reference, robust, local, global_gate), policy_models(read_json(folder / "fit.json"), rules))
    plan_path = out / "plan.json"
    if plan_path.exists():
        require(read_json(plan_path) == sealed, "Saved target replay differs")
    else:
        write_json(plan_path, sealed)
    return sealed, suites, tuple(rules)


def block_scores(data, indices, models, fits, city, staging):
    collect(Subset(data, indices), city, models, staging)
    with np.load(staging, allow_pickle=False) as cached:
        control = cached["matrix"]
        output = []
        for i, (condition, *_) in enumerate(CASES):
            labels = cached[f"{condition}_labels"]
            values = cached[f"{condition}_evidence"]
            _, ref, rob, _ = labels.T
            baseline = control[i, ARMS.index("robust")]
            selected = []
            for columns, center, scale, coefficients, cutoff in fits.values():
                x = design(values[:, columns], center, scale)
                estimates = predict(x, ref, rob, coefficients)[:, 0]
                selected.append(switches(labels, estimates, [cutoff], baseline)[0])
            matrix = np.concatenate((control[i], selected), axis=0)
            require((matrix.sum(-1) == baseline.sum(-1)).all(), "Target method pixel supports differ")
            output.append(np.stack([regions(row) for row in matrix]))
    return np.stack(output)


def aggregate(blocks, names):
    result = {}
    for i, (case, *_) in enumerate(CASES):
        result[case] = {}
        for j, region in enumerate(REGIONS[:1] if i == 0 else REGIONS):
            per_seed = {seed: {name: metrics_from_confusion(blocks[seed][i, k, j].sum(axis=0))
                               for k, name in enumerate(names)} for seed in sorted(blocks)}
            scores = {name: {metric: describe({seed: row[name][metric] for seed, row in per_seed.items()})
                             for metric in METRICS} for name in names}
            delta = {name: describe({seed: row[name]["miou"] - row["robust"]["miou"]
                                     for seed, row in per_seed.items()}) for name in names}
            result[case][region] = {"metrics": scores, "miou_delta_vs_robust": delta, "per_seed": per_seed}
            if len(blocks) == 3:
                pair = ((PRIMARY, "robust"), ("selected_miou", PRIMARY), ("local", "robust"),
                        (PRIMARY, "legacy_correctness"), (PRIMARY, "confidence_correctness"),
                        (PRIMARY, "optical_availability"))
                result[case][region]["spatial_intervals"] = paired_interval(
                    np.stack([blocks[seed][i, :, j] for seed in sorted(blocks)]), names, pair)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=args.resume)
    limit = 12 if args.smoke else None
    sealed, suites, alternatives = frozen_input(args.source, args.out, limit, args.threads)
    names = (*ARMS, *alternatives)
    result, output_seals = {}, {}
    for direction, (root, protocol, jobs) in suites.items():
        data = TargetWindows(root, protocol)
        coords = [(tile["y0"], tile["x0"]) for tile in data.tiles[:limit]]
        require((np.asarray(coords) % protocol["tile"] == 0).all(), "Tiles cross spatial block edges")
        groups = {}
        for index, (y, x) in enumerate(coords):
            groups.setdefault((y // BLOCK, x // BLOCK), []).append(index)
        rows = {}
        for label, (job, models, fitted) in jobs.items():
            key = f"{direction}/{label}"
            file = args.out / f"{direction}_{label}.json"
            if file.exists():
                record = read_json(file)
                require(record["job"] == sealed["jobs"][key] and record["blocks"] == [list(block) for block in groups],
                        f"Stored replay uses different inputs: {key}")
                block_counts = np.asarray(record["counts"], dtype=np.int64)
            else:
                with TemporaryDirectory(dir=args.out) as temp:
                    staging = Path(temp) / "batch_evidence.npz"
                    scored = []
                    for ids in groups.values():
                        scored.append(block_scores(data, ids, models, fitted, protocol["target_city"], staging))
                    block_counts = np.stack(scored, axis=3)
                if not limit:
                    published = read_json(RECTANGLE / direction / label / "score_target.json")["scores"]
                    for i, (condition, *_) in enumerate(CASES):
                        for j, region in enumerate(REGIONS[:1] if i == 0 else REGIONS):
                            actual = block_counts[i, ARMS.index("robust"), j].sum(axis=(0, 2))
                            expected = np.asarray(published[condition]["rectangle_only"][region]["confusion_matrix"]).sum(1)
                            require(np.array_equal(actual, expected), f"Prior target support differs: {key}/{condition}/{region}")
                temp_file = file.with_suffix(".working")
                write_json(temp_file, {"job": sealed["jobs"][key], "blocks": list(groups), "counts": block_counts.tolist()})
                temp_file.replace(file)
            rate = label.split("_")[0]
            rows.setdefault(rate, {})[job["seed"]] = block_counts
            output_seals[file.name] = sha256(file)
            print(f"Scored {key}: {len(coords)} windows in {len(groups)} blocks", flush=True)
        result[direction] = {rate: aggregate(blocks, names) for rate, blocks in rows.items()}
    write_json(args.out / "summary.json", result)
    for name in ("plan.json", "summary.json"):
        output_seals[name] = sha256(args.out / name)
    write_json(args.out / "score_freeze.json", output_seals)


if __name__ == "__main__":
    main()

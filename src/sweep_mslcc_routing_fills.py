"""Tune routing under two optical fills, with source-city spatial cross-validation."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset

from run_mslcc_experiments import MSLCCSourceDataset, batches, inputs, write_json
from run_mslcc_wide_fixed import verify_queue
from score_mslcc_robustness import corrupt
from summarize_mslcc_release import describe, read_json, sha256
from summarize_project2_results import RECTANGLE, ROOT, require, verify_files
from sweep_mslcc_source_routing import (
    ARMS, CLEAN_LIMIT, DEVICE, DIRECTIONS, EVIDENCE, FOLDS, IGNORE_INDEX,
    N_CLASSES, QUANTILES, SEEDS, STRENGTHS, archive, bincount, design,
    fit_coefficients, load_experts, load_routers, mious, predict, spatial_stats, switches,
)


HISTORICAL = ROOT / "dev_selection" / "mslcc_route_grid_20261204"
CASES = ("clean", "zero", "observed_mean")
HISTORICAL_CASES = {"clean": "clean", "zero": "optical_box_50"}
MIXES = {"zero": (1, 1, 0), "observed_mean": (1, 0, 1), "both": (2, 1, 1)}
VARIANTS = tuple(product(MIXES, EVIDENCE, STRENGTHS))
THRESHOLDS = (*QUANTILES, None)
LEGACY = (VARIANTS.index(("zero", "all", 3.)), 0)
CONFIDENCE = (VARIANTS.index(("zero", "confidence", 3.)), 0)


@torch.inference_mode()
def collect_observed(data, city, experts, router, cache):
    reference, robust = experts
    matrix = np.zeros((2, N_CLASSES, N_CLASSES), dtype=np.int64)
    records, features = [], []
    for batch in batches(data, 16, DEVICE):
        optical, sar, target = inputs(batch, DEVICE)
        masked, radar, damage = corrupt(optical, sar, batch["tile"], city, "optical_box", .5)
        area = damage[:, None]
        observed = (~area).sum(dim=(-2, -1), keepdim=True)
        require(bool((observed > 0).all()), "Optical fill must use available pixels")
        means = masked.sum(dim=(-2, -1), keepdim=True) / observed
        filled = torch.where(area, means, optical)
        ref, rob = reference(filled, radar), robust(filled, radar)
        route = router(ref, rob, filled, radar)
        pred_ref, pred_rob = ref[0].argmax(1), rob[0].argmax(1)
        valid = target != IGNORE_INDEX
        matrix += bincount(target[valid].numpy(), pred_rob[valid].numpy(), damage[valid].numpy())
        eligible = valid & (pred_ref != pred_rob)
        pr = route["ref_prob"].permute(0, 2, 3, 1)[eligible]
        pb = route["rob_prob"].permute(0, 2, 3, 1)[eligible]
        tr, tb = pr.topk(2).values, pb.topk(2).values
        opt_std, opt_zero, _ = spatial_stats(filled)
        sar_std, sar_zero, _ = spatial_stats(radar)
        features.append(torch.column_stack((
            route["weights"][:, 0][eligible], (route["u_rob"] - route["u_ref"])[:, 0][eligible],
            tr[:, 0] - tr[:, 1] - tb[:, 0] + tb[:, 1], (pr - pb).abs().sum(1) * .5,
            opt_std[eligible], sar_std[eligible], opt_zero[eligible], sar_zero[eligible],
        )).numpy())
        records.append(torch.column_stack([field[eligible].to(torch.uint8)
                                           for field in (target, pred_ref, pred_rob, damage)]).numpy())
    archive(cache, matrix=matrix, labels=np.concatenate(records), evidence=np.concatenate(features))


def load_cases(previous, new, split):
    with np.load(previous / f"{split}.npz", allow_pickle=False) as cached:
        result = {case: (cached[f"{key}_labels"], cached[f"{key}_evidence"],
                         cached["matrix"][i, ARMS.index("robust")])
                  for i, (case, key) in enumerate(HISTORICAL_CASES.items())}
    with np.load(new / f"{split}_observed.npz", allow_pickle=False) as cached:
        result["observed_mean"] = tuple(cached[field] for field in ("labels", "evidence", "matrix"))
    require(np.array_equal(result["zero"][2].sum(-1), result["observed_mean"][2].sum(-1)),
            f"Optical fills score different pixels in {split}")
    return result


def fit_models(train, path, historical_fit):
    results = []
    for mixture, evidence, ridge in VARIANTS:
        weights = MIXES[mixture]
        repeated = [row for count, row in zip(weights, train.values(), strict=True) for _ in range(count)]
        labels = np.concatenate([row[0] for row in repeated])
        values = np.concatenate([row[1] for row in repeated])
        baseline = np.sum([row[2] for row in repeated], axis=(0, 1))
        fit = fit_coefficients(labels, values, baseline, EVIDENCE[evidence], ridge * weights[0])
        results.append(fit)
    original = next(row for row in read_json(historical_fit)["models"]
                    if (row["features"], row["ridge"]) == ("all", 3.))
    restored = results[LEGACY[0]]
    require(np.allclose(restored["coefficients"], original["coefficients"], atol=1e-12, rtol=0),
            "Could not reproduce the existing zero-fill fit")
    write_json(path, [{"mixture": mix, "evidence": evidence, "ridge": ridge, **fit}
                      for (mix, evidence, ridge), fit in zip(VARIANTS, results, strict=True)])
    return results


def score_grid(cases, fits):
    output = []
    for labels, evidence, baseline in cases.values():
        _, ref, rob, _ = labels.T
        scored = []
        for (_, subset, _), fit in zip(VARIANTS, fits, strict=True):
            columns = EVIDENCE[subset]
            center, scale = np.asarray(fit["center"]), np.asarray(fit["scale"])
            coefficients = np.asarray(fit["coefficients"])
            estimates = np.empty(len(labels), dtype=np.float64)
            for start in range(0, len(labels), 131_072):
                part = slice(start, start + 131_072)
                x = design(evidence[part][:, columns], center, scale)
                estimates[part] = predict(x, ref[part], rob[part], coefficients)[:, 0]
            scored.append(switches(labels, estimates, fit["thresholds"][0], baseline))
        output.append(scored)
    return np.asarray(output)


def select(calibration):
    eligible = [(v, t) for v, t in product(range(len(VARIANTS)), range(len(THRESHOLDS)))
                if np.all(calibration[:, 0, v, t] >= -CLEAN_LIMIT)]
    def rank(choice):
        variant, threshold = choice
        fill_gains = calibration[:, 1:, variant, threshold].mean(0)
        return fill_gains.min(), fill_gains.mean(), threshold, -len(EVIDENCE[VARIANTS[variant][1]]), -variant

    return max(eligible, key=rank)


def record(choice, assessed):
    v, t = choice
    mixture, evidence, ridge = VARIANTS[v]
    return {"mixture": mixture, "evidence": evidence, "ridge": ridge, "positive_quantile": THRESHOLDS[t],
            "gain_vs_robust": {
                case: describe({seed: float(values[i, v, t]) for seed, values in assessed.items()})
                for i, case in enumerate(CASES)
            }}


def summarize(grids):
    gains = {}
    for fold, jobs in grids.items():
        gains[fold] = {}
        for seed, counts in jobs.items():
            miou = mious(counts.sum(-3))
            gains[fold][seed] = miou - miou[:, :, -1][:, :, None]
    mean = {fold: np.mean(list(rows.values()), axis=0) for fold, rows in gains.items()}
    report = {"crossfit": {}}
    for assessment, calibration in (FOLDS, FOLDS[::-1]):
        choice = select(mean[calibration][None])
        report["crossfit"][assessment] = {
            "calibration": calibration, "selected": record(choice, gains[assessment]),
            "original": record(LEGACY, gains[assessment]), "confidence": record(CONFIDENCE, gains[assessment]),
        }
    joint = select(np.stack([mean[fold] for fold in FOLDS]))
    report["joint_source_choice"] = {fold: record(joint, gains[fold]) for fold in FOLDS}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--threads", type=int, default=12)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    source_plan_path = HISTORICAL / "plan.json"
    source_plan = read_json(source_plan_path)
    verify_files(ROOT, source_plan["sha256"])
    plan = {"purpose": "Retrospective source-only development with frozen MSLCC experts and soft router",
            "label_rate": .01, "seeds": list(SEEDS), "cases": list(CASES), "variants": [list(v) for v in VARIANTS],
            "fill": "50% paired optical rectangle. Mean uses per-band unmasked pixels in the same window.",
            "mixes_clean_zero_mean": {name: list(weights) for name, weights in MIXES.items()},
            "ridge_scale": "Multiply by the repetition of clean records",
            "utility": "difference in correctness", "threshold_quantiles": list(THRESHOLDS),
            "selection": "Maximize worse fill's mean mIoU gain, then mean over fills. "
                         "Require mean clean loss at most 0.5 points on each calibration fold. "
                         "Tie breaks favor fewer switches, fewer features, and grid order.",
            "threads": args.threads, "torch": str(torch.__version__), "numpy": np.__version__,
            "source_grid_plan_sha256": sha256(source_plan_path), "script_sha256": sha256(Path(__file__))}
    plan_path = args.out / "plan.json"
    if plan_path.exists():
        require(read_json(plan_path) == plan, "Saved two-fill sweep plan differs")
    else:
        write_json(plan_path, plan)
    rectangle_index = read_json(RECTANGLE / "pre_target_freeze.json")
    summaries, manifest = {}, {"plan.json": sha256(plan_path)}
    for direction in DIRECTIONS:
        release = ROOT / "main_results" / f"released_{direction}_20261203"
        queue, seals = verify_queue(release)
        raw, protocol_file = Path(queue["root"]), Path(queue["protocol"])
        protocol = read_json(protocol_file)
        city = protocol["source_city"]
        datasets = read_json(protocol_file.with_name("mslcc_dataset_manifest.json"))
        source_files = {row["relative_path"]: row["sha256"] for row in datasets["files"]
                        if city in row["relative_path"].lower()}
        require(len(source_files) == 3, f"Incomplete source files for {city}")
        verify_files(raw, source_files)
        grids = {fold: {} for fold in FOLDS}
        for job in (job for job in queue["jobs"] if float(job["ratio"]) == .01):
            seed, name = job["seed"], job["dir"]
            previous = HISTORICAL / direction / name
            new = args.out / direction / name
            new.mkdir(parents=True, exist_ok=True)
            for filename in ("cache_freeze.json", "score_freeze.json"):
                verify_files(previous, read_json(previous / filename))
            split = read_json(previous / "cache_index.json")
            input_hashes = {"historical_cache_sha256": sha256(previous / "cache_freeze.json"),
                            "historical_grid_sha256": sha256(previous / "score_freeze.json"),
                            "source_tiff_sha256": source_files}
            seal = new / "freeze.json"
            if seal.exists():
                saved = read_json(seal)
                require(saved["inputs"] == input_hashes, f"Input cache changed for {direction}/{name}")
                verify_files(new, saved["outputs"])
            else:
                reference, robust, hashes = load_experts(direction, job, release, seals[name], rectangle_index, DEVICE)
                local, _, router_hash = load_routers(previous, direction, job, hashes,
                                                    (reference, robust, release), raw, protocol, False)
                require(split["checkpoints_sha256"] == {**hashes, "router": router_hash}
                        and split["protocol_sha256"] == queue["protocol_sha256"]
                        and split["mask_sha256"] == read_json(release / name / "config.json")["label_summary"]["mask_sha256"]
                        and split["seed"] == seed and split["ratio"] == .01, "Historical source inputs differ")
                train = MSLCCSourceDataset(raw, protocol, "train", .01, seed)
                valid = MSLCCSourceDataset(raw, protocol, "val", .01, seed)
                indices = {"train": split["training_indices"], **split["validation_indices"]}
                for part, ids in indices.items():
                    path = new / f"{part}_observed.npz"
                    print(f"{direction}/{name} {part}: scoring mean fill on {len(ids)} source windows", flush=True)
                    collect_observed(Subset(train if part == "train" else valid, ids), city,
                                     (reference, robust), local, path)
                del train, valid
                fits = fit_models(load_cases(previous, new, "train"), new / "fit.json", previous / "fit.json")
                for fold in FOLDS:
                    counts = score_grid(load_cases(previous, new, fold), fits)
                    with np.load(previous / f"{fold}_scores.npz", allow_pickle=False) as original:
                        original_fit = list(product(EVIDENCE, STRENGTHS)).index(("all", 3.))
                        require(np.array_equal(counts[:2, LEGACY[0]], original["candidates"][:, original_fit, 0]),
                                f"Existing zero-fill validation grid differs: {direction}/{name}/{fold}")
                    archive(new / f"{fold}_grid.npz", counts=counts)
                outputs = ["fit.json", *(f"{part}_observed.npz" for part in indices),
                           *(f"{fold}_grid.npz" for fold in FOLDS)]
                write_json(seal, {"inputs": input_hashes, "outputs": {file: sha256(new / file) for file in outputs}})
            for fold in FOLDS:
                with np.load(new / f"{fold}_grid.npz", allow_pickle=False) as cached:
                    grids[fold][seed] = cached["counts"]
            manifest[seal.relative_to(args.out).as_posix()] = sha256(seal)
            print(f"{direction}/{name}: verified {len(VARIANTS) * len(THRESHOLDS)} policies", flush=True)
        require(all(tuple(sorted(rows)) == SEEDS for rows in grids.values()), "Expected three paired seeds")
        summaries[direction] = summarize(grids)
    write_json(args.out / "summary.json", summaries)
    manifest["summary.json"] = sha256(args.out / "summary.json")
    write_json(args.out / "freeze.json", manifest)


if __name__ == "__main__":
    main()

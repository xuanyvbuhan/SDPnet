"""Pair learned and fixed-endpoint MSLCC experts with the same sparse pixel-risk rule."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset

from audit_spatial_uncertainty import paired_interval
from replay_mslcc_area_target import BLOCK, CASES, LEARNED, TWO_FILLS
from run_mslcc_experiments import LocalExpertRiskRouter, MSLCCSourceDataset, batches, init_experts, inputs, write_json
from score_mslcc_robustness import corrupt
from score_mslcc_target import TargetWindows
from summarize_mslcc_release import describe, read_json, sha256
from summarize_project2_results import ROOT, require, verify_files
from sweep_mslcc_routing_fills import HISTORICAL
from sweep_mslcc_source_routing import (
    DIRECTIONS, IGNORE_INDEX, N_CLASSES, REGIONS, SEEDS, archive, bincount,
    design, fit_coefficients, predict, spatial_stats,
)
from train_project2_mslcc import metrics_from_confusion
from verify_project2_followups import AREA


AREA_TARGET = ROOT / "ablations" / "mslcc_area_target_20261204"
ROBUST_STATES = ("endpoint", LEARNED)
PREDICTORS = ("single", "average", "global", "confidence", "local")
METHODS = ("reference", *(f"{state}_{method}" for state in ROBUST_STATES for method in PREDICTORS))
COLUMNS = {"confidence": (0, 1, 2), "local": tuple(range(7))}
PAIRS = tuple((f"{state}_local", f"{state}_{base}")
              for state in ROBUST_STATES for base in PREDICTORS if base != "local")
PAIRS += ((f"{LEARNED}_local", "endpoint_local"), (f"{LEARNED}_local", "endpoint_single"),
          (f"{LEARNED}_single", "endpoint_single"))


def scenes(raw, optical, sar, city):
    zero, _, affected = corrupt(optical, sar, raw["tile"], city, "optical_box", .5)
    mask = affected[:, None]
    observed = zero.sum(dim=(-2, -1), keepdim=True) / (~mask).sum(dim=(-2, -1), keepdim=True)
    return ((optical, torch.zeros_like(affected)), (zero, affected), (torch.where(mask, observed, optical), affected))


def quality(image):
    variation, zero, _ = spatial_stats(image)
    return variation, zero


def evidence(log_ref, log_rob, optical_quality, radar_quality, pixels):
    entropy_ref, margin_ref = LocalExpertRiskRouter._uncertainty(log_ref)
    entropy_rob, margin_rob = LocalExpertRiskRouter._uncertainty(log_rob)
    disagreement = (log_ref.exp() - log_rob.exp()).abs().sum(1) * .5
    os, oz = optical_quality
    ss, sz = radar_quality
    fields = (entropy_rob[:, 0] - entropy_ref[:, 0], margin_ref[:, 0] - margin_rob[:, 0],
              disagreement, os, ss, oz, sz)
    return torch.column_stack([field[pixels] for field in fields]).cpu().numpy()


def apply_fit(values, ref, rob, fit, columns):
    x = design(values[:, columns], np.asarray(fit["center"]), np.asarray(fit["scale"]))
    return predict(x, ref, rob, np.asarray(fit["coefficients"]))[:, 0]


def models(seed, source, metadata, device):
    nets = {}
    for arm in ("clean", *ROBUST_STATES):
        folder = source / arm
        verify_files(folder, {"seal.json": metadata["source_arm_seals"][arm]})
        seal = read_json(folder / "seal.json")
        verify_files(folder, seal)
        config = read_json(folder / "config.json")
        require(config["label_hash"] == metadata["mask_sha256"]
                and config["protocol_sha256"] == metadata["protocol_sha256"], f"Wrong source run: {folder}")
        model = init_experts(seed, device)["wide_dual_stream"].eval()
        model.load_state_dict(torch.load(folder / "weights.pt", map_location=device, weights_only=True))
        nets[arm] = model
    return nets


@torch.inference_mode()
def fit(data, nets, batch_size, device, city):
    detected = {state: [[], []] for state in ROBUST_STATES}
    confusion = {state: np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64) for state in ROBUST_STATES}
    n_unique = 0
    for batch in batches(data, batch_size, device):
        optical, sar, target = inputs(batch, device)
        valid = target != IGNORE_INDEX
        truth = target[valid].cpu().numpy()
        n_unique += len(truth)
        sar_q = quality(sar)
        for i, (view, masked) in enumerate(scenes(batch, optical, sar, city)):
            opt_q = quality(view)
            logits = nets["clean"](view, sar)[0]
            ref, log_ref = logits.argmax(1), logits.float().log_softmax(1)
            for state in ROBUST_STATES:
                logits = nets[state](view, sar)[0]
                rob, log_rob = logits.argmax(1), logits.float().log_softmax(1)
                pixels = valid & (ref != rob)
                labels = torch.column_stack([field[pixels] for field in (target, ref, rob)]).cpu().numpy()
                values = evidence(log_ref, log_rob, opt_q, sar_q, pixels)
                for _ in range(2 if i == 0 else 1):
                    detected[state][0].append(labels)
                    detected[state][1].append(values)
                    confusion[state] += bincount(truth, rob[valid].cpu().numpy(), masked[valid].cpu().numpy()).sum(0)
    policies = {}
    for state in ROBUST_STATES:
        labels, values = (np.concatenate(part) for part in detected[state])
        require(len(labels) > 0 and confusion[state].sum() == 4 * n_unique,
                f"Invalid labels for {state}")
        policies[state] = {name: fit_coefficients(labels, values, confusion[state], columns, 60.)
                           for name, columns in COLUMNS.items()}
    return {"unique_source_labels": n_unique, "policies": policies}


@torch.inference_mode()
def score_block(data, ids, nets, fitted, batch_size, device):
    counts = np.zeros((len(CASES), len(METHODS), len(REGIONS), N_CLASSES, N_CLASSES), dtype=np.int64)
    for batch in batches(Subset(data, ids), batch_size, device):
        optical, sar, target = inputs(batch, device)
        valid = (target != IGNORE_INDEX).cpu().numpy()
        truth = target.cpu().numpy()[valid]
        sar_q = quality(sar)
        for i, (view, damage) in enumerate(scenes(batch, optical, sar, data.city)):
            opt_q = quality(view)
            affected = damage.cpu().numpy()[valid]
            logits = nets["clean"](view, sar)[0]
            ref, log_ref = logits.argmax(1), logits.float().log_softmax(1)
            prediction_ref = ref.cpu().numpy()
            predictions = [prediction_ref]
            for state in ROBUST_STATES:
                logits = nets[state](view, sar)[0]
                rob, log_rob = logits.argmax(1), logits.float().log_softmax(1)
                prediction_rob = rob.cpu().numpy()
                pixels = ref != rob
                disagree = pixels.cpu().numpy()
                # The global control averages the full local score over disagreements in the input window.
                tile = np.nonzero(disagree)[0]
                values = evidence(log_ref, log_rob, opt_q, sar_q, pixels)
                alternate, fallback = prediction_ref[disagree], prediction_rob[disagree]
                local_score = apply_fit(values, alternate, fallback, fitted[state]["local"], COLUMNS["local"])
                simple_score = apply_fit(values, alternate, fallback, fitted[state]["confidence"],
                                         COLUMNS["confidence"])
                totals = np.bincount(tile, weights=local_score, minlength=len(view))
                average = (log_ref.exp() + log_rob.exp()).argmax(1).cpu().numpy()
                predictions.extend((prediction_rob, average))
                for choose in (totals[tile] > 0., simple_score > 0., local_score > 0.):
                    switched = prediction_rob.copy()
                    switched[disagree] = np.where(choose, alternate, fallback)
                    predictions.append(switched)
            for j, predicted in enumerate(predictions):
                matrix = bincount(truth, predicted[valid], affected)
                counts[i, j, 0] += matrix.sum(axis=0)
                counts[i, j, 1] += matrix[1]
                counts[i, j, 2] += matrix[0]
    return counts


def summary(raw):
    cases = {}
    for i, case in enumerate(CASES):
        cases[case] = {}
        for j, region in enumerate(REGIONS[:1] if i == 0 else REGIONS):
            group = np.stack([raw[seed][i, :, j] for seed in SEEDS])
            per_seed = {str(seed): {name: metrics_from_confusion(group[k, m].sum(axis=0))
                                   for m, name in enumerate(METHODS)} for k, seed in enumerate(SEEDS)}
            cases[case][region] = {
                "per_seed": per_seed,
                "metrics": {name: {metric: describe({seed: row[name][metric] for seed, row in per_seed.items()})
                                   for metric in ("oa", "macro_f1", "miou")} for name in METHODS},
                "spatial_intervals": paired_interval(group, METHODS, PAIRS),
            }
    return json.loads(json.dumps(cases, allow_nan=False))


def run(out, args):
    area_plan_path = AREA_TARGET / "plan.json"
    verify_files(AREA_TARGET, {"plan.json": read_json(AREA_TARGET / "freeze.json")["plan.json"]})
    area_plan = read_json(area_plan_path)
    batch_size = area_plan["batch"]
    plan = {
        "scope": "Retrospective factorial area state and routing, 1% sparse training labels",
        "primary": ["zero", "all", f"{LEARNED}_local_minus_{LEARNED}_single"],
        "experts": list(ROBUST_STATES), "methods": list(METHODS), "conditions": list(CASES),
        "contrasts": [list(pair) for pair in PAIRS], "batch_size": batch_size,
        "fitting": "Use only the prior 384-window sample of the sparse training mask. "
                   "Equal total weight for clean and corrupted views. Ridge 30 (60 with the repeated clean view). "
                   "Adopt the reference on a disagreement only if estimated correctness gain is strictly positive.",
        "test": "Always use the actual received input for both experts. No corruption mask is available to the router.",
        "block": BLOCK, "source_anchoring_plan": sha256(area_plan_path), "device": args.device,
        "threads": args.threads, "torch": str(torch.__version__), "entry_sha256": sha256(Path(__file__)),
    }
    plan_path = out / "plan.json"
    if plan_path.exists():
        require(read_json(plan_path) == plan, "Saved joint protocol differs")
    else:
        require(args.stage == "fit", "Run fitting before target scoring")
        write_json(plan_path, plan)
    files, totals = {"plan.json": sha256(plan_path)}, {}
    device = torch.device(args.device)
    if args.stage != "fit":
        verify_files(out, read_json(out / "source_freeze.json"))
        verify_files(AREA_TARGET, read_json(AREA_TARGET / "freeze.json"))
        verify_files(TWO_FILLS, read_json(TWO_FILLS / "freeze.json"))
        files["source_freeze.json"] = sha256(out / "source_freeze.json")
    for direction in DIRECTIONS:
        release = ROOT / "main_results" / f"released_{direction}_20261203"
        queue = read_json(release / "queue.json")
        protocol_path, root = Path(queue["protocol"]), Path(queue["root"])
        protocol = read_json(protocol_path)
        source_city = protocol["source_city"]
        if args.stage == "fit":
            metadata = read_json(AREA / direction / "1p0_s123" / "clean" / "config.json")
            verify_files(root, metadata["data_hashes"])
        else:
            verify_files(root, area_plan["jobs"][f"{direction}/1p0_s123"]["target_files_sha256"])
            data = TargetWindows(root, protocol)
            groups = {}
            for i, tile in enumerate(data.tiles):
                groups.setdefault((tile["y0"] // BLOCK, tile["x0"] // BLOCK), []).append(i)
        raw = {}
        for seed in SEEDS:
            key = f"{direction}/1p0_s{seed}"
            spec = area_plan["jobs"][key]
            require(spec["protocol_sha256"] == sha256(protocol_path), f"Wrong spatial protocol: {key}")
            folder, source, previous = out / key, AREA / key, HISTORICAL / key
            folder.mkdir(parents=True, exist_ok=True)
            fit_file = folder / "fit.json"
            if args.stage == "fit":
                verify_files(previous, {"cache_index.json": read_json(previous / "cache_freeze.json")["cache_index.json"]})
                source_cache = read_json(previous / "cache_index.json")
                require(source_cache["mask_sha256"] == spec["mask_sha256"], f"Sparse source mask changed: {key}")
                anchor = TWO_FILLS / key
                cache_seal = read_json(anchor / "freeze.json")
                require(cache_seal["inputs"]["mask_sha256"] == spec["mask_sha256"], f"Mask disagreement: {key}")
                seal = folder / "fit_freeze.json"
                if seal.exists():
                    verify_files(folder, read_json(seal))
                    require(read_json(fit_file)["source_cache_sha256"] == sha256(previous / "cache_index.json"),
                            f"Source cache differs: {key}")
                else:
                    train = MSLCCSourceDataset(root, protocol, "train", .01, seed)
                    result = fit(Subset(train, source_cache["training_indices"]),
                                 models(seed, source, spec, device), batch_size, device, source_city)
                    write_json(fit_file, {**result, "source_cache_sha256": sha256(previous / "cache_index.json")})
                    write_json(seal, {"fit.json": sha256(fit_file)})
                    del train
                files[f"{key}/fit_freeze.json"] = sha256(seal)
                print(f"{key}: fitted from {read_json(fit_file)['unique_source_labels']} existing sparse labels", flush=True)
                continue
            anchor = AREA_TARGET / key
            expected = read_json(anchor / "freeze.json")
            require(expected["inputs"]["coords"] == [list(point) for point in groups], f"Spatial blocks differ: {key}")
            verify_files(anchor, expected["outputs"])
            fit_seal = read_json(folder / "fit_freeze.json")
            verify_files(folder, fit_seal)
            seal = folder / "target_freeze.json"
            meta = {"fit_sha256": fit_seal["fit.json"], "area_target_sha256": sha256(anchor / "freeze.json")}
            if seal.exists():
                record = read_json(seal)
                require(record["inputs"] == meta, f"Saved joint fit differs: {key}")
                verify_files(folder, record["outputs"])
            else:
                require(args.stage == "target", f"Unscored joint arm: {key}")
                nets = models(seed, source, spec, device)
                fitted = read_json(fit_file)["policies"]
                print(f"{key}: scoring {len(data)} target windows for both expert pairs", flush=True)
                blocks = [score_block(data, ids, nets, fitted, batch_size, device) for ids in groups.values()]
                archive(folder / "counts.npz", counts=np.stack(blocks, axis=3))
                write_json(seal, {"inputs": meta, "outputs": {"counts.npz": sha256(folder / "counts.npz")}})
            with np.load(folder / "counts.npz", allow_pickle=False) as payload:
                raw[seed] = counts = payload["counts"]
            with np.load(anchor / "counts.npz", allow_pickle=False) as payload:
                previous_counts = payload["counts"]
            old = [area_plan["methods"].index(name) for name in ("clean", *ROBUST_STATES)]
            new = [METHODS.index(name) for name in ("reference", *(f"{arm}_single" for arm in ROBUST_STATES))]
            require(np.array_equal(counts[:, new], previous_counts[:, old])
                    and np.issubdtype(counts.dtype, np.integer) and (counts >= 0).all()
                    and (counts.sum(-1) == counts[:, :1].sum(-1)).all()
                    and np.array_equal(counts[:, :, 0], counts[:, :, 1] + counts[:, :, 2]),
                    f"Expert-only confusion matrices or pixel supports changed: {key}")
            files[f"{key}/target_freeze.json"] = sha256(seal)
            print(f"{key}: reference and single-expert scores exactly match the area replay", flush=True)
        if args.stage != "fit":
            totals[direction] = summary(raw)
            del data
    if args.stage == "fit":
        write_json(out / "source_freeze.json", files)
        return
    saved = out / "summary.json"
    if args.stage == "target":
        write_json(saved, totals)
    else:
        require(read_json(saved) == totals, "Joint summaries do not recalculate")
    files["summary.json"] = sha256(saved)
    if args.stage == "target":
        write_json(out / "target_freeze.json", files)
    else:
        require(read_json(out / "target_freeze.json") == files, "Joint replay digests differ")
        print("Verified six joint evaluations, paired contrasts, and all metrics.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--stage", choices=("fit", "target", "verify"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    run(args.out, args)


if __name__ == "__main__":
    main()

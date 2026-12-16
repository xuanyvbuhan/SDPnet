"""Reuse frozen same-pair predictions for source-city routing selection."""

from __future__ import annotations

import argparse
from copy import deepcopy
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Subset

from audit_mslcc_router_errors import ROUTER_RUN
from audit_mslcc_router_threshold import FOLDS, spatial_folds
from audit_mslcc_switch_utility import FIT_SEED, FIT_TILES, design, predict
from diagnose_mslcc_rectangle_routing import ARM
from run_mslcc_experiments import (
    IGNORE_INDEX, N_CLASSES, RECIPE, RELEASE, LocalExpertRiskRouter,
    MSLCCSourceDataset, batches, init_experts, inputs, write_json,
)
from run_mslcc_rectangle_routers import ROUTING, fit as fit_routers
from run_mslcc_wide_fixed import DIRECTIONS, verify_queue
from score_mslcc_robustness import corrupt
from summarize_mslcc_release import describe, read_json, sha256
from summarize_project2_results import RECTANGLE, ROOT, require, sum_column, verify_files
from train_project2_mslcc import metrics_from_confusion, set_seed


CASES = (("clean", "clean", 0.), ("optical_box_50", "optical_box", .5))
PRIMARY = 1
ARMS = ("reference", "robust", "equal", "global", "local", "optical_availability", "oracle")
REGIONS = ("all", "damaged", "undamaged")
FEATURES = ("local_reference_weight", "entropy_difference", "margin_difference", "total_variation",
            "optical_local_std", "sar_local_std", "optical_local_zero_fraction", "sar_local_zero_fraction")
EVIDENCE = {"class_pair": (), "confidence": (1, 2, 3), "legacy": (0, 1, 2, 3),
            "quality_without_local_weight": (1, 2, 3, 4, 5, 6, 7), "all": tuple(range(len(FEATURES)))}
STRENGTHS = (3., 30., 300.)
QUANTILES = (0., .50, .75, .90, .95, .99)
UTILITIES = ("correctness", "miou")
CLEAN_LIMIT = .005
SEEDS = (123, 456, 789)
DEVICE = torch.device("cpu")


def archive(path, **arrays):
    temporary = path.with_suffix(".working")
    with temporary.open("wb") as stream:
        np.savez(stream, **arrays)
    temporary.replace(path)


def regions(matrix):
    return np.stack((matrix.sum(axis=0), matrix[1], matrix[0]), axis=0)


def bincount(labels, predictions, damaged):
    cells = N_CLASSES * N_CLASSES
    indices = damaged.astype(np.int64) * cells + labels.astype(np.int64) * N_CLASSES + predictions
    return np.bincount(indices, minlength=2 * cells).reshape(2, N_CLASSES, N_CLASSES)


def spatial_stats(image):
    mean = F.avg_pool2d(image, 5, stride=1, padding=2, count_include_pad=False)
    square = F.avg_pool2d(image.square(), 5, stride=1, padding=2, count_include_pad=False)
    spread = (square - mean.square()).clamp_min(0.).sqrt().mean(1).log1p()
    zero = (image == 0).all(1, keepdim=True)
    local_zero = F.avg_pool2d(zero.float(), 5, stride=1, padding=2, count_include_pad=False)[:, 0]
    return spread, local_zero, zero[:, 0]


@torch.inference_mode()
def collect(data, city, models, path, training=False):
    reference, robust, local, global_gate = models
    matrices = np.zeros((len(CASES), len(ARMS), 2, N_CLASSES, N_CLASSES), np.int64)
    records = {name: [] for name, *_ in CASES}
    features = {name: [] for name, *_ in CASES}
    for batch in batches(data, 16, DEVICE):
        optical, sar, target = inputs(batch, DEVICE)
        valid = target != IGNORE_INDEX
        labels = target[valid].numpy()
        for i, (name, kind, area) in enumerate(CASES):
            opt, radar, damage = corrupt(optical, sar, batch["tile"], city, kind, area)
            damage = torch.zeros_like(valid) if damage is None else damage
            ref, rob = reference(opt, radar), robust(opt, radar)
            pred_ref, pred_rob = ref[0].argmax(1), rob[0].argmax(1)
            route = local(ref, rob, opt, radar)
            opt_spread, opt_missing, opt_zero = spatial_stats(opt)
            sar_spread, sar_missing, _ = spatial_stats(radar)
            predictions = (pred_ref, pred_rob)
            if not training:
                predictions += (
                    (route["ref_prob"] + route["rob_prob"]).argmax(1),
                    global_gate(ref, rob, opt, radar)["prob"].argmax(1),
                    route["prob"].argmax(1),
                    torch.where(opt_zero, pred_rob, pred_ref),
                    torch.where(pred_ref == target, pred_ref, pred_rob),
                )
            damaged = damage[valid].numpy()
            for j, pred in enumerate(predictions):
                matrices[i, j] += bincount(labels, pred[valid].numpy(), damaged)

            eligible = valid & (pred_ref != pred_rob)
            pr = route["ref_prob"].permute(0, 2, 3, 1)[eligible]
            pb = route["rob_prob"].permute(0, 2, 3, 1)[eligible]
            tr, tb = pr.topk(2).values, pb.topk(2).values
            features[name].append(torch.column_stack((
                route["weights"][:, 0][eligible], (route["u_rob"] - route["u_ref"])[:, 0][eligible],
                tr[:, 0] - tr[:, 1] - tb[:, 0] + tb[:, 1], (pr - pb).abs().sum(1) * .5,
                opt_spread[eligible], sar_spread[eligible], opt_missing[eligible], sar_missing[eligible],
            )).numpy())
            records[name].append(torch.column_stack(tuple(
                field[eligible].to(torch.uint8) for field in (target, pred_ref, pred_rob, damage)
            )).numpy())
    arrays = {"matrix": matrices}
    for name, *_ in CASES:
        arrays[f"{name}_labels"] = np.concatenate(records[name])
        arrays[f"{name}_evidence"] = np.concatenate(features[name])
    archive(path, **arrays)


def load_experts(direction, job, release, seal, rectangle_index, device):
    name, seed = job["dir"], job["seed"]
    rect = RECTANGLE / direction / name
    verify_files(release / name, {"weights.pt": seal["weights_sha256"]})
    verify_files(rect, {"source_freeze.json": rectangle_index[f"{direction}/{name}"]})
    robust_hash = read_json(rect / "source_freeze.json")["weights.pt"]
    verify_files(rect, {"weights.pt": robust_hash})
    reference = init_experts(seed, device)[ARM].eval().requires_grad_(False)
    robust = deepcopy(reference)
    reference.load_state_dict(torch.load(release / name / "weights.pt", map_location=device,
                                         weights_only=True)["experts"][ARM])
    robust.load_state_dict(torch.load(rect / "weights.pt", map_location=device, weights_only=True))
    return reference, robust, {"reference": seal["weights_sha256"], "robust": robust_hash}


def load_routers(folder, direction, job, hashes, release, root, protocol, smoke):
    name, seed, rate = job["dir"], job["seed"], float(job["ratio"])
    if rate == .01:
        router_source = ROUTER_RUN / direction / name
        seal = read_json(router_source / "source_freeze.json")
        verify_files(router_source, seal)
        cfg = read_json(router_source / "config.json")
        require(cfg["checkpoint_sha256"] == hashes, "Imported router expert pair differs")
    else:
        router_source = folder / "router_fit"
        if not (router_source / "source_freeze.json").exists():
            require(torch.cuda.is_available(), "Same-pair 0.5% soft routers require the training device")
            if router_source.exists():
                suffix = 1 + len(list(folder.glob("router_interrupted_*")))
                router_source.rename(folder / f"router_interrupted_{suffix}")
            router_source.mkdir()
            device = torch.device("cuda")
            reference, robust = release[0].to(device), release[1].to(device)
            set_seed(seed + 1)
            template = LocalExpertRiskRouter(1., "local").to(device)
            routers = {arm: deepcopy(template) for arm in ROUTING}
            routers["global"].routing = "global"
            data = MSLCCSourceDataset(root, protocol, "train", rate, seed)
            labelled = [i for i, tile in enumerate(data.tile_ids) if tile in data.selected_by_tile]
            steps = 4 if smoke else read_json(release[2] / name / "config.json")["router_steps"]
            write_json(router_source / "config.json", {"checkpoint_sha256": hashes, "steps": steps,
                       "seed": seed, "ratio": rate, "batch": RECIPE["batch_size"], "device": str(device)})
            fit_routers(routers, reference, robust, Subset(data, labelled), steps, device, seed,
                        router_source / "train.csv")
            require(sum_column(router_source / "train.csv", "labelled_pixels", steps) > 0, "No router labels")
            torch.save({arm: model.state_dict() for arm, model in routers.items()}, router_source / "router_weights.pt")
            write_json(router_source / "source_freeze.json", {
                file: sha256(router_source / file) for file in ("config.json", "train.csv", "router_weights.pt")
            })
            reference.to(DEVICE)
            robust.to(DEVICE)
        seal = read_json(router_source / "source_freeze.json")
        verify_files(router_source, seal)
        require(read_json(router_source / "config.json")["checkpoint_sha256"] == hashes, "New router pair differs")
    state = torch.load(router_source / "router_weights.pt", map_location=DEVICE, weights_only=True)
    routers = tuple(LocalExpertRiskRouter(1., arm).eval() for arm in ("local", "global"))
    for router in routers:
        router.load_state_dict(state[router.routing])
    return (*routers, seal["router_weights.pt"])


def fit_coefficients(labels, evidence, robust, columns, ridge):
    truth, ref, rob = labels[:, :3].T
    selected = evidence[:, columns]
    center, scale = selected.mean(0), selected.std(0).clip(.001)
    x = design(selected, center, scale)
    tp = robust.diagonal()
    union = (robust.sum(0) + robust.sum(1) - tp).clip(1)
    correct = robust.sum() / (N_CLASSES * union)
    wrong = -correct * tp / union
    exact = (truth == ref).astype(np.float64) - (truth == rob)
    utility = np.where(truth == ref, correct[ref], wrong[ref]) - np.where(truth == rob, correct[rob], wrong[rob])
    targets = np.column_stack((exact, utility))
    prior = ridge * np.eye(x.shape[1])
    pooled = np.linalg.solve(x.T @ x + prior, x.T @ targets)
    coefficients = np.empty((N_CLASSES, N_CLASSES, *pooled.shape))
    for i, j in product(range(N_CLASSES), repeat=2):
        same = (ref == i) & (rob == j)
        group = x[same]
        coefficients[i, j] = np.linalg.solve(group.T @ group + prior, group.T @ targets[same] + prior @ pooled)
    estimates = predict(x, ref, rob, coefficients)
    thresholds = []
    for values in estimates.T:
        positive = values[values > 0]
        thresholds.append([0., *np.quantile(positive, QUANTILES[1:])] if len(positive) else [0.] * len(QUANTILES))
    return {"center": center.tolist(), "scale": scale.tolist(), "coefficients": coefficients.tolist(),
            "thresholds": [list(map(float, row)) for row in thresholds]}


def switches(labels, estimates, thresholds, baseline):
    truth, ref, rob, damaged = labels.T
    cells = 2 * N_CLASSES * N_CLASSES
    bins = np.searchsorted(thresholds, estimates, side="left")
    keep = bins > 0
    base = bins[keep] * cells + damaged[keep].astype(np.int64) * (cells // 2) + truth[keep].astype(np.int64) * N_CLASSES
    ref_hist = np.bincount(base + ref[keep], minlength=(len(thresholds) + 1) * cells)
    rob_hist = np.bincount(base + rob[keep], minlength=(len(thresholds) + 1) * cells)
    histogram = (ref_hist - rob_hist).reshape(-1, 2, N_CLASSES, N_CLASSES)
    delta = histogram[:0:-1].cumsum(axis=0)[::-1]
    score = np.concatenate((baseline + delta, baseline[None]), axis=0)
    require((score >= 0).all() and (score.sum(-1) == baseline.sum(-1)).all(), "Switch support differs")
    return score


def variants():
    return list(product(EVIDENCE, STRENGTHS))


def score_cached(folder):
    with np.load(folder / "train.npz", allow_pickle=False) as train:
        labels = np.concatenate([train[f"{case}_labels"] for case, *_ in CASES])
        evidence = np.concatenate([train[f"{case}_evidence"] for case, *_ in CASES])
        robust = train["matrix"][:, ARMS.index("robust")].sum((0, 1))
    require(len(labels) > 0, "No disagreements in sparse fit")
    fits = [fit_coefficients(labels, evidence, robust, EVIDENCE[feature], ridge) for feature, ridge in variants()]
    write_json(folder / "fit.json", {"fitting_disagreements": len(labels), "sparse_robust_confusion": robust.tolist(),
               "models": [{"features": feature, "ridge": ridge, **fit}
                          for (feature, ridge), fit in zip(variants(), fits, strict=True)]})
    for fold in FOLDS:
        with np.load(folder / f"{fold}.npz", allow_pickle=False) as cached:
            controls = cached["matrix"]
            require((controls.sum(-1) == controls[:, :1].sum(-1)).all(), "Different baseline supports")
            candidates = []
            for i, (condition, *_) in enumerate(CASES):
                record = cached[f"{condition}_labels"]
                values = cached[f"{condition}_evidence"]
                _, ref, rob, _ = record.T
                baseline = controls[i, ARMS.index("robust")]
                scores = []
                for (feature, _), fit in zip(variants(), fits, strict=True):
                    selected = values[:, EVIDENCE[feature]]
                    coeff = np.asarray(fit["coefficients"])
                    chunks = []
                    for start in range(0, len(record), 131_072):
                        stop = start + 131_072
                        x = design(selected[start:stop], np.asarray(fit["center"]), np.asarray(fit["scale"]))
                        chunks.append(predict(x, ref[start:stop], rob[start:stop], coeff))
                    estimates = np.concatenate(chunks) if chunks else np.empty((0, len(UTILITIES)))
                    scores.append([switches(record, estimate, threshold, baseline)
                                   for estimate, threshold in zip(estimates.T, fit["thresholds"], strict=True)])
                candidates.append(scores)
        archive(folder / f"{fold}_scores.npz", controls=controls, candidates=np.asarray(candidates))


def mious(matrix):
    tp = np.diagonal(matrix, axis1=-2, axis2=-1)
    union = matrix.sum(-1) + matrix.sum(-2) - tp
    return np.divide(tp, union, out=np.zeros(tp.shape), where=union > 0).mean(-1)


def point(record, method, candidate, condition, region):
    control, policies = record
    matrix = control[condition, ARMS.index(method)] if candidate is None else policies[(condition, *candidate)]
    available = regions(matrix)
    return metrics_from_confusion(available[region]) if available[region].sum() else None


def summarize(by_rate, path):
    result = {}
    for evaluation, calibration in (FOLDS, FOLDS[::-1]):
        calibration_rows = [entry[calibration] for entry in by_rate["1p0"].values()]
        curves = []
        for controls, candidates in calibration_rows:
            gain = mious(candidates.sum(-3)) - mious(controls[:, ARMS.index("robust")].sum(-3))[:, None, None, None]
            curves.append(gain)
        gains = np.mean(curves, axis=0)
        selections = {}
        for method, utility in (("correctness", 0), ("miou", 1)):
            valid = [(model, utility, index) for model, index in product(range(len(variants())), range(len(QUANTILES) + 1))
                     if gains[(0, model, utility, index)] >= -CLEAN_LIMIT]
            selections[method] = max(valid, key=lambda key: (
                gains[(PRIMARY, *key)], key[-1], -len(EVIDENCE[variants()[key[0]][0]]), -key[0]))
        legacy = variants().index(("legacy", 30.))
        fixed = {"simple_correctness": (legacy, 0, 0), "legacy_miou": (legacy, 1, 0)}
        methods = {**{arm: None for arm in ARMS}, **fixed, **{f"selected_{k}": v for k, v in selections.items()}}
        result[evaluation] = {
            "calibration": calibration, "mean_calibration_gain": gains.tolist(),
            "selected": {key: {"features": variants()[value[0]][0], "ridge": variants()[value[0]][1],
                               "utility": UTILITIES[value[1]], "positive_quantile": (
                                   QUANTILES[value[2]] if value[2] < len(QUANTILES) else None),
                               "never_switch": value[2] == len(QUANTILES)}
                         for key, value in selections.items()},
            "assessment": {},
        }
        for rate, records in by_rate.items():
            result[evaluation]["assessment"][rate] = {}
            for direction in DIRECTIONS:
                jobs = {seed: record[evaluation] for (name, seed), record in records.items() if name == direction}
                if not jobs:
                    continue
                details = {}
                for i, (condition, *_) in enumerate(CASES):
                    details[condition] = {}
                    for j, region in enumerate(REGIONS):
                        if i == 0 and region != "all":
                            continue
                        rows = {arm: {seed: point(record, arm, candidate, i, j)
                                      for seed, record in jobs.items()} for arm, candidate in methods.items()}
                        deltas = {arm: describe({seed: scores[seed]["miou"] - rows["robust"][seed]["miou"]
                                                for seed in jobs}) for arm, scores in rows.items()
                                  if all(scores.values()) and all(rows["robust"].values())}
                        details[condition][region] = {"per_seed": rows, "miou_delta_vs_robust": deltas}
                result[evaluation]["assessment"][rate][direction] = details
    write_json(path, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--include-half", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=args.resume)
    seal_path = RECTANGLE / "pre_target_freeze.json"
    rect_index = read_json(seal_path)
    script = Path(__file__).resolve()
    files = (script, RELEASE / "model.py", seal_path, ROUTER_RUN / "queue.json",
             *(script.with_name(name) for name in ("audit_mslcc_router_threshold.py", "audit_mslcc_switch_utility.py",
               "run_mslcc_experiments.py", "run_mslcc_rectangle_routers.py", "score_mslcc_robustness.py",
               "diagnose_mslcc_cutout_control.py", "train_project2_mslcc.py")))
    plan = {"scope": "MSLCC source-only development after historical target scores",
            "conditions": CASES, "methods": ARMS, "regions": REGIONS, "features": FEATURES, "evidence": EVIDENCE,
            "variants": variants(), "utilities": UTILITIES, "quantiles": QUANTILES, "last_threshold": "never switch",
            "fitting_tiles": 32 if args.smoke else FIT_TILES, "clean_miou_loss_limit": CLEAN_LIMIT,
            "selection": "Across both 1% source cities using dense labels on opposite fold, assess both rates",
            "rates": [.01, .005] if args.include_half else [.01], "smoke": args.smoke, "threads": args.threads,
            "torch": str(torch.__version__), "numpy": np.__version__,
            "sha256": {file.relative_to(ROOT).as_posix(): sha256(file) for file in files}}
    plan_path = args.out / "plan.json"
    if plan_path.exists():
        import json
        require(read_json(plan_path) == json.loads(json.dumps(plan)), "Saved plan differs")
    else:
        write_json(plan_path, plan)
    by_rate = {"1p0": {}}
    for direction in DIRECTIONS[:1] if args.smoke else DIRECTIONS:
        release = ROOT / "main_results" / f"released_{direction}_20261203"
        queue, seals = verify_queue(release)
        raw, protocol_path = Path(queue["root"]), Path(queue["protocol"])
        protocol = read_json(protocol_path)
        city = protocol["source_city"]
        manifest = read_json(protocol_path.with_name("mslcc_dataset_manifest.json"))
        source_files = {row["relative_path"]: row["sha256"] for row in manifest["files"]
                        if city in row["relative_path"].lower()}
        require(len(source_files) == 3, "Source TIFF count differs")
        verify_files(raw, source_files)
        for job in queue["jobs"][:1] if args.smoke else queue["jobs"]:
            rate, seed, name = float(job["ratio"]), job["seed"], job["dir"]
            if rate not in plan["rates"]:
                continue
            folder = args.out / direction / name
            folder.mkdir(parents=True, exist_ok=True)
            seal_file = folder / "cache_freeze.json"
            if seal_file.exists():
                verify_files(folder, read_json(seal_file))
            else:
                reference, robust, hashes = load_experts(direction, job, release, seals[name], rect_index, DEVICE)
                local, global_gate, router_hash = load_routers(
                    folder, direction, job, hashes, (reference, robust, release), raw, protocol, args.smoke)
                models = (reference, robust, local, global_gate)
                train = MSLCCSourceDataset(raw, protocol, "train", rate, seed)
                labelled = [i for i, tile in enumerate(train.tile_ids) if tile in train.selected_by_tile]
                selected = np.random.default_rng(FIT_SEED + seed).choice(labelled, plan["fitting_tiles"], replace=False)
                print(f"{direction}/{name}: caching {len(selected)} source fitting tiles", flush=True)
                collect(Subset(train, selected.tolist()), city, models, folder / "train.npz", training=True)
                del train
                validation = MSLCCSourceDataset(raw, protocol, "val", rate, seed)
                folds, buffer = spatial_folds(validation, args.smoke)
                for fold, ids in folds.items():
                    print(f"{direction}/{name}: caching {len(ids)} {fold} validation tiles", flush=True)
                    collect(Subset(validation, ids), city, models, folder / f"{fold}.npz")
                del validation
                config = read_json(release / name / "config.json")
                write_json(folder / "cache_index.json", {
                    "city": city, "seed": seed, "ratio": rate, "mask_sha256": config["label_summary"]["mask_sha256"],
                    "training_indices": selected.tolist(), "validation_indices": folds, "buffer_column": buffer,
                    "checkpoints_sha256": {**hashes, "router": router_hash}, "protocol_sha256": queue["protocol_sha256"],
                })
                write_json(seal_file, {file: sha256(folder / file)
                                      for file in ("train.npz", "cache_index.json", *(f"{fold}.npz" for fold in FOLDS))})
            score_seal = folder / "score_freeze.json"
            if score_seal.exists():
                verify_files(folder, read_json(score_seal))
            else:
                score_cached(folder)
                write_json(score_seal, {file: sha256(folder / file)
                                         for file in ("fit.json", *(f"{fold}_scores.npz" for fold in FOLDS))})
            rate_key = name.split("_")[0]
            rows = by_rate.setdefault(rate_key, {})
            rows[direction, seed] = {}
            for fold in FOLDS:
                with np.load(folder / f"{fold}_scores.npz", allow_pickle=False) as scored:
                    rows[direction, seed][fold] = (scored["controls"], scored["candidates"])
            print(f"{direction}/{name}: completed {len(variants()) * len(UTILITIES) * (len(QUANTILES) + 1)} policies",
                  flush=True)
    summarize(by_rate, args.out / "summary.json")


if __name__ == "__main__":
    main()

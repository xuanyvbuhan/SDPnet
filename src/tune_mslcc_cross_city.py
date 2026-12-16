"""Tune MSLCC experts on the frozen source grids, then score sealed policies on target."""

from __future__ import annotations

import argparse
import csv
import math
import random
from copy import deepcopy
from pathlib import Path
import os
from statistics import mean, stdev
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from audit_mslcc_router_threshold import spatial_folds
from replay_mslcc_area_routing import COLUMNS, evidence, quality, scenes
from run_mslcc_croma import evaluation_views
from run_mslcc_experiments import MSLCCSourceDataset, batches, init_experts, inputs, write_json
from run_mslcc_middle_unet_rectangle import ANCHOR, CASES, SEEDS, summarize
from run_mslcc_segformer_b2 import MultimodalSegFormer, SegformerConfig
from run_mslcc_wide_fixed import DIRECTIONS, ROOT, TargetWindows, verify_mslcc_files
from summarize_mslcc_release import read_json, sha256
from summarize_project2_results import require, verify_files
from sweep_mslcc_occlusion import ANCHOR as AREA_REG, RectangleArea
from sweep_mslcc_source_routing import bincount, fit_coefficients
from train_project2_mslcc import CLASS_NAMES, IGNORE_INDEX, metrics_from_confusion, set_seed
from verify_project2_followups import AREA


RATE = .01
BACKBONE_BASELINE = ROOT / "baselines/mslcc_segformer_b2_20261206"
OFFICIAL = Path(os.environ.get("SDPNET_SEGFORMER_B2_DIR", "weights/mit-b2"))
FREEZE = "pre_target_freeze.json"
RECIPES = {
    "segformer": {"epochs": 5, "lrs": [6e-5, 2.4e-4], "batch": 16, "mean_fill": .20},
    "compact": {"epochs": 4, "lrs": [3.5e-4], "batch": 24, "mean_fill": 0.},
}
POLICIES = ("single", "reference", "average", "local", "fitted_risk")
PRIOR_STRENGTHS = (0., -.15, .15, .30)
REGIONS = ("all", "damaged", "undamaged")
DEVICE = torch.device("cuda")


class RobustViews(RectangleArea):
    """Adversarial bounded area with optical-heavy corruption and radiometric variation."""

    def __init__(self, probability):
        super().__init__("learn_adversarial")
        self.mean_probability = probability

    @staticmethod
    def radiometry(image, generator, gain, shift, band_shift, noise):
        size, channels = image.shape[:2]
        common = (size, 1, 1, 1)
        per_band = (size, channels, 1, 1)
        lattice = (size, channels, 6, 6)
        params = {"device": image.device, "generator": generator}
        gain = (torch.randn(common, **params) * gain).clamp(-.5, .5).exp()
        shift = torch.randn(common, **params) * shift
        band_shift = torch.randn(per_band, **params) * band_shift
        coarse = torch.randn(lattice, **params) * noise
        illumination = F.interpolate(coarse, size=image.shape[-2:], mode="bilinear", align_corners=False)
        return image * gain + shift + band_shift + illumination

    def forward(self, optical, sar, generator):
        size, device = len(optical), optical.device
        optical = self.radiometry(optical, generator, .20, .22, .07, .11)
        sar = self.radiometry(sar, generator, .16, .24, 0., .09)
        draw = torch.rand((size,), generator=generator, device=device)
        params = torch.rand((2, 4, size), generator=generator, device=device)
        # 55% optical only, 15% dual, 8% SAR only, and 22% clean.
        midpoint = self.area_logits.detach()
        reversed_gradient = midpoint - (self.area_logits - midpoint)
        keep = self.mask(torch.ones_like(optical[:, :1]), params[0], draw < .70, reversed_gradient[0])
        with torch.no_grad():
            choose_mean = torch.rand((size, 1, 1, 1), generator=generator, device=device)
            mean_fill = (optical * keep).sum((-2, -1), keepdim=True) / keep.sum((-2, -1), keepdim=True)
            fill = mean_fill * (choose_mean < self.mean_probability)
        optical = optical * keep + fill * (1. - keep)
        sar = self.mask(sar, params[1], (draw >= .55) & (draw < .78), reversed_gradient[1])
        return optical, sar


def atomic_weights(path, model):
    temporary = path.with_suffix(".saving")
    torch.save(model.state_dict(), temporary)
    temporary.replace(path)


def model_for(arm, seed):
    if arm == "compact":
        return init_experts(seed, DEVICE)["wide_dual_stream"]
    config = SegformerConfig.from_json_file(OFFICIAL / "config.json")
    config.num_labels, config.num_channels = len(CLASS_NAMES), 5
    return MultimodalSegFormer(config).to(DEVICE)


def initialize_pair(arm, key, seed):
    if arm == "segformer":
        folder = BACKBONE_BASELINE / key
        files = read_json(BACKBONE_BASELINE / FREEZE)[key]
        verify_files(folder, files)
        model = model_for(arm, seed)
        model.load_state_dict(torch.load(folder / "weights.pt", map_location=DEVICE, weights_only=True))
        return model, deepcopy(model).eval().requires_grad_(False), files["weights.pt"], files["weights.pt"]

    folder = AREA / key
    candidates = {tag: folder / name for tag, name in (("warm", "learn_adversarial"), ("ref", "clean"))}
    states = {}
    for tag, path in candidates.items():
        seal = read_json(path / "seal.json")
        verify_files(path, seal)
        states[tag] = seal["weights.pt"]
    model = model_for(arm, seed)
    model.load_state_dict(torch.load(candidates["warm"] / "weights.pt", map_location=DEVICE, weights_only=True))
    reference = deepcopy(model)
    reference.load_state_dict(torch.load(candidates["ref"] / "weights.pt", map_location=DEVICE, weights_only=True))
    return model, reference.eval().requires_grad_(False), states["warm"], states["ref"]


def metrics(matrix):
    values = metrics_from_confusion(matrix)
    support = matrix.sum(1)
    present = support > 0
    require(present.any(), "Empty evaluation support")
    aa = (matrix.diagonal()[present] / support[present]).mean()
    return {"oa": 100. * values["oa"], "aa": 100. * float(aa), "miou": 100. * values["miou"]}


def find_source(direction, original):
    queue = read_json(ROOT / "main_results" / f"released_{direction}_20261203" / "queue.json")
    root, protocol_file = Path(queue["root"]), Path(queue["protocol"])
    require(sha256(protocol_file) == queue["protocol_sha256"], f"Protocol changed: {direction}")
    if original:
        verify_mslcc_files(root, protocol_file)
    return root, read_json(protocol_file), queue["protocol_sha256"]


def fold_prior(dataset, ids):
    labels = dataset.labels
    counts = np.zeros(len(CLASS_NAMES), dtype=np.int64)
    for i in ids:
        tile = dataset.tiles[i]
        patch = labels[tile["y0"]:tile["y1"], tile["x0"]:tile["x1"]]
        counts += np.bincount(patch[patch != IGNORE_INDEX], minlength=len(counts))
    return counts


def blend(ref, rob, optical):
    ref_entropy = -(ref * ref.clamp_min(1e-8).log()).sum(1, keepdim=True)
    rob_entropy = -(rob * rob.clamp_min(1e-8).log()).sum(1, keepdim=True)
    missing = (optical == 0).all(1, keepdim=True).float()
    missing = F.avg_pool2d(missing, 5, stride=1, padding=2, count_include_pad=False)
    weight = (.45 - 4.5 * missing + 1.75 * (rob_entropy - ref_entropy) / math.log(len(CLASS_NAMES))).sigmoid()
    return weight * ref + (1. - weight) * rob


@torch.inference_mode()
def fit_risk(data, robust, reference, seed, smoke):
    rng = np.random.default_rng(seed + 30)
    indices = rng.choice(len(data), size=min(len(data), 64 if not smoke else 12), replace=False).tolist()
    values, labels = [], []
    matrices = np.zeros((4, 4), dtype=np.int64)
    for batch in batches(Subset(data, indices), 20, DEVICE):
        optical, sar, target = inputs(batch, DEVICE)
        valid = target != IGNORE_INDEX
        truth = target[valid].cpu().numpy()
        sar_quality = quality(sar)
        for view, damage in scenes(batch, optical, sar, data.dataset.city):
            log_ref = reference(view, sar)[0].float().log_softmax(1)
            log_rob = robust(view, sar)[0].float().log_softmax(1)
            ref, rob = log_ref.argmax(1), log_rob.argmax(1)
            eligible = valid & (ref != rob)
            labels.append(torch.column_stack((target[eligible], ref[eligible], rob[eligible])).cpu().numpy())
            values.append(evidence(log_ref, log_rob, quality(view), sar_quality, eligible))
            matrices += bincount(truth, rob[valid].cpu().numpy(), damage[valid].cpu().numpy()).sum(0)
    labels, values = np.concatenate(labels), np.concatenate(values)
    require(len(labels) > 0, "No expert disagreements on the sparse source fit windows")
    return fit_coefficients(labels, values, matrices, COLUMNS["local"], 60.)


class FittedRisk(nn.Module):
    """Apply the existing seven-field source-fitted risk rule on the device."""

    def __init__(self, fit):
        super().__init__()
        for name in ("center", "scale", "coefficients"):
            self.register_buffer(name, torch.tensor(fit[name], dtype=torch.float32))

    def forward(self, ref, rob, optical, sar):
        ref_labels, rob_labels = ref.argmax(1), rob.argmax(1)
        ref_log, rob_log = ref.clamp_min(1e-8).log(), rob.clamp_min(1e-8).log()
        ref_entropy = -(ref * ref_log).sum(1) / math.log(len(CLASS_NAMES))
        rob_entropy = -(rob * rob_log).sum(1) / math.log(len(CLASS_NAMES))
        ref_top, rob_top = ref.topk(2, dim=1).values, rob.topk(2, dim=1).values
        ref_margin = ref_top[:, 0] - ref_top[:, 1]
        rob_margin = rob_top[:, 0] - rob_top[:, 1]
        optical_std, optical_zero = quality(optical)
        sar_std, sar_zero = quality(sar)
        features = torch.stack((rob_entropy - ref_entropy, ref_margin - rob_margin,
                                (ref - rob).abs().sum(1) * .5, optical_std, sar_std, optical_zero, sar_zero), -1)
        standardized = (features - self.center) / self.scale
        weights = self.coefficients[ref_labels, rob_labels, :, 0]
        risk = weights[..., 0] + (standardized * weights[..., 1:]).sum(-1)
        return torch.where((risk > 0)[:, None], ref, rob)


@torch.inference_mode()
def score_predictions(robust, data, city, candidates, reference=None, router=None, prior=None, limit=None):
    robust.eval()
    strengths = tuple(dict.fromkeys(gamma for _, gamma in candidates))
    multipliers = {gamma: 1. if gamma == 0. else torch.as_tensor(
        (prior / prior.sum()).clip(.015, 1.) ** gamma, device=DEVICE, dtype=torch.float32)[None, :, None, None]
        for gamma in strengths}
    counts = {name: {spec: np.zeros((2, 4, 4), dtype=np.int64) for spec in candidates} for name in CASES}
    for i, batch in enumerate(batches(data, 24, DEVICE)):
        if limit is not None and i >= limit:
            break
        optical, sar, target = inputs(batch, DEVICE)
        (clean, zero, _), mask = evaluation_views(optical, sar, batch, city)
        valid = target != IGNORE_INDEX
        labels = target[valid].cpu().numpy()
        damaged = mask[valid].cpu().numpy()
        for site, view in zip(CASES, (clean, zero), strict=True):
            rob = robust(view, sar)[0].float().softmax(1)
            scores = {"single": rob}
            if reference is not None:
                ref = reference(view, sar)[0].float().softmax(1)
                scores.update(reference=ref, average=.5 * (ref + rob), local=blend(ref, rob, view))
                if router is not None:
                    scores["fitted_risk"] = router(ref, rob, view, sar)
            for spec in candidates:
                method, gamma = spec
                pred = (scores[method] * multipliers[gamma]).argmax(1)[valid].cpu().numpy()
                region = damaged if site == "optical_box_50" else np.zeros_like(damaged)
                counts[site][spec] += bincount(labels, pred, region)
    return counts


def validate_checkpoint(model, val, smoke):
    folds, _ = spatial_folds(val, smoke)
    spec = ("single", 0.)
    counts = [score_predictions(model, Subset(val, ids), val.city, (spec,)) for ids in folds.values()]
    return {
        name: {case: metrics(result[case][spec].sum(0)) for case in CASES}
        for name, result in zip(folds, counts, strict=True)
    }


def fit_expert(out, model, recipe, arm, train, val, seed, expected_labels, smoke):
    params = ([{"params": model.model.segformer.parameters()}, {"params": model.model.decode_head.parameters()}]
              if arm == "segformer" else [{"params": model.parameters()}])
    for group, lr in zip(params, recipe["lrs"], strict=True):
        group["lr"] = lr
    optimizer = torch.optim.AdamW(params, weight_decay=.01, fused=True)
    augment = RobustViews(recipe["mean_fill"]).to(DEVICE)
    area_optimizer = torch.optim.Adam(augment.parameters(), lr=.005)
    generator = torch.Generator(device=DEVICE).manual_seed(seed + 710)
    geometry = random.Random(seed + 230)
    averaged = deepcopy(model).eval().requires_grad_(False)
    averaged_parameters = list(averaged.parameters())
    parameters = list(model.parameters())
    epochs = 1 if smoke else recipe["epochs"]
    total_steps = 3 if smoke else epochs * math.ceil(len(train) / recipe["batch"])
    best = None
    step = 0

    with (out / "training.csv").open("x", newline="", encoding="utf-8") as handle:
        log = csv.writer(handle)
        log.writerow(("epoch", "step", "labelled_pixels", "loss", "encoder_lr", "optical_logit", "sar_logit"))
        for epoch in range(1, epochs + 1):
            model.train()
            loader = DataLoader(train, batch_size=recipe["batch"], shuffle=True, pin_memory=True,
                                generator=torch.Generator().manual_seed(seed + epoch - 1))
            seen = 0
            for batch in loader:
                step += 1
                optical, sar, target = inputs(batch, DEVICE)
                labelled = int(target.ne(IGNORE_INDEX).sum())
                require(labelled > 0, "Empty supervised batch")
                seen += labelled
                angle = geometry.randrange(4)
                optical, sar, target = (field.rot90(angle, (-2, -1)) for field in (optical, sar, target))
                if geometry.getrandbits(1):
                    optical, sar, target = (field.flip((-1,)) for field in (optical, sar, target))
                optical, sar = augment(optical, sar, generator)
                schedule = .20 + .80 * .5 * (1. + math.cos(math.pi * (step - 1) / total_steps))
                for group, lr in zip(optimizer.param_groups, recipe["lrs"], strict=True):
                    group["lr"] = lr * schedule
                optimizer.zero_grad(set_to_none=True)
                area_optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(optical, sar)[0]
                    ce = F.cross_entropy(logits, target, ignore_index=IGNORE_INDEX, label_smoothing=.025)
                regularizer = AREA_REG * (augment.area_logits.sigmoid() - .5).square().mean()
                (ce + regularizer).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                optimizer.step()
                area_optimizer.step()
                with torch.no_grad():
                    torch._foreach_lerp_(averaged_parameters, parameters, .035)
                log.writerow((epoch, step, labelled, float(ce.detach()), optimizer.param_groups[0]["lr"],
                              *augment.area_logits.detach().tolist()))
                if smoke and step == total_steps:
                    break
            require(smoke or seen == expected_labels, f"Different labeled pixel exposure: epoch {epoch}")
            handle.flush()
            for destination, source in zip(averaged.buffers(), model.buffers(), strict=True):
                destination.copy_(source)
            result = validate_checkpoint(averaged, val, smoke)
            write_json(out / f"validation_{epoch}.json", result)
            key = tuple(mean(values["optical_box_50"][metric] for values in result.values())
                        for metric in ("oa", "aa", "miou"))
            score = ((key[0] + key[1]) * .5, key[2])
            print(f"  epoch {epoch}/{epochs}  source OA {key[0]:.2f} AA {key[1]:.2f} mIoU {key[2]:.2f}",
                  flush=True)
            if best is None or score > best[0]:
                best = (score, epoch)
                atomic_weights(out / "weights.pt", averaged)
    return {"epoch": best[1], "source_objective": list(best[0]), "updates": step,
            "final_area_logits": augment.area_logits.detach().tolist()}


def policy_key(method, gamma):
    return f"{method}/{gamma:g}"


def choose_policy(out, model, reference, val, fit, smoke):
    folds, buffer = spatial_folds(val, smoke)
    priors = {name: fold_prior(val, ids) for name, ids in folds.items()}
    require(all(v.sum() > 0 for v in priors.values()), "Empty source validation support")
    candidates = tuple((method, gamma) for method in POLICIES for gamma in PRIOR_STRENGTHS
                       if method != "reference" or gamma == 0.)
    router = FittedRisk(fit).to(DEVICE)
    by_fold = {}
    for name, ids in folds.items():
        opposite = sum(p for side, p in priors.items() if side != name)
        by_fold[name] = score_predictions(model, Subset(val, ids), val.city, candidates, reference, router, opposite)
    summary = {
        policy_key(*spec): {
            name: {case: metrics(counts[case][spec].sum(0)) for case in CASES}
            for name, counts in by_fold.items()
        } for spec in candidates
    }
    objectives = {spec: tuple(mean(.5 * (rows[case]["oa"] + rows[case]["aa"]) for rows in summary[
                      policy_key(*spec)].values()) for case in reversed(CASES)) for spec in candidates}
    eligible = [spec for spec in candidates if spec[0] != "reference"]
    # Source-only; clean joint score breaks a tie on the prespecified occlusion objective.
    method, gamma = max(eligible, key=objectives.__getitem__)
    write_json(out / "policy_validation.json", {"fold_windows": folds, "buffer": buffer,
               "fold_class_counts": {name: values.tolist() for name, values in priors.items()}, "grid": summary})
    robust = ("single", 0.)
    return {"method": method, "gamma": gamma, "prior_counts": sum(priors.values()).tolist(),
            "objective": list(objectives[method, gamma]), "uncalibrated_single": list(objectives[robust])}


def source_job(out, key, arm, suite, seed, smoke):
    ready = out / "source_freeze.json"
    if ready.exists():
        verify_files(out, read_json(ready))
        return read_json(out / "selection.json")
    if out.exists():
        stamp = 1 + len(list(out.parent.glob(f"{out.name}.interrupted_*")))
        out.rename(out.with_name(f"{out.name}.interrupted_{stamp}"))
    out.mkdir(parents=True)
    started = perf_counter()
    root, protocol, protocol_hash = suite
    anchor_dir = ANCHOR / key
    anchor = read_json(anchor_dir / "config.json")
    verify_files(anchor_dir, read_json(anchor_dir / "source_freeze.json"))
    require(anchor["ratio"] == RATE and anchor["seed"] == seed and anchor["protocol_sha256"] == protocol_hash,
            f"Frozen mask or protocol mismatch: {key}")
    train = MSLCCSourceDataset(root, protocol, "train", RATE, seed)
    windows = [i for i, tile in enumerate(train.tile_ids) if tile in train.selected_by_tile]
    val = MSLCCSourceDataset(root, protocol, "val", RATE, seed)
    require(sum(len(x) for x in train.selected_by_tile.values()) == anchor["label_summary"]["selected_pixels"],
            f"Different label budget: {key}")
    set_seed(seed)
    model, reference, init_hash, ref_hash = initialize_pair(arm, key, seed)
    recipe = RECIPES[arm]
    write_json(out / "config.json", {"arm": arm, "seed": seed, "geometry": "D4",
               "label_summary": anchor["label_summary"], "protocol_sha256": protocol_hash, "recipe": recipe,
               "warm_sha256": init_hash, "reference_sha256": ref_hash, "smoke": smoke,
               "trainable_parameters": sum(p.numel() for p in model.parameters())})
    print(f"Training {arm} {key}, {len(windows)} source windows", flush=True)
    data = Subset(train, windows)
    result = fit_expert(out, model, recipe, arm, data, val, seed, anchor["label_summary"]["selected_pixels"], smoke)
    model.load_state_dict(torch.load(out / "weights.pt", map_location=DEVICE, weights_only=True))
    risk = fit_risk(data, model.eval(), reference, seed, smoke)
    write_json(out / "risk.json", risk)
    result["policy"] = choose_policy(out, model, reference, val, risk, smoke)
    result["seconds"] = perf_counter() - started
    write_json(out / "selection.json", result)
    write_json(ready, {p.name: sha256(p) for p in out.iterdir() if p.is_file()})
    print(f"Source complete {arm} {key}: {result['policy']}, {result['seconds']:.1f} s", flush=True)
    return result


def target_job(out, key, arm, target, seed, seal_hash):
    verify_files(out, {"source_freeze.json": seal_hash})
    source_seal = read_json(out / "source_freeze.json")
    verify_files(out, source_seal)
    path = out / "score_target.json"
    frozen_target = out / "target_freeze.json"
    if frozen_target.exists():
        verify_files(out, read_json(frozen_target))
        return read_json(path)

    _, reference, init, ref = initialize_pair(arm, key, seed)
    config = read_json(out / "config.json")
    require(init == config["warm_sha256"] and ref == config["reference_sha256"], "Source experts changed")
    model = model_for(arm, seed)
    model.load_state_dict(torch.load(out / "weights.pt", map_location=DEVICE, weights_only=True))
    router = FittedRisk(read_json(out / "risk.json")).to(DEVICE)
    selected = read_json(out / "selection.json")["policy"]
    spec = (selected["method"], selected["gamma"])
    controls = tuple(dict.fromkeys((*((p, 0.) for p in POLICIES), spec)))
    prior = np.asarray(selected["prior_counts"])
    started = perf_counter()
    counts = score_predictions(model, target, target.city, controls, reference, router, prior)
    baseline_path = ANCHOR / key / "score_target.json"
    baseline = read_json(baseline_path)
    require(baseline["city"] == target.city and baseline["tiles"] == len(target), "Target window grid mismatch")
    by_policy = {}
    for method, gamma in controls:
        scores = {}
        for case in CASES:
            partition = counts[case][method, gamma]
            names = REGIONS if case == "optical_box_50" else REGIONS[:1]
            matrices = (partition.sum(0), partition[1], partition[0])
            scores[case] = {}
            for region, matrix in zip(names, matrices):
                expected = baseline["scores"][case][region]["confusion_matrix"]
                require(matrix.sum(1).tolist() == list(map(sum, expected)), f"Target support differs: {case}/{region}")
                scores[case][region] = metrics_from_confusion(matrix)
        by_policy[policy_key(method, gamma)] = scores
    record = {"city": target.city, "tiles": len(target), "policy": policy_key(*spec),
              "source_freeze_sha256": seal_hash, "reference_sha256": sha256(baseline_path), "scores": by_policy,
              "seconds": perf_counter() - started}
    write_json(path, record)
    write_json(frozen_target, {path.name: sha256(path)})
    print(f"Target complete {arm} {key}: {summarize(by_policy[record['policy']]['optical_box_50']['all'])}",
          flush=True)
    return record


def aggregate(records):
    summary = {}
    for direction in DIRECTIONS:
        selected = {key: row for key, row in records.items() if key.startswith(f"{direction}/")}
        summary[direction] = {}
        for case in CASES:
            names = REGIONS if case == "optical_box_50" else REGIONS[:1]
            summary[direction][case] = {}
            for region in names:
                rows = {key.split("_s")[-1]: summarize(row["scores"][row["policy"]][case][region])
                        for key, row in selected.items()}
                summary[direction][case][region] = {
                    "seeds": rows,
                    "mean": {metric: mean(row[metric] for row in rows.values()) for metric in ("oa", "aa", "miou")},
                    "sample_std": {metric: stdev(row[metric] for row in rows.values())
                                   for metric in ("oa", "aa", "miou")} if len(rows) > 1 else None,
                }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--stage", choices=("pilot", "source", "target"), required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    require(args.stage == "pilot" or not args.smoke, "Smoke runs are source-only")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    args.out.mkdir(parents=True, exist_ok=True)
    plan = {"recipes": RECIPES, "initialization": "sealed source-only checkpoint for each backbone",
            "prior_strengths": list(PRIOR_STRENGTHS), "policies": list(POLICIES),
            "script_sha256": sha256(Path(__file__)), "torch": str(torch.__version__), "smoke": args.smoke,
            "config_sha256": sha256(OFFICIAL / "config.json"), "benchmark": "Retrospective MSLCC reassessment",
            "selection": "Equal weight OA and AA on two buffered source validation folds. Pilot backbone "
                         "uses mean of the two source-city objectives. Routes and priors selected per source run."}
    plan_file = args.out / "plan.json"
    if plan_file.exists():
        require(read_json(plan_file) == plan, "Plan differs from this run")
    else:
        write_json(plan_file, plan)

    suites = {direction: find_source(direction, args.stage == "pilot") for direction in DIRECTIONS}
    pilot_path = args.out / "pilot.json"
    if args.stage == "pilot":
        candidates = {}
        pilot_directions = DIRECTIONS[:1] if args.smoke else DIRECTIONS
        for arm in RECIPES:
            candidates[arm] = {
                direction: source_job(args.out / arm / direction / "1p0_s123", f"{direction}/1p0_s123",
                                      arm, suites[direction], 123, args.smoke)
                for direction in pilot_directions
            }
        arm = max(candidates, key=lambda name: mean(row["policy"]["objective"][0]
                                                    for row in candidates[name].values()))
        write_json(pilot_path, {"selected_arm": arm, "candidates": candidates, "plan_sha256": sha256(plan_file)})
        print(f"Selected source backbone: {arm}", flush=True)
        return

    pilot = read_json(pilot_path)
    require(pilot["plan_sha256"] == sha256(plan_file), "Pilot plan changed")
    arm = pilot["selected_arm"]
    freeze_path = args.out / FREEZE
    if args.stage == "source":
        seals = {}
        for direction, suite in suites.items():
            for seed in SEEDS:
                key = f"{direction}/1p0_s{seed}"
                folder = args.out / arm / key
                source_job(folder, key, arm, suite, seed, False)
                seals[key] = sha256(folder / "source_freeze.json")
        write_json(freeze_path, {"arm": arm, "seals": seals, "pilot_sha256": sha256(pilot_path)})
        return

    freeze = read_json(freeze_path)
    require(freeze["arm"] == arm and freeze["pilot_sha256"] == sha256(pilot_path), "Frozen backbone differs")
    results = {}
    for direction, (root, protocol, _) in suites.items():
        target = TargetWindows(root, protocol)
        for seed in SEEDS:
            key = f"{direction}/1p0_s{seed}"
            results[key] = target_job(args.out / arm / key, key, arm, target, seed, freeze["seals"][key])
    write_json(args.out / "summary.json", aggregate(results))


if __name__ == "__main__":
    main()

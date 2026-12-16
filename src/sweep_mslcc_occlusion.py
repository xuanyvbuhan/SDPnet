"""Compare bounded learnable rectangle area with paired fixed area controls on MSLCC."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Subset

from audit_mslcc_router_threshold import spatial_folds
from run_mslcc_experiments import (
    IGNORE_INDEX, MSLCCSourceDataset, RELEASE, RECIPE, batches, empty_scores, init_experts, inputs,
    summarize_scores, update_score, write_json,
)
from run_mslcc_wide_fixed import DIRECTIONS, verify_queue
from score_mslcc_robustness import corrupt
from summarize_mslcc_release import describe, read_json, sha256
from summarize_project2_results import ROOT, require, sum_column, verify_files


ARM = "wide_dual_stream"
AREA_BOUNDS = (.08, .60)
FIXED = {"fixed_low": .25, "fixed_mid": .50, "fixed_high": .75}
LEARNED = {"learn_min_loss": 1., "learn_adversarial": -1.}
SCREEN = ("clean", "rectangle", *FIXED, *LEARNED)
SCREEN_STEPS = 600
SCREEN_SEEDS = (123, 456)
CLEAN_LIMIT = .01
ANCHOR = .02
PRIMARY = "optical_box_50"
CASES = (("clean", "clean", 0.), ("optical_box_25", "optical_box", .25),
         (PRIMARY, "optical_box", .5), ("optical_box_70", "optical_box", .7),
         ("sar_box_50", "sar_box", .5), ("dual_box_25", "dual_box", .25),
         ("optical_band_drop_2", "optical_band_drop", 2),
         ("sar_feature_noise_0p35", "sar_feature_noise", .35))
ARTIFACTS = ("config.json", "weights.pt", "train.csv", "degrader.json", "scores.json")


def inverse_sigmoid(p):
    return float(np.log(p / (1. - p)))


class RectangleArea(nn.Module):
    """Hard rectangular masks in the forward pass with smooth edges for area gradients."""

    def __init__(self, name, matched=None):
        super().__init__()
        self.name = name
        self.sign = LEARNED.get(name, 0.)
        initial = matched if name == "endpoint" else [inverse_sigmoid(FIXED.get(name, .5))] * 2
        self.area_logits = nn.Parameter(torch.tensor(initial, dtype=torch.float32), requires_grad=bool(self.sign))

    def forward(self, optical, sar, generator):
        size = len(optical)
        device = optical.device
        active = torch.rand((size,), generator=generator, device=device) >= .25
        modality = torch.randint(3, (size,), generator=generator, device=device)
        draws = torch.rand((2, 4, size), generator=generator, device=device)
        if self.name == "clean":
            return optical, sar
        if self.name == "rectangle":
            return tuple(self.historical_mask(x, d, active & (modality != (1 - i)))
                         for i, (x, d) in enumerate(zip((optical, sar), draws, strict=True)))
        midpoint = self.area_logits.detach()
        logits = midpoint + self.sign * (self.area_logits - midpoint)
        return tuple(self.mask(x, d, active & (modality != (1 - i)), logits[i])
                     for i, (x, d) in enumerate(zip((optical, sar), draws, strict=True)))

    @staticmethod
    def historical_mask(image, draws, active):
        # The original rectangle arm uses independent uniform axis lengths.
        height, width = image.shape[-2:]
        span_y = (height * (.18 + .37 * draws[0])).round()
        span_x = (width * (.18 + .37 * draws[1])).round()
        y0 = (draws[2] * (height - span_y + 1)).floor()
        x0 = (draws[3] * (width - span_x + 1)).floor()
        mask = RectangleArea.hard_box(height, width, y0, x0, span_y, span_x)
        return image.masked_fill(mask[:, None] & active[:, None, None, None], 0.)

    @staticmethod
    def hard_box(height, width, y0, x0, span_y, span_x):
        y = torch.arange(height, device=y0.device)[None, :, None] - y0[:, None, None]
        x = torch.arange(width, device=x0.device)[None, None, :] - x0[:, None, None]
        return (y >= 0) & (y < span_y[:, None, None]) & (x >= 0) & (x < span_x[:, None, None])

    def mask(self, image, draws, active, logits):
        height, width = image.shape[-2:]
        low, high = AREA_BOUNDS
        area = low + (high - low) * (logits + 1.8 * (draws[0] - .5)).sigmoid()
        aspect = (.30 * (draws[1] - .5)).exp()
        extent_y, extent_x = height * area.sqrt() * aspect, width * area.sqrt() / aspect
        span_y, span_x = extent_y.detach().round(), extent_x.detach().round()
        y0 = (draws[2] * (height - span_y + 1)).floor()
        x0 = (draws[3] * (width - span_x + 1)).floor()
        hard = self.hard_box(height, width, y0, x0, span_y, span_x)
        mask = hard.to(image.dtype)
        if self.sign:
            yc, xc = y0 + .5 * (span_y - 1.), x0 + .5 * (span_x - 1.)
            y = torch.arange(height, device=image.device)[None, :] - yc[:, None]
            x = torch.arange(width, device=image.device)[None, :] - xc[:, None]
            soft_y = ((.5 * extent_y[:, None] - y.abs()) / 1.25).sigmoid()
            soft_x = ((.5 * extent_x[:, None] - x.abs()) / 1.25).sigmoid()
            soft = soft_y[:, :, None] * soft_x[:, None, :]
            mask = mask + (soft - soft.detach())
        return image * (1. - (mask * active[:, None, None])[:, None])


def train_model(model, augment, data, cfg, device, path):
    optimizer = torch.optim.AdamW(model.parameters(), lr=RECIPE["expert_lr"], weight_decay=RECIPE["weight_decay"])
    area_optimizer = torch.optim.Adam(augment.parameters(), lr=.005) if augment.sign else None
    generator = torch.Generator(device=device)
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("step", "labelled_pixels", "cross_entropy", "optical_logit", "sar_logit"))
        for step, batch in enumerate(batches(data, RECIPE["batch_size"], device, cfg["seed"]), 1):
            optical, sar, truth = inputs(batch, device)
            n_labels = int((truth != IGNORE_INDEX).sum())
            require(n_labels > 0, "Empty supervised batch")
            generator.manual_seed(cfg["seed"] * 100_000 + step)
            optical, sar = augment(optical, sar, generator)
            optimizer.zero_grad(set_to_none=True)
            if area_optimizer:
                area_optimizer.zero_grad(set_to_none=True)
            ce = F.cross_entropy(model(optical, sar)[0], truth, ignore_index=IGNORE_INDEX)
            regularizer = ANCHOR * (augment.area_logits.sigmoid() - .5).square().mean()
            (ce + regularizer).backward()
            optimizer.step()
            if area_optimizer:
                area_optimizer.step()
            value = float(ce.detach())
            require(np.isfinite(value), f"Non-finite expert loss at step {step}")
            writer.writerow((step, n_labels, value, *augment.area_logits.detach().tolist()))
            if step % 500 == 0 or step == cfg["steps"]:
                stream.flush()
                print(f"  {cfg['arm']} {step}/{cfg['steps']}", flush=True)
            if step == cfg["steps"]:
                return
    raise ValueError("Training batches exhausted")


@torch.inference_mode()
def score(model, data, city, device):
    model.eval()
    totals = empty_scores(("expert",), CASES)
    for batch in batches(data, 16, device):
        optical, sar, truth = inputs(batch, device)
        for name, kind, value in CASES:
            opt, radar, damaged = corrupt(optical, sar, batch["tile"], city, kind, value)
            pred = model(opt, radar)[0].argmax(1)
            update_score(totals[name]["expert"], pred, truth, damaged)
    return {kind: {region: metric for region, metric in arm["expert"].items() if region != "routing"}
            for kind, arm in summarize_scores(totals).items()}


def fit_arm(folder, name, config, data, validation, device, expected_initial, matched):
    if (folder / "seal.json").exists():
        verify_files(folder, read_json(folder / "seal.json"))
        require(read_json(folder / "config.json") == config, f"Existing config differs in {folder}")
        return read_json(folder / "scores.json")
    if folder.exists():
        suffix = 1 + len(list(folder.parent.glob(f"{folder.name}.interrupted_*")))
        folder.rename(folder.with_name(f"{folder.name}.interrupted_{suffix}"))
    folder.mkdir()
    write_json(folder / "config.json", config)
    model = init_experts(config["seed"], device)[ARM]
    for field, weights in model.state_dict().items():
        require(torch.equal(weights.cpu(), expected_initial[field]), f"Initial backbone differs in {field}")
    augment = RectangleArea(name, matched).to(device)
    train_model(model, augment, data, config, device, folder / "train.csv")
    require(sum_column(folder / "train.csv", "labelled_pixels", config["steps"]) > 0, "Missing training exposures")
    torch.save(model.state_dict(), folder / "weights.pt")
    logits = augment.area_logits.detach().cpu()
    median = AREA_BOUNDS[0] + (AREA_BOUNDS[1] - AREA_BOUNDS[0]) * logits.sigmoid()
    write_json(folder / "degrader.json", {"logits": logits.tolist(), "median_continuous_area": median.tolist()
                                        if name in (*FIXED, *LEARNED, "endpoint") else None})
    scores = score(model, validation, config["source_city"], device)
    write_json(folder / "scores.json", scores)
    write_json(folder / "seal.json", {file: sha256(folder / file) for file in ARTIFACTS})
    return scores


def deltas(records, method, base):
    return {condition: {region: describe({
        seed: row[method][condition][region]["miou"] - row[base][condition][region]["miou"]
        for seed, row in records.items()
    }) for region in next(iter(records.values()))[base][condition]} for condition, *_ in CASES}


def summarize(records, comparisons):
    result = {}
    for (direction, rate), rows in records.items():
        for seed, arms in rows.items():
            for condition, *_ in CASES:
                for region, reference in arms["clean"][condition].items():
                    counts = np.asarray(reference["confusion_matrix"]).sum(axis=1)
                    require(all(np.array_equal(counts, np.asarray(value[condition][region]["confusion_matrix"]).sum(axis=1))
                                for value in arms.values()), f"Evaluation support differs: {direction}/{seed}")
        result[f"{direction}/{rate}"] = {f"{method}_minus_{base}": deltas(rows, method, base)
                                        for method, base in comparisons}
    return result


def select(records):
    results = {}
    pairs = [row for group in records.values() for row in group.values()]
    for method in (*FIXED, *LEARNED, "rectangle"):
        gains = {case: float(np.mean([row[method][case]["all"]["miou"] - row["rectangle"][case]["all"]["miou"]
                                      for row in pairs])) for case, *_ in CASES}
        results[method] = gains
    feasible = {method for method, row in results.items() if row["clean"] >= -CLEAN_LIMIT}
    selected_fixed = max(FIXED, key=lambda name: (name in feasible, results[name][PRIMARY], results[name]["clean"]))
    selected_learned = max(LEARNED, key=lambda name: (name in feasible, results[name][PRIMARY], results[name]["clean"]))
    return {"fixed": selected_fixed, "learned": selected_learned, "clean_constraint_pass": sorted(feasible),
            "screen_delta_vs_rectangle": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--phase", choices=("screen", "confirm"), default="screen")
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--include-half", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=args.resume)
    if args.phase == "screen":
        require(args.selection is None and not args.include_half, "Screen uses the 1% setting")
        arms, chosen, comparisons = SCREEN, None, tuple((name, "rectangle") for name in SCREEN if name != "rectangle")
    else:
        require(args.selection is not None, "Confirm needs the frozen source screen")
        chosen = read_json(args.selection)
        learned, fixed = chosen["learned"], chosen["fixed"]
        arms = tuple(dict.fromkeys(("clean", "rectangle", "fixed_mid", fixed, learned, "endpoint")))
        comparisons = ((learned, "rectangle"), (learned, "fixed_mid"), (learned, fixed), (learned, "endpoint"),
                       ("rectangle", "clean"), (fixed, "rectangle"))
        comparisons = tuple(dict.fromkeys(comparisons))
    script = Path(__file__).resolve()
    wide = ROOT / "ablations" / "mslcc_wide_fixed_20261204"
    initial_seal = wide / "source_freeze.json"
    files = (script, RELEASE / "model.py", initial_seal, *(script.with_name(name) for name in (
        "run_mslcc_experiments.py", "run_mslcc_wide_fixed.py", "score_mslcc_robustness.py",
        "audit_mslcc_router_threshold.py", "train_project2_mslcc.py")))
    plan = {"scope": "Source cities only, development after historical target results", "phase": args.phase,
            "arms": list(arms), "area_bounds": list(AREA_BOUNDS), "fixed_positions_in_bounds": FIXED,
            "learned_gradient_sign": LEARNED, "area_logit_lr": .005, "midpoint_regularizer": ANCHOR,
            "pairing": "same backbone initialization, sparse masks, minibatches and random area/position/modality draws",
            "validation": "screen on west; confirm on east; exclude the same central block column",
            "selection": "highest mean 50%-mask mIoU gain vs rectangle within 1 point clean decrease when feasible",
            "target_labels_read": False, "end_point": "constant final two area logits from selected learned run",
            "rates": [.01, .005] if args.include_half else [.01], "device": args.device, "threads": args.threads,
            "smoke": args.smoke, "torch": str(torch.__version__),
            "selection_sha256": sha256(args.selection) if chosen else None,
            "sha256": {p.relative_to(ROOT).as_posix(): sha256(p) for p in files}}
    if (args.out / "plan.json").exists():
        require(read_json(args.out / "plan.json") == plan, "Saved occlusion plan differs")
    else:
        write_json(args.out / "plan.json", plan)
    records = {}
    initial_seals = read_json(initial_seal)
    for direction in DIRECTIONS[:1] if args.smoke else DIRECTIONS:
        release = ROOT / "main_results" / f"released_{direction}_20261203"
        queue, seals = verify_queue(release)
        root, protocol_path = Path(queue["root"]), Path(queue["protocol"])
        protocol = read_json(protocol_path)
        city = protocol["source_city"]
        manifest = read_json(protocol_path.with_name("mslcc_dataset_manifest.json"))
        source_files = {r["relative_path"]: r["sha256"] for r in manifest["files"] if city in r["relative_path"].lower()}
        require(len(source_files) == 3, "Wrong source TIFF count")
        verify_files(root, source_files)
        for job in queue["jobs"][:1] if args.smoke else queue["jobs"]:
            rate, seed, label = float(job["ratio"]), job["seed"], job["dir"]
            if rate not in plan["rates"] or (args.phase == "screen" and seed not in SCREEN_SEEDS):
                continue
            out = args.out / direction / label
            out.mkdir(parents=True, exist_ok=True)
            original = release / label
            original_cfg = read_json(original / "config.json")
            verify_files(original, {"weights.pt": seals[label]["weights_sha256"]})
            initial_hash = initial_seals[f"{direction}/{label}"]["initial_weights.pt"]
            initial_dir = wide / direction / label
            verify_files(initial_dir, {"initial_weights.pt": initial_hash})
            expected = torch.load(initial_dir / "initial_weights.pt", map_location="cpu", weights_only=True)
            data = MSLCCSourceDataset(root, protocol, "train", rate, seed)
            positive = [index for index, tile_id in enumerate(data.tile_ids) if tile_id in data.selected_by_tile]
            require(len(positive) == original_cfg["source_supervised_tiles"], "Supervised tile count differs")
            training = Subset(data, positive)
            validation = MSLCCSourceDataset(root, protocol, "val", rate, seed)
            folds, buffer = spatial_folds(validation, args.smoke)
            fold = "west" if args.phase == "screen" else "east"
            ids = folds[fold]
            rows = records.setdefault((direction, rate), {}).setdefault(seed, {})
            for arm in arms:
                config = {"arm": arm, "source_city": city, "seed": seed, "ratio": rate,
                          "label_hash": original_cfg["label_summary"]["mask_sha256"],
                          "protocol_sha256": queue["protocol_sha256"], "data_hashes": source_files,
                          "reference_checkpoint": seals[label]["weights_sha256"], "initial_weights_sha256": initial_hash,
                          "steps": 4 if args.smoke else min(original_cfg["steps"], SCREEN_STEPS)
                          if args.phase == "screen" else original_cfg["steps"],
                          "validation_indices": ids, "buffer_column": buffer}
                matched = None
                if arm == "endpoint":
                    learned_metadata = out / chosen["learned"] / "degrader.json"
                    matched = read_json(learned_metadata)["logits"]
                    config["learned_endpoint_sha256"] = sha256(learned_metadata)
                print(f"{direction}/{label} {arm} on {device}: {config['steps']} updates", flush=True)
                rows[arm] = fit_arm(out / arm, arm, config, training, Subset(validation, ids), device, expected, matched)
            exposures = [sum_column(out / arm / "train.csv", "labelled_pixels", config["steps"]) for arm in arms]
            require(len(set(exposures)) == 1, f"Training exposures differ: {direction}/{label}")
            write_json(args.out / "summary_partial.json", summarize(records, comparisons))
    write_json(args.out / "summary.json", summarize(records, comparisons))
    if args.phase == "screen":
        write_json(args.out / "selection.json", select(records))


if __name__ == "__main__":
    main()

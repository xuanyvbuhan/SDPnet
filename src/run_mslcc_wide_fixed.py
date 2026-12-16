"""Fit a near-capacity single expert with fixed degradation under the released MSLCC protocol."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import Subset

from run_mslcc_experiments import (
    MAIN_CONDITIONS, RELEASE, RECIPE, BoundedDegradation, MSLCCSourceDataset,
    batches, empty_scores, init_experts, inputs, summarize_scores, update_score, write_json,
)
from score_mslcc_robustness import corrupt
from score_mslcc_target import TargetWindows, verify_queue
from summarize_mslcc_release import describe, read_json, sha256
from summarize_project2_results import verify_scores
from train_project2_mslcc import IGNORE_INDEX


ROOT = Path(__file__).resolve().parents[1]
DIRECTIONS = ("b2m", "m2b")
COMPARE = ("fixed", "learned", "learned_local", "wide_dual_stream")
SOURCE_FILES = ("config.json", "weights.pt", "score_val.json", "train.csv", "initial_weights.pt")


def verify_mslcc_files(root, protocol_path):
    manifest = protocol_path.with_name("mslcc_dataset_manifest.json")
    for entry in read_json(manifest)["files"]:
        path = root / entry["relative_path"]
        if sha256(path) != entry["sha256"]:
            raise ValueError(f"Dataset checksum changed: {path}")


def fit(model, degrad, dataset, config, device, steps, path):
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["expert_lr"],
                                  weight_decay=config["weight_decay"])
    seen = 0
    with path.open("x", newline="", encoding="utf-8") as stream:
        log = csv.writer(stream)
        log.writerow(("step", "labelled_pixels", "loss"))
        for step, batch in enumerate(batches(dataset, config["batch_size"], device, config["seed"]), 1):
            optical, sar, target = inputs(batch, device)
            labelled = int((target != IGNORE_INDEX).sum().item())
            if labelled == 0:
                raise ValueError("Empty supervised batch")
            seen += labelled
            torch.manual_seed(config["seed"] * 100_000 + step)
            optical, sar = degrad(optical, sar)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(optical, sar)[0], target, ignore_index=IGNORE_INDEX)
            loss.backward()
            optimizer.step()
            value = loss.item()
            if not math.isfinite(value):
                raise ValueError(f"Non-finite loss on step {step}")
            log.writerow((step, labelled, value))
            if step % 500 == 0 or step == steps:
                stream.flush()
                print(f"  expert {step}/{steps}", flush=True)
            if step == steps:
                return seen
    raise ValueError(f"Training data exhausted before {steps} updates")


@torch.inference_mode()
def score(model, data, city, device, batch_size):
    model.eval()
    scores = empty_scores(("wide_fixed",), MAIN_CONDITIONS)
    for batch in batches(data, batch_size, device):
        optical, sar, target = inputs(batch, device)
        for name, o_area, s_area in MAIN_CONDITIONS:
            if name == "clean":
                o, s, mask = optical, sar, None
            else:
                kind = "dual_box" if o_area and s_area else "optical_box" if o_area else "sar_box"
                o, s, mask = corrupt(optical, sar, batch["tile"], city, kind, o_area or s_area)
            predictions = model(o, s)[0].argmax(1)
            update_score(scores[name]["wide_fixed"], predictions, target, mask)
    return summarize_scores(scores)


def score_record(model, data, city, device, batch_size, checkpoint, split, sealed_score):
    results = score(model, data, city, device, batch_size)
    supports = verify_scores(results, f"{city}/{split}/wide_fixed")
    if sealed_score is not None:
        for (condition, region), support in supports.items():
            reference = sealed_score["scores"][condition]["wide_dual_stream"][region]
            if support != [sum(row) for row in reference["confusion_matrix"]]:
                raise ValueError(f"Scoring pixel support changed for {city}/{condition}/{region}")
    return {"city": city, "tiles": len(data), "split": split,
            "checkpoint_sha256": sha256(checkpoint), "scores": results}


def train_job(folder, original, dataset_root, protocol, args):
    base_config = read_json(original / "config.json")
    if base_config["wide_widths"] != RECIPE["wide_widths"]:
        raise ValueError(f"Width differs from released configuration: {original}")
    device = torch.device(args.device)
    steps = 12 if args.smoke else base_config["steps"]
    folder.mkdir(exist_ok=False)
    degrader = BoundedDegradation(1, mode="fixed").to(device)
    inherited = ("ratio", "seed", "root", "protocol", "source_city", "target_city", "protocol_sha256",
                 "dataset_manifest_sha256", "model_sha256", "loader_sha256", "wide_widths", "label_summary",
                 "batch_size", "expert_lr", "weight_decay", "source_supervised_tiles")
    config = {**{key: base_config[key] for key in inherited}, "steps": steps, "device": str(device),
              "smoke": args.smoke, "amp": False, "torch": torch.__version__, "threads": args.threads,
              "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
              "comparison_config": str(original / "config.json"),
              "comparison_config_sha256": sha256(original / "config.json"),
              "comparison_weights_sha256": sha256(original / "weights.pt"),
              "single_expert_code_sha256": sha256(Path(__file__)),
              "fixed_strength": degrader.strengths().detach().tolist(),
              "checkpoint_rule": "fixed final step; comparator specified after prior target results"}
    write_json(folder / "config.json", config)
    rate, seed = config["ratio"], config["seed"]
    data = MSLCCSourceDataset(dataset_root, protocol, "train", rate, seed)
    selected = [i for i, tile_id in enumerate(data.tile_ids) if tile_id in data.selected_by_tile]
    if len(selected) != base_config["source_supervised_tiles"]:
        raise ValueError("Source tile count differs from the released control")
    model = init_experts(seed, device)["wide_dual_stream"]
    initial_state = {key: weight.detach().cpu().clone() for key, weight in model.state_dict().items()}
    torch.save(initial_state, folder / "initial_weights.pt")
    seen = fit(model, degrader, Subset(data, selected), config, device, steps, folder / "train.csv")
    del data
    if not args.smoke and seen != read_json(original / "training_summary.json")["supervised_pixels_consumed"]:
        raise ValueError("Number of labels consumed differs from the released control")
    checkpoint = folder / "weights.pt"
    torch.save(model.state_dict(), checkpoint)
    val = MSLCCSourceDataset(dataset_root, protocol, "val", rate, seed,
                             max_tiles=24 if args.smoke else None)
    anchor = None if args.smoke else read_json(original / "score_val.json")
    record = score_record(model, val, protocol["source_city"], device, args.batch_size, checkpoint, "val", anchor)
    record["supervised_pixels_consumed"] = seen
    write_json(folder / "score_val.json", record)


def comparisons(out, direction, jobs, original):
    contrasts = {}
    for rate in sorted({float(job["ratio"]) for job in jobs}, reverse=True):
        by_arm = {}
        for job in (job for job in jobs if float(job["ratio"]) == rate):
            name, seed = job["dir"], job["seed"]
            score_new = read_json(out / direction / name / "score_target.json")["scores"]
            score_base = read_json(original / name / "score_target.json")["scores"]
            for condition, entries in score_new.items():
                by_region = by_arm.setdefault(condition, {})
                for region, values in entries["wide_fixed"].items():
                    if values is None:
                        continue
                    bucket = by_region.setdefault(region, {})
                    for arm, value in {"wide_fixed": values, **{k: score_base[condition][k][region]
                                                                for k in COMPARE}}.items():
                        bucket.setdefault(arm, {})[seed] = value["miou"]
        contrasts[str(rate)] = {
            condition: {region: {
                "miou": {arm: describe(values) for arm, values in arms.items()},
                "paired_miou": {
                    f"wide_fixed_minus_{arm}": describe({seed: value - arms[arm][seed]
                                                        for seed, value in arms["wide_fixed"].items()})
                    for arm in COMPARE
                }} for region, arms in regions.items()}
            for condition, regions in by_arm.items()
        }
    return contrasts


def hashes_for_job(folder):
    return {name: sha256(folder / name) for name in SOURCE_FILES}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.threads < 1 or args.batch_size < 1:
        parser.error("Thread and batch counts must be positive")
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=args.resume)
    suites = {}
    for direction in DIRECTIONS[:1] if args.smoke else DIRECTIONS:
        source = ROOT / "main_results" / f"released_{direction}_20261203"
        queue, old_seals = verify_queue(source)
        dataset_root, protocol_path = Path(queue["root"]), Path(queue["protocol"])
        verify_mslcc_files(dataset_root, protocol_path)
        protocol = read_json(protocol_path)
        suites[direction] = (queue, old_seals, protocol, source)
    queue_file = args.out / "queue.json"
    planned_run = {"purpose": "post-hoc capacity and augmentation control",
                   "anchor_protocol_sha256": {d: suite[0]["protocol_sha256"] for d, suite in suites.items()},
                   "model_sha256": sha256(RELEASE / "model.py"), "script_sha256": sha256(Path(__file__)),
                   "smoke": args.smoke, "device": args.device, "threads": args.threads, "score_batch": args.batch_size,
                   "conditions": [list(case) for case in MAIN_CONDITIONS], "comparators": list(COMPARE),
                   "jobs": {d: suite[0]["jobs"][:1] if args.smoke else suite[0]["jobs"]
                            for d, suite in suites.items()}}
    if queue_file.exists():
        if planned_run != read_json(queue_file):
            raise ValueError("Planned run differs from the saved queue")
    else:
        write_json(queue_file, planned_run)
    seals = {}
    for direction, (queue, old_seals, protocol, source) in suites.items():
        (args.out / direction).mkdir(exist_ok=args.resume)
        for job in planned_run["jobs"][direction]:
            name = job["dir"]
            folder = args.out / direction / name
            if folder.exists():
                hashes = read_json(folder / "source_freeze.json")
                if hashes != hashes_for_job(folder):
                    raise ValueError(f"Saved source run changed: {folder}")
            else:
                pending = folder.with_name(f"{name}.working")
                suffix = 0
                while pending.exists():
                    suffix += 1
                    pending = folder.with_name(f"{name}.working_{suffix}")
                print(f"Training and validating {direction}/{name}", flush=True)
                train_job(pending, source / name, Path(queue["root"]), protocol, args)
                hashes = hashes_for_job(pending)
                write_json(pending / "source_freeze.json", hashes)
                pending.rename(folder)
            if read_json(folder / "config.json")["comparison_weights_sha256"] != old_seals[name]["weights_sha256"]:
                raise ValueError("Released comparator weights changed")
            seals[f"{direction}/{name}"] = hashes
    freeze_file = args.out / "source_freeze.json"
    if freeze_file.exists():
        if read_json(freeze_file) != seals:
            raise ValueError("Saved queue freeze differs from the individual runs")
    else:
        write_json(freeze_file, seals)
    if args.smoke:
        return
    summary = {}
    for direction, (queue, _, protocol, source) in suites.items():
        target = TargetWindows(Path(queue["root"]), protocol)
        device = torch.device(args.device)
        for job in queue["jobs"]:
            name = job["dir"]
            folder = args.out / direction / name
            for kind, digest in seals[f"{direction}/{name}"].items():
                if sha256(folder / kind) != digest:
                    raise ValueError(f"File changed since source freeze: {folder / kind}")
            checkpoint = folder / "weights.pt"
            target_score = folder / "score_target.json"
            if target_score.exists():
                saved = read_json(target_score)
                if saved["checkpoint_sha256"] != sha256(checkpoint) or saved["split"] != "target":
                    raise ValueError(f"Invalid saved target score: {target_score}")
                verify_scores(saved["scores"], f"{direction}/{name}/target")
                continue
            model = init_experts(job["seed"], device)["wide_dual_stream"]
            model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
            anchor = read_json(source / name / "score_target.json")
            record = score_record(model, target, protocol["target_city"], device, args.batch_size,
                                  checkpoint, "target", anchor)
            write_json(target_score, record)
            print(f"Scored {direction}/{name}: {100 * record['scores']['clean']['wide_fixed']['all']['miou']:.2f}",
                  flush=True)
        summary[direction] = comparisons(args.out, direction, queue["jobs"], source)
    write_json(args.out / "summary.json", summary)


if __name__ == "__main__":
    main()

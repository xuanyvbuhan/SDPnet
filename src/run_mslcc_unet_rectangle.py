"""Pair the rectangle-only recipe with the existing MSLCC U-Net initialization."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import Subset

from diagnose_mslcc_cutout_control import RectangleOnly
from run_mslcc_early_unet import EarlyUNet, score_and_save
from run_mslcc_wide_fixed import DIRECTIONS, MSLCCSourceDataset, ROOT, TargetWindows, fit, verify_mslcc_files, verify_queue
from run_mslcc_experiments import write_json
from summarize_mslcc_release import read_json, sha256
from summarize_project2_results import (
    EARLY_UNET, RECTANGLE, require, sum_column, verify_files, verify_rectangle_queue, verify_scores, verify_unet_queue,
)


class RectangleView(RectangleOnly):
    def forward(self, optical, sar):
        devices = [optical.device] if optical.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            return super().forward(optical, sar)


def score_anchor(record):
    return {"scores": {case: {"wide_dual_stream": regions} for case, regions in record["scores"].items()}}


def train(folder, original, config, dataset_root, protocol, args):
    device = torch.device(args.device)
    model = EarlyUNet().to(device)
    model.load_state_dict(torch.load(original / "initial_weights.pt", map_location=device, weights_only=True))
    rate, seed = config["ratio"], config["seed"]
    data = MSLCCSourceDataset(dataset_root, protocol, "train", rate, seed)
    windows = [i for i, tile in enumerate(data.tile_ids) if tile in data.selected_by_tile]
    degrader = RectangleView(1, "fixed").to(device)
    fit(model, degrader, Subset(data, windows), config, device, config["steps"], folder / "train.csv")
    torch.save(model.state_dict(), folder / "weights.pt")
    val = MSLCCSourceDataset(dataset_root, protocol, "val", rate, seed, max_tiles=12 if args.smoke else None)
    original_val = None if args.smoke else score_anchor(read_json(original / "clean" / "score_val.json"))
    score_and_save(folder, val, model, protocol["source_city"], device, "val", original_val)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    source_files = ("config.json", "train.csv", "weights.pt", "score_val.json")
    manifest_paths = (Path(__file__), EARLY_UNET / "queue.json", EARLY_UNET / "pre_target_freeze.json",
                      RECTANGLE / "queue.json", Path(__file__).with_name("diagnose_mslcc_cutout_control.py"))
    manifest = {"purpose": "Early fusion U-Net with the same zero-filled rectangle events as the wide expert",
                "smoke": args.smoke, "device": args.device, "threads": args.threads, "torch": str(torch.__version__),
                "hashes": {str(path): sha256(path) for path in manifest_paths}}
    args.out.mkdir(parents=True, exist_ok=True)
    queue_path = args.out / "queue.json"
    if queue_path.exists():
        require(read_json(queue_path) == manifest, "Rectangle U-Net queue differs")
    else:
        write_json(queue_path, manifest)

    suites, seals = {}, {}
    for direction in (DIRECTIONS[:1] if args.smoke else DIRECTIONS):
        release = ROOT / "main_results" / f"released_{direction}_20261203"
        queue, _ = verify_queue(release)
        unet_seals = verify_unet_queue(direction, queue)
        _, wide_rectangle, _ = verify_rectangle_queue(direction, queue)
        root, protocol_file = Path(queue["root"]), Path(queue["protocol"])
        verify_mslcc_files(root, protocol_file)
        protocol = read_json(protocol_file)
        jobs = queue["jobs"][:1] if args.smoke else queue["jobs"]
        suites[direction] = (root, protocol, jobs)
        (args.out / direction).mkdir(exist_ok=True)
        for job in jobs:
            key = f"{direction}/{job['dir']}"
            run, original = args.out / key, EARLY_UNET / key
            initial_seal = read_json(original / "source_freeze.json")
            require(unet_seals[key] == sha256(original / "source_freeze.json"), f"U-Net seal changed: {key}")
            verify_files(original, initial_seal["files"])
            config = read_json(original / "config.json")
            config.update({"steps": 4 if args.smoke else config["steps"], "original_source_freeze": unet_seals[key],
                           "initial_weights_sha256": initial_seal["files"]["initial_weights.pt"],
                           "wide_rectangle_source_freeze": wide_rectangle[key]})
            if not run.exists():
                work = run.with_name(f".{run.name}.work")
                counter = 1
                while work.exists():
                    work = run.with_name(f".{run.name}.work{counter}")
                    counter += 1
                work.mkdir()
                print(f"Train U-Net rectangle {key}", flush=True)
                write_json(work / "config.json", config)
                train(work, original, config, root, protocol, args)
                write_json(work / "source_freeze.json", {file: sha256(work / file) for file in source_files})
                work.rename(run)
            seal = run / "source_freeze.json"
            verify_files(run, read_json(seal))
            used = sum_column(run / "train.csv", "labelled_pixels", config["steps"])
            require(read_json(run / "config.json") == config and (args.smoke or used == config["label_summary"]["selected_pixels"]),
                    f"Rectangle U-Net training differs: {key}")
            seals[key] = sha256(seal)
    write_json(args.out / "pre_target_freeze.json", seals)
    if args.smoke:
        return

    device = torch.device(args.device)
    targets = {}
    for direction, (root, protocol, jobs) in suites.items():
        target = TargetWindows(root, protocol)
        for job in jobs:
            key = f"{direction}/{job['dir']}"
            run, original = args.out / key, EARLY_UNET / key
            file = original / "clean" / "score_target.json"
            require(seals[key] == sha256(run / "source_freeze.json"), f"Source freeze changed: {key}")
            anchor = read_json(file)
            score_path = run / "score_target.json"
            if not score_path.exists():
                model = EarlyUNet().to(device)
                model.load_state_dict(torch.load(run / "weights.pt", map_location=device, weights_only=True))
                score_and_save(run, target, model, protocol["target_city"], device, "target", score_anchor(anchor))
            record = read_json(score_path)
            require(record["split"] == "target" and record["city"] == protocol["target_city"]
                    and record["tiles"] == anchor["tiles"] == len(target)
                    and set(record["scores"]) == set(anchor["scores"])
                    and record["checkpoint_sha256"] == sha256(run / "weights.pt"), f"Rectangle U-Net score differs: {key}")
            verify_scores({case: {"rectangle": row, "clean": anchor["scores"][case]}
                           for case, row in record["scores"].items()}, key)
            targets[key] = sha256(score_path)
    write_json(args.out / "summary.json", {"target_score_sha256": targets})


if __name__ == "__main__":
    main()

"""Compare rectangle-only training with the wide MSLCC controls on source validation."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import Subset

from run_mslcc_wide_fixed import (
    BoundedDegradation, DIRECTIONS, MAIN_CONDITIONS, MSLCCSourceDataset, RELEASE, ROOT,
    fit, init_experts, read_json, score_record, sha256, verify_mslcc_files, verify_queue, write_json,
)
from summarize_mslcc_release import SEEDS, describe
from summarize_project2_results import require, verify_files


class RectangleOnly(BoundedDegradation):
    def forward(self, optical, sar):
        batch = optical.shape[0]
        draws = (batch, 1, 1, 1)
        active = torch.rand(draws, device=optical.device) >= self.clean_probability
        modality = torch.randint(3, draws, device=optical.device)
        optical_mask = self._rectangle(optical) & active & (modality != 1)
        sar_mask = self._rectangle(sar) & active & (modality != 0)
        return optical.masked_fill(optical_mask, 0.), sar.masked_fill(sar_mask, 0.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device(args.device)
    directions = DIRECTIONS[:1] if args.smoke else DIRECTIONS
    seeds = SEEDS[:1] if args.smoke else SEEDS
    controls = ROOT / "ablations" / "mslcc_wide_fixed_20261204"
    anchor = read_json(controls / "source_freeze.json")
    args.out.mkdir(parents=True, exist_ok=False)
    queue = {
        "purpose": "source-validation exploration after previous target scores",
        "rate": .01, "seeds": seeds, "directions": directions,
        "conditions": [condition for condition, *_ in MAIN_CONDITIONS],
        "train_degradation": "reuse the event shape, modality and clean probability; always zero-fill inside the rectangle",
        "device": args.device, "torch": str(torch.__version__), "smoke": args.smoke,
        "released_model_sha256": sha256(RELEASE / "model.py"),
        "code_sha256": sha256(Path(__file__)),
        "fit_function_sha256": sha256(Path(__file__).with_name("run_mslcc_wide_fixed.py")),
        "reference_freeze_sha256": sha256(controls / "source_freeze.json"),
    }
    write_json(args.out / "queue.json", queue)
    differences = {}
    for direction in directions:
        (args.out / direction).mkdir()
        original = ROOT / "main_results" / f"released_{direction}_20261203"
        schedule, original_seals = verify_queue(original)
        data_root, protocol_path = Path(schedule["root"]), Path(schedule["protocol"])
        verify_mslcc_files(data_root, protocol_path)
        protocol = read_json(protocol_path)
        outcomes = {}
        for seed in seeds:
            name = f"1p0_s{seed}"
            fixed = controls / direction / name
            seal = anchor[f"{direction}/{name}"]
            verify_files(fixed, seal)
            config = read_json(fixed / "config.json")
            require(config["comparison_weights_sha256"] == original_seals[name]["weights_sha256"],
                    f"Anchor changed: {direction}/{name}")
            out = args.out / direction / name
            out.mkdir()
            steps = 4 if args.smoke else config["steps"]
            write_json(out / "config.json", {**config, "steps": steps, "device": args.device,
                                              "smoke": args.smoke, "augmentation": queue["train_degradation"]})
            source = MSLCCSourceDataset(data_root, protocol, "train", .01, seed)
            subset = [i for i, tile_id in enumerate(source.tile_ids) if tile_id in source.selected_by_tile]
            val = MSLCCSourceDataset(data_root, protocol, "val", .01, seed,
                                     max_tiles=12 if args.smoke else None)
            model = init_experts(seed, device)["wide_dual_stream"]
            init = torch.load(fixed / "initial_weights.pt", weights_only=True, map_location=device)
            model.load_state_dict(init)
            deg = RectangleOnly(1, "fixed").to(device)
            print(f"{direction}/{name} rectangle-only training", flush=True)
            exposure = fit(model, deg, Subset(source, subset), config, device, steps, out / "train.csv")
            checkpoint = out / "weights.pt"
            torch.save(model.state_dict(), checkpoint)
            anchor_val = read_json(original / name / "score_val.json")
            fixed_val = read_json(fixed / "score_val.json")
            scored = score_record(model, val, protocol["source_city"], device, 24, checkpoint, "val",
                                  None if args.smoke else anchor_val)
            scored["scores"] = {k: {"rectangle_only": v["wide_fixed"]} for k, v in scored["scores"].items()}
            scored["supervised_pixels_consumed"] = exposure
            write_json(out / "score_val.json", scored)
            files = ("config.json", "weights.pt", "score_val.json", "train.csv")
            write_json(out / "source_freeze.json", {x: sha256(out / x) for x in files})
            if args.smoke:
                continue
            require(exposure == fixed_val["supervised_pixels_consumed"], f"Label count changed: {direction}/{name}")
            outcomes[seed] = {condition: (
                scored["scores"][condition]["rectangle_only"]["all"]["miou"],
                fixed_val["scores"][condition]["wide_fixed"]["all"]["miou"],
                anchor_val["scores"][condition]["wide_dual_stream"]["all"]["miou"],
            ) for condition in queue["conditions"]}
        if outcomes:
            differences[direction] = {case: {
                "recipe_minus_rectangle": describe({seed: rows[case][1] - rows[case][0]
                                                    for seed, rows in outcomes.items()}),
                "rectangle_minus_clean": describe({seed: rows[case][0] - rows[case][2]
                                                    for seed, rows in outcomes.items()}),
                "all_miou": {key: describe({seed: rows[case][i] for seed, rows in outcomes.items()})
                             for i, key in enumerate(("rectangle", "recipe", "clean_train"))},
            } for case in queue["conditions"]}
    write_json(args.out / "summary.json", differences)


if __name__ == "__main__":
    main()

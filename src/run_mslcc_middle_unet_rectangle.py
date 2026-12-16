"""Reimplement Güneş (Land 2026, §3.5.1) under the frozen 1% MSLCC protocol."""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean, stdev

import torch
from torch import nn
from torch.utils.data import Subset

from run_mslcc_croma import evaluation_views
from run_mslcc_early_unet import EarlyUNet, WIDTHS, double_conv
from run_mslcc_experiments import batches, empty_scores, inputs, summarize_scores, update_score, write_json
from run_mslcc_unet_rectangle import RectangleView
from run_mslcc_wide_fixed import DIRECTIONS, MSLCCSourceDataset, ROOT, TargetWindows, fit, verify_mslcc_files
from summarize_mslcc_release import read_json, sha256
from summarize_project2_results import require, verify_files
from train_project2_mslcc import set_seed


PAPER = "10.3390/land15071289"
ANCHOR = ROOT / "baselines/mslcc_early_unet_rectangle_frozen"
SEEDS = (123, 456, 789)
CASES = ("clean", "optical_box_50")


class MiddleUNet(EarlyUNet):
    def __init__(self):
        super().__init__()
        self.encoders = nn.ModuleList(
            nn.ModuleList(double_conv(i, o) for i, o in zip((channels, *WIDTHS[:-1]), WIDTHS, strict=True))
            for channels in (4, 1)
        )
        self.projections = nn.ModuleList(
            nn.Sequential(nn.Conv2d(2 * width, width, 1, bias=False),
                          nn.BatchNorm2d(width), nn.ReLU(inplace=True))
            for width in WIDTHS
        )

    def forward(self, optical, sar):
        features = []
        for level, projection in enumerate(self.projections):
            if level:
                optical, sar = self.pool(optical), self.pool(sar)
            optical, sar = self.encoders[0][level](optical), self.encoders[1][level](sar)
            features.append(projection(torch.cat((optical, sar), dim=1)))
        x = features.pop()
        for skip, up, decode in zip(reversed(features), self.upsamplers, self.decoders, strict=True):
            x = decode(torch.cat((up(x), skip), dim=1))
        return self.classifier(x), None


@torch.inference_mode()
def score(model, data, device, reference):
    model.eval()
    raw = empty_scores(("middle_unet",), ((name, None, None) for name in CASES))
    for batch in batches(data, 24, device):
        optical, sar, target = inputs(batch, device)
        (clean, zero, _), damaged = evaluation_views(optical, sar, batch, data.city)
        for name, view, mask in zip(CASES, (clean, zero), (None, damaged), strict=True):
            labels = model(view, sar)[0].argmax(dim=1)
            update_score(raw[name]["middle_unet"], labels, target, mask)
    result = {case: entries["middle_unet"] for case, entries in summarize_scores(raw).items()}
    for case, regions in result.items():
        for region, values in regions.items():
            if region == "routing":
                continue
            expected = reference["scores"][case][region]["confusion_matrix"]
            actual = values["confusion_matrix"]
            require(list(map(sum, actual)) == list(map(sum, expected)), f"Target support differs: {case}/{region}")
    return result


def summarize(metrics):
    matrix = metrics["confusion_matrix"]
    rows = list(map(sum, matrix))
    aa = mean(matrix[i][i] / support for i, support in enumerate(rows))
    return {key: 100 * value for key, value in (("oa", metrics["oa"]), ("aa", aa), ("miou", metrics["miou"]))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    device = torch.device("cuda")
    torch.set_num_threads(4)
    source_paths = tuple(Path(__file__).with_name(name) for name in (
        "run_mslcc_early_unet.py", "run_mslcc_wide_fixed.py", "run_mslcc_unet_rectangle.py",
        "train_project2_mslcc.py", "run_mslcc_experiments.py", "run_mslcc_croma.py",
        "diagnose_mslcc_cutout_control.py", "score_mslcc_robustness.py", "score_mslcc_target.py"))
    source_paths += (Path(__file__), ROOT / "protocols/mslcc_dataset_manifest.json")
    plan = {
        "paper": PAPER, "rate": .01, "seeds": SEEDS, "directions": DIRECTIONS, "evaluation": CASES,
        "adaptation": "4 and 1 channels, 96x96, separate encoders; BN-ReLU 1x1 fusion at each scale",
        "training": "C3 random initialization, exact sparse masks, batches, label exposures, AdamW, "
                    "zero rectangle augmentation, CE training and fixed final update",
        "retrospective": True, "software": str(torch.__version__), "gpu": torch.cuda.get_device_name(device),
        "sha256": {str(path): sha256(path) for path in source_paths},
    }
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "plan.json", plan)

    suites = {}
    for direction in DIRECTIONS:
        anchor = ROOT / "main_results" / f"released_{direction}_20261203"
        queue = read_json(anchor / "queue.json")
        data_root, protocol_file = Path(queue["root"]), Path(queue["protocol"])
        require(queue["protocol_sha256"] == sha256(protocol_file), f"Protocol changed for {direction}")
        verify_mslcc_files(data_root, protocol_file)
        suites[direction] = (data_root, read_json(protocol_file), queue["protocol_sha256"])

    seals = {}
    for direction, (data_root, protocol, protocol_hash) in suites.items():
        for seed in SEEDS:
            key = f"{direction}/1p0_s{seed}"
            ref = ANCHOR / key
            source = args.out / key
            source.mkdir(parents=True)
            verify_files(ref, read_json(ref / "source_freeze.json"))
            config = read_json(ref / "config.json")
            require(config["seed"] == seed and config["ratio"] == .01
                    and config["protocol_sha256"] == protocol_hash, f"Anchor mismatch for {key}")
            data = MSLCCSourceDataset(data_root, protocol, "train", .01, seed)
            windows = [i for i, tile in enumerate(data.tile_ids) if tile in data.selected_by_tile]
            set_seed(seed)
            model = MiddleUNet().to(device)
            augmenter = RectangleView(1, "fixed").to(device)
            write_json(source / "config.json", config)
            print(f"Fitting {key}", flush=True)
            labelled = fit(model, augmenter, Subset(data, windows), config, device, config["steps"], source / "train.csv")
            require(labelled == config["label_summary"]["selected_pixels"], f"Label exposure changed for {key}")
            torch.save(model.state_dict(), source / "weights.pt")
            seals[key] = {name: sha256(source / name) for name in ("config.json", "train.csv", "weights.pt")}
            del data, model
    write_json(args.out / "pre_target_freeze.json", seals)

    summary = {}
    for direction, (data_root, protocol, _) in suites.items():
        target = TargetWindows(data_root, protocol)
        per_seed = {case: {} for case in CASES}
        for seed in SEEDS:
            key = f"{direction}/1p0_s{seed}"
            source = args.out / key
            verify_files(source, seals[key])
            model = MiddleUNet().to(device)
            model.load_state_dict(torch.load(source / "weights.pt", map_location=device, weights_only=True))
            reference = read_json(ANCHOR / key / "score_target.json")
            require(reference["city"] == target.city and reference["tiles"] == len(target), f"Grid differs for {key}")
            print(f"Scoring {key} on {len(target)} windows", flush=True)
            result = score(model, target, device, reference)
            write_json(source / "score_target.json", {
                "city": target.city, "tiles": len(target), "scores": result,
                "checkpoint_sha256": seals[key]["weights.pt"],
                "reference_sha256": sha256(ANCHOR / key / "score_target.json"),
            })
            for case in CASES:
                per_seed[case][str(seed)] = summarize(result[case]["all"])
            print(key, per_seed["optical_box_50"][str(seed)], flush=True)
            del model
        summary[direction] = {
            case: {
                "per_seed": records,
                "mean": {metric: mean(row[metric] for row in records.values()) for metric in ("oa", "aa", "miou")},
                "sample_std": {metric: stdev(row[metric] for row in records.values()) for metric in ("oa", "aa", "miou")},
            }
            for case, records in per_seed.items()
        }
    write_json(args.out / "summary.json", summary)


if __name__ == "__main__":
    main()


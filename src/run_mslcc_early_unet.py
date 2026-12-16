"""Evaluate an early-fusion U-Net under the frozen sparse-label MSLCC protocol."""

from __future__ import annotations

import argparse
import copy
import math
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import Subset

from run_mslcc_wide_fixed import (
    BoundedDegradation, DIRECTIONS, MAIN_CONDITIONS, MSLCCSourceDataset, RELEASE, ROOT, TargetWindows,
    fit, read_json, score_record, sha256, verify_mslcc_files, verify_queue, write_json,
)
from summarize_project2_results import METRICS, describe, require, verify_files
from train_project2_mslcc import set_seed


ARMS = ("clean", "fixed")
WIDTHS = (32, 64, 128, 256)
PAPER = "https://doi.org/10.3390/land15071289"


def double_conv(in_channels, out_channels):
    layers = []
    for channels in (in_channels, out_channels):
        layers.extend((nn.Conv2d(channels, out_channels, 3, padding=1, bias=False),
                       nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)))
    return nn.Sequential(*layers, nn.Dropout2d(.1))


class EarlyUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoders = nn.ModuleList(double_conv(incoming, outgoing)
                                      for incoming, outgoing in zip((5, *WIDTHS[:-1]), WIDTHS, strict=True))
        self.pool = nn.MaxPool2d(2)
        decoder_channels = list(zip(reversed(WIDTHS[1:]), reversed(WIDTHS[:-1]), strict=True))
        self.upsamplers = nn.ModuleList(nn.ConvTranspose2d(deep, skip, 2, stride=2)
                                        for deep, skip in decoder_channels)
        self.decoders = nn.ModuleList(double_conv(2 * skip, skip) for _, skip in decoder_channels)
        self.classifier = nn.Conv2d(WIDTHS[0], 4, 1)

    def forward(self, optical, sar):
        x = torch.cat((optical, sar), dim=1)
        features = [self.encoders[0](x)]
        for encoder in self.encoders[1:]:
            features.append(encoder(self.pool(features[-1])))
        x = features[-1]
        for skip, up, decode in zip(reversed(features[:-1]), self.upsamplers, self.decoders, strict=True):
            x = decode(torch.cat((up(x), skip), dim=1))
        return self.classifier(x), None


class FixedView(BoundedDegradation):
    def forward(self, optical, sar):
        devices = [optical.device] if optical.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            return super().forward(optical, sar)


@torch.inference_mode()
def complexity(model, device):
    operations = []

    def count_conv(layer, inputs, output):
        elements, channels = ((inputs[0].numel(), layer.out_channels) if isinstance(layer, nn.ConvTranspose2d)
                              else (output.numel(), layer.in_channels))
        operations.append(elements * (channels // layer.groups) * math.prod(layer.kernel_size))

    handles = [layer.register_forward_hook(count_conv) for layer in model.modules()
               if isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d))]
    model.eval()(*(torch.zeros((1, c, 96, 96), device=device) for c in (4, 1)))
    for handle in handles:
        handle.remove()
    return {"parameters": sum(p.numel() for p in model.parameters()), "conv_macs": sum(operations)}


def score_and_save(folder, data, model, city, device, split, anchor):
    checkpoint = folder / "weights.pt"
    result = score_record(model, data, city, device, 24, checkpoint, split, anchor)
    result["scores"] = {case: value["wide_fixed"] for case, value in result["scores"].items()}
    write_json(folder / f"score_{split}.json", result)
    print(f"{folder.parent.parent.name}/{folder.parent.name}/{folder.name} {split} complete", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("Thread count must be positive")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    suites = {}
    for direction in DIRECTIONS[:1] if args.smoke else DIRECTIONS:
        source = ROOT / "main_results" / f"released_{direction}_20261203"
        source_queue, old_seals = verify_queue(source)
        root, protocol_path = Path(source_queue["root"]), Path(source_queue["protocol"])
        verify_mslcc_files(root, protocol_path)
        jobs = source_queue["jobs"][:1] if args.smoke else source_queue["jobs"]
        suites[direction] = (source, old_seals, root, read_json(protocol_path), protocol_path, jobs)
    args.out.mkdir(parents=True, exist_ok=True)
    configuration = {
        "paper": PAPER, "description": "independent early-fusion U-Net adaptation; same sparse MSLCC protocol",
        "code_sha256": sha256(Path(__file__)), "release_model_sha256": sha256(RELEASE / "model.py"),
        "fit_score_code_sha256": sha256(Path(__file__).with_name("run_mslcc_wide_fixed.py")),
        "widths": list(WIDTHS), "dropout": .1, "device": args.device, "threads": args.threads,
        "torch": str(torch.__version__), "smoke": args.smoke, "arms": list(ARMS),
        "conditions": [case for case, *_ in MAIN_CONDITIONS],
        "directions": {d: {"jobs": spec[-1], "protocol_sha256": sha256(spec[-2])} for d, spec in suites.items()},
    }
    queue = args.out / "queue.json"
    if queue.exists():
        require(read_json(queue) == configuration, "U-Net queue differs from previous run")
    else:
        write_json(queue, configuration)
    source_seals = {}
    for direction, (source, old_seals, data_root, protocol, _, jobs) in suites.items():
        (args.out / direction).mkdir(exist_ok=True)
        for job in jobs:
            name, seed, rate = job["dir"], job["seed"], float(job["ratio"])
            anchor = source / name
            anchor_config = read_json(anchor / "config.json")
            folder = args.out / direction / name
            keys = ("batch_size", "weight_decay", "expert_lr", "label_summary")
            config = {**{key: anchor_config[key] for key in keys}, "seed": seed, "ratio": rate, "job": name,
                      "steps": 4 if args.smoke else anchor_config["steps"], "source": protocol["source_city"],
                      "protocol_sha256": anchor_config["protocol_sha256"], "anchor_seal": old_seals[name]}
            if not folder.exists():
                staging = folder.with_name(f"{name}.work")
                suffix = 1
                while staging.exists():
                    staging = folder.with_name(f"{name}.work{suffix}")
                    suffix += 1
                staging.mkdir()
                write_json(staging / "config.json", config)
                set_seed(seed)
                initial = EarlyUNet().to(device)
                torch.save(initial.state_dict(), staging / "initial_weights.pt")
                train = MSLCCSourceDataset(data_root, protocol, "train", rate, seed)
                ids = [i for i, tile in enumerate(train.tile_ids) if tile in train.selected_by_tile]
                validation = MSLCCSourceDataset(data_root, protocol, "val", rate, seed,
                                                max_tiles=12 if args.smoke else None)
                reference = None if args.smoke else read_json(anchor / "score_val.json")
                for arm in ARMS:
                    out = staging / arm
                    out.mkdir()
                    model = copy.deepcopy(initial)
                    deg = (FixedView(1, "fixed") if arm == "fixed" else BoundedDegradation(1, "off")).to(device)
                    print(f"Fit {direction}/{name}/{arm}", flush=True)
                    consumed = fit(model, deg, Subset(train, ids), config, device, config["steps"], out / "train.csv")
                    require(args.smoke or consumed == config["label_summary"]["selected_pixels"],
                            f"U-Net label exposure differs: {direction}/{name}/{arm}")
                    torch.save(model.state_dict(), out / "weights.pt")
                    score_and_save(out, validation, model, config["source"], device, "val", reference)
                files = [path for path in staging.rglob("*") if path.is_file()]
                write_json(staging / "source_freeze.json", {
                    "files": {file.relative_to(staging).as_posix(): sha256(file) for file in files},
                    "complexity": complexity(initial, device),
                })
                staging.rename(folder)
            require(read_json(folder / "config.json") == config, f"U-Net source configuration differs: {folder}")
            seal_file = folder / "source_freeze.json"
            verify_files(folder, read_json(seal_file)["files"])
            source_seals[f"{direction}/{name}"] = sha256(seal_file)
    write_json(args.out / "pre_target_freeze.json", source_seals)
    if args.smoke:
        return
    target_summary = {}
    for direction, (source, _, data_root, protocol, _, jobs) in suites.items():
        target = TargetWindows(data_root, protocol)
        rows = {}
        for job in jobs:
            name, seed, rate = job["dir"], job["seed"], job["ratio"]
            folder = args.out / direction / name
            anchor = read_json(source / name / "score_target.json")
            for arm in ARMS:
                run = folder / arm
                checkpoint = run / "weights.pt"
                report = run / "score_target.json"
                if not report.exists():
                    model = EarlyUNet().to(device)
                    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
                    score_and_save(run, target, model, protocol["target_city"], device, "target", anchor)
                result = read_json(report)
                require(result["checkpoint_sha256"] == sha256(checkpoint) and result["tiles"] == len(target),
                        f"U-Net target result differs: {direction}/{name}/{arm}")
                rows.setdefault(rate, {}).setdefault(seed, {})[arm] = result["scores"]
        target_summary[direction] = {rate: {case: {
            arm: {metric: describe({seed: run[arm][case]["all"][metric] for seed, run in items.items()})
                  for metric in METRICS} for arm in ARMS
        } for case in configuration["conditions"]} for rate, items in rows.items()}
    write_json(args.out / "summary.json", target_summary)


if __name__ == "__main__":
    main()

"""Score ImageNet-initialized SegFormer with sparse source masks and optical occlusion."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean, stdev

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from transformers import SegformerConfig, SegformerForSemanticSegmentation, __version__ as transformers_version

from run_mslcc_middle_unet_rectangle import ANCHOR, CASES, SEEDS, score, summarize
from run_mslcc_experiments import inputs, write_json
from run_mslcc_unet_rectangle import RectangleView
from run_mslcc_wide_fixed import DIRECTIONS, MSLCCSourceDataset, ROOT, TargetWindows, verify_mslcc_files
from summarize_mslcc_release import read_json, sha256
from summarize_project2_results import require, verify_files
from train_project2_mslcc import IGNORE_INDEX, set_seed


DEVICE = torch.device("cuda")
EPOCHS = 4
BATCH = 16
ENCODER_LR = 1e-4
HEAD_LR = 1e-3


class MultimodalSegFormer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.model = SegformerForSemanticSegmentation(config)

    def forward(self, optical, sar):
        pixels = torch.cat((optical, sar), dim=1)
        logits = self.model(pixel_values=pixels).logits
        return (F.interpolate(logits, size=pixels.shape[-2:], mode="bilinear", align_corners=False),)


def initialize(model, official_weights):
    name = "segformer.encoder.patch_embeddings.0.proj.weight"
    rgb = official_weights[name]
    projection = rgb.new_zeros((rgb.shape[0], 5, *rgb.shape[2:]))
    # MSLCC stores blue, green, red, NIR, then the input adapter appends SAR.
    projection[:, :3] = rgb[:, (2, 1, 0)]
    encoder = {key: weight for key, weight in official_weights.items() if key.startswith("segformer.")}
    encoder[name] = projection
    missing, unexpected = model.model.load_state_dict(encoder, strict=False)
    require(not unexpected and all(key.startswith("decode_head.") for key in missing), "Unexpected encoder keys")


def fit(model, data, val, val_reference, seed, folder, expected_labels):
    augment = RectangleView(1, "fixed").to(DEVICE)
    optimizer = torch.optim.AdamW(
        [{"params": model.model.segformer.parameters(), "lr": ENCODER_LR},
         {"params": model.model.decode_head.parameters(), "lr": HEAD_LR}],
        weight_decay=.01,
    )
    best = -1.0
    selection = {}
    step = 0
    with (folder / "training.csv").open("x", newline="", encoding="utf-8") as handle:
        log = csv.writer(handle)
        log.writerow(("epoch", "step", "labelled_pixels", "loss"))
        for epoch in range(1, EPOCHS + 1):
            model.train()
            loader = DataLoader(data, batch_size=BATCH, shuffle=True, pin_memory=True,
                                generator=torch.Generator().manual_seed(seed + epoch - 1))
            seen = 0
            for batch in loader:
                step += 1
                optical, sar, target = inputs(batch, DEVICE)
                labelled = int(target.ne(IGNORE_INDEX).sum())
                seen += labelled
                torch.manual_seed(seed * 100_000 + step)
                optical, sar = augment(optical, sar)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits, = model(optical, sar)
                    loss = F.cross_entropy(logits, target, ignore_index=IGNORE_INDEX)
                require(bool(loss.isfinite()), f"Non-finite loss at update {step}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                optimizer.step()
                log.writerow((epoch, step, labelled, float(loss.detach())))
            require(seen == expected_labels, f"Label exposure differs at epoch {epoch}")
            handle.flush()
            validation = score(model, val, DEVICE, val_reference)
            write_json(folder / f"validation_{epoch}.json", validation)
            metric = validation["optical_box_50"]["all"]["miou"]
            print(f"  epoch {epoch}/{EPOCHS}: source-validation mIoU {100*metric:.2f}, {seen} label pixels",
                  flush=True)
            if metric > best:
                best = metric
                torch.save(model.state_dict(), folder / "weights.pt")
                selection = {"epoch": epoch, "source_val_occluded_miou": metric}
    write_json(folder / "selection.json", selection)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("official", type=Path)
    parser.add_argument("--variant", choices=("b2", "b4"), default="b2")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    config_file = args.official / "config.json"
    weights_file = args.official / "pytorch_model.bin"
    config = SegformerConfig.from_json_file(config_file)
    depths = {"b2": [3, 4, 6, 3], "b4": [3, 8, 27, 3]}
    require(list(config.depths) == depths[args.variant], "Checkpoint config differs from the selected variant")
    config.num_labels = 4
    config.num_channels = 5
    official = torch.load(weights_file, map_location="cpu", weights_only=True)
    args.out.mkdir(parents=True, exist_ok=False)
    plan = {
        "paper": "10.48550/arXiv.2105.15203",
        "mslcc_precedent": "10.3390/land15071289",
        "weights": f"nvidia/mit-{args.variant} ImageNet-1K",
        "revision": (args.official / "revision.txt").read_text().strip(),
        "official_config_sha256": sha256(config_file), "official_weights_sha256": sha256(weights_file),
        "input": "B02, B03, B04, B08, SAR; expand ImageNet RGB stem with zero NIR and SAR kernels",
        "decoder": "randomly initialized four-class SegFormer head",
        "selection": "highest 50%-occlusion mIoU on dense source validation, tie: earliest epoch",
        "rate": .01, "directions": DIRECTIONS, "seeds": SEEDS, "cases": CASES,
        "epochs": EPOCHS, "batch": BATCH, "optimizer": "AdamW", "lr": [ENCODER_LR, HEAD_LR],
        "weight_decay": .01, "clip_grad": 5., "train_precision": "BF16 autocast", "eval_precision": "FP32",
        "transformers": transformers_version, "torch": str(torch.__version__), "retrospective": True,
        "train_augmentation": "same rectangle augmentation family as early fusion U-Net",
        "sha256": {name: sha256(Path(__file__).with_name(name)) for name in (
            Path(__file__).name, "run_mslcc_middle_unet_rectangle.py", "run_mslcc_unet_rectangle.py",
            "train_project2_mslcc.py", "run_mslcc_experiments.py", "score_mslcc_robustness.py",
            "run_mslcc_croma.py", "diagnose_mslcc_cutout_control.py", "score_mslcc_target.py")},
    }
    write_json(args.out / "plan.json", plan)
    suites = {}
    for direction in DIRECTIONS:
        anchor = ROOT / "main_results" / f"released_{direction}_20261203"
        queue = read_json(anchor / "queue.json")
        data_root, protocol_file = Path(queue["root"]), Path(queue["protocol"])
        require(sha256(protocol_file) == queue["protocol_sha256"], f"Protocol changed for {direction}")
        verify_mslcc_files(data_root, protocol_file)
        suites[direction] = (data_root, read_json(protocol_file), queue["protocol_sha256"])

    seals = {}
    for direction, (data_root, protocol, protocol_hash) in suites.items():
        for seed in SEEDS:
            key = f"{direction}/1p0_s{seed}"
            anchor = ANCHOR / key
            verify_files(anchor, read_json(anchor / "source_freeze.json"))
            ref_config = read_json(anchor / "config.json")
            require(ref_config["seed"] == seed and ref_config["ratio"] == .01
                    and ref_config["protocol_sha256"] == protocol_hash, f"Protocol or mask changed for {key}")
            source = args.out / key
            source.mkdir(parents=True)
            write_json(source / "source_mask.json", ref_config["label_summary"])
            train = MSLCCSourceDataset(data_root, protocol, "train", .01, seed)
            windows = [i for i, tile in enumerate(train.tile_ids) if tile in train.selected_by_tile]
            val = MSLCCSourceDataset(data_root, protocol, "val", .01, seed)
            set_seed(seed)
            model = MultimodalSegFormer(config)
            initialize(model, official)
            print(f"Training {key}", flush=True)
            fit(model.to(DEVICE), Subset(train, windows), val, read_json(anchor / "score_val.json"), seed, source,
                ref_config["label_summary"]["selected_pixels"])
            seals[key] = {path.name: sha256(path) for path in source.iterdir() if path.is_file()}
            del train, val, model
    write_json(args.out / "pre_target_freeze.json", seals)

    summary = {}
    for direction, (data_root, protocol, _) in suites.items():
        target = TargetWindows(data_root, protocol)
        by_case = {case: {} for case in CASES}
        for seed in SEEDS:
            key = f"{direction}/1p0_s{seed}"
            folder = args.out / key
            verify_files(folder, seals[key])
            model = MultimodalSegFormer(config).to(DEVICE)
            model.load_state_dict(torch.load(folder / "weights.pt", map_location=DEVICE, weights_only=True))
            anchor = ANCHOR / key / "score_target.json"
            reference = read_json(anchor)
            require(reference["city"] == target.city and reference["tiles"] == len(target), f"Grid differs for {key}")
            print(f"Scoring {key} at {len(target)} windows", flush=True)
            result = score(model, target, DEVICE, reference)
            write_json(folder / "score_target.json", {"city": target.city, "tiles": len(target), "scores": result,
                       "checkpoint_sha256": seals[key]["weights.pt"], "reference_sha256": sha256(anchor)})
            for case, records in by_case.items():
                records[str(seed)] = summarize(result[case]["all"])
            print(key, by_case["optical_box_50"][str(seed)], flush=True)
            del model
        summary[direction] = {
            case: {
                "per_seed": records,
                "mean": {metric: mean(row[metric] for row in records.values()) for metric in ("oa", "aa", "miou")},
                "sample_std": {metric: stdev(row[metric] for row in records.values()) for metric in ("oa", "aa", "miou")},
            } for case, records in by_case.items()
        }
    write_json(args.out / "summary.json", summary)


if __name__ == "__main__":
    main()


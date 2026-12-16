"""Train the released two-expert model on MSLCC and score the frozen checkpoints."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from evaluate_project2_corruptions import _sha256
from train_project2_mslcc import (
    CLASS_NAMES, IGNORE_INDEX, MSLCCSourceDataset, N_CLASSES,
    _city_path, _confusion_matrix, _decode_labels, _open_memmap, _raster_window,
    metrics_from_confusion, set_seed,
)

RELEASE = Path(__file__).resolve().parent.parent / "model_release_20261203"
sys.path.insert(0, str(RELEASE))
from model import BoundedDegradation, LocalExpertRiskRouter, ModalityStage, SegmentationExpert, _block, _up


RECIPE = {
    "widths": [16, 32, 64],
    "wide_widths": [22, 45, 90],
    "batch_size": 2,
    "expert_lr": 0.001,
    "router_lr": 0.001,
    "weight_decay": 0.0001,
    "rank_temperature": 1.0,
    "rank_weight": 0.2,
    "strength_prior_weight": 0.01,
    "corruption_seed": 9303,
}
ROUTERS = {
    "fixed_global": ("fixed", "global", 0.2, ()),
    "fixed_local": ("fixed", "local", 0.2, ()),
    "learned_global": ("learned", "global", 0.2, ()),
    "learned_local": ("learned", "local", 0.2, ()),
    "learned_local_no_rank": ("learned", "local", 0.0, ()),
    "learned_local_no_disagreement": ("learned", "local", 0.2, (4,)),
    "learned_local_no_quality": ("learned", "local", 0.2, (6, 7)),
    "matched_local": ("matched", "local", 0.2, ()),
}
MAIN_CONDITIONS = (("clean", 0., 0.), ("optical_box_50", 0.5, 0.),
                   ("sar_box_50", 0., 0.5), ("dual_box_25", 0.25, 0.25))


class SingleStream(nn.Module):
    """Use the released stages and decoder with a single input stream."""
    def __init__(self, name):
        super().__init__()
        self.name = name
        channels = {"optical_only": 4, "sar_only": 1, "early_concat": 5}[name]
        w1, w2, w3 = RECIPE["widths"]
        self.stages = nn.ModuleList(ModalityStage(a, b, name != "sar_only") for a, b in
                                    ((channels, w1), (w1, w2), (w2, w3)))
        self.decode2, self.decode1 = _block(w3 + w2, w2), _block(w2 + w1, w1)
        self.head = nn.Sequential(_block(w1, w1), nn.Conv2d(w1, N_CLASSES, 1))

    def forward(self, optical, sar):
        x = {"optical_only": optical, "sar_only": sar,
             "early_concat": None}[self.name]
        if x is None:
            x = torch.cat((optical, sar), dim=1)
        a = self.stages[0](x)
        b = self.stages[1](a)
        c = self.stages[2](b)
        d2 = self.decode2(torch.cat((_up(c, b.shape[-2:]), b), 1))
        d1 = self.decode1(torch.cat((_up(d2, a.shape[-2:]), a), 1))
        return _up(self.head(d1), x.shape[-2:]), None


class CountryWindows(Dataset):
    """Read target annotations only during explicit target scoring."""
    def __init__(self, root, protocol):
        self.city = protocol["target_city"]
        shape = tuple(protocol["audits"][self.city]["shape"])
        self.optical = _open_memmap(_city_path(root, self.city, "image", "s2"))
        self.sar = _open_memmap(_city_path(root, self.city, "image", "s1"))
        self.labels = _decode_labels(_open_memmap(_city_path(root, self.city, "annotation")))
        self.stats = protocol["normalization"]["stats"]
        self.tiles = [dict(tile, spatial_shape=shape) for tile in protocol["target_tiles"]]

    def __len__(self):
        return len(self.tiles)

    def __getitem__(self, i):
        tile = self.tiles[i]
        y0, y1, x0, x1 = (tile[key] for key in ("y0", "y1", "x0", "x1"))
        norm = MSLCCSourceDataset._normalize
        return {
            "optical": torch.from_numpy(norm(_raster_window(self.optical, tile), self.stats["s2"])),
            "sar": torch.from_numpy(norm(_raster_window(self.sar, tile), self.stats["s1"])),
            "target": torch.from_numpy(self.labels[y0:y1, x0:x1].copy()),
            "tile": tile,
        }


def write_json(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    pending.replace(path)


def batches(data, batch_size, device, seed=None):
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    return DataLoader(data, batch_size=batch_size, shuffle=seed is not None, generator=generator,
                      pin_memory=device.type == "cuda", drop_last=seed is not None)


def inputs(batch, device):
    return tuple(batch[key].to(device, non_blocking=True) for key in ("optical", "sar", "target"))


def init_experts(seed, device):
    set_seed(seed)
    default = SegmentationExpert(4, 1, N_CLASSES, RECIPE["widths"]).to(device)
    experts = {name: copy.deepcopy(default) for name in ("reference", "fixed", "learned", "matched")}
    experts["wide_dual_stream"] = SegmentationExpert(4, 1, N_CLASSES, RECIPE["wide_widths"]).to(device)
    experts.update({name: SingleStream(name).to(device)
                    for name in ("optical_only", "sar_only", "early_concat")})
    return experts


def init_routers(seed, device):
    set_seed(seed + 1)
    template = LocalExpertRiskRouter(1.0, "local").to(device)
    routers = {}
    for name, (_, routing, _, removed) in ROUTERS.items():
        router = copy.deepcopy(template)
        router.routing = routing
        if removed:
            keep = torch.ones(1, 8, 1, 1, device=device)
            keep[:, list(removed)] = 0.
            router.score[0].register_forward_pre_hook(lambda _layer, values, keep=keep: (values[0] * keep,))
        routers[name] = router
    return routers


def train_experts(experts, degraders, data, steps, device, seed, log_path):
    parameters = {name: list(model.parameters()) + list(degraders[name].parameters())
                  if name in degraders else model.parameters() for name, model in experts.items()}
    optimizers = {name: torch.optim.AdamW(p, lr=RECIPE["expert_lr"], weight_decay=RECIPE["weight_decay"])
                  for name, p in parameters.items()}
    with log_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("step", "labelled_pixels", "optical_strength", "sar_strength", *experts))
        seen = 0
        for step, batch in enumerate(batches(data, RECIPE["batch_size"], device, seed), start=1):
            optical, sar, target = inputs(batch, device)
            labelled = int((target != IGNORE_INDEX).sum().item())
            if labelled == 0:
                raise ValueError("A supervised batch contains no selected labels")
            seen += labelled
            losses = []
            for name, model in experts.items():
                optimizers[name].zero_grad(set_to_none=True)
                if name in degraders:
                    # Fixed, learned and endpoint-fixed experts use the same sampled events.
                    torch.manual_seed(seed * 100_000 + step)
                    optical_view, sar_view = degraders[name](optical, sar)
                else:
                    optical_view, sar_view = optical, sar
                loss = F.cross_entropy(model(optical_view, sar_view)[0], target, ignore_index=IGNORE_INDEX)
                if name == "learned":
                    prior = (degraders[name].raw_strength.sigmoid() - 0.5).square().mean()
                    loss = loss + RECIPE["strength_prior_weight"] * prior
                loss.backward()
                optimizers[name].step()
                losses.append(loss.detach())
            values = torch.stack(losses).tolist()
            if not all(map(math.isfinite, values)):
                raise ValueError(f"Non-finite expert loss at step {step}")
            logged_degrader = degraders["learned"] if "learned" in degraders else degraders["matched"]
            strengths = logged_degrader.strengths().detach().tolist()
            writer.writerow((step, labelled, *strengths, *values))
            if step % 250 == 0 or step == steps:
                handle.flush()
                print(f"{log_path.stem} {step}/{steps}", flush=True)
            if step == steps:
                return seen
    raise ValueError(f"Only {step} expert batches available")


def train_routers(experts, routers, data, steps, device, seed, log_path):
    for model in experts.values():
        model.eval().requires_grad_(False)
    optimizers = {name: torch.optim.AdamW(router.parameters(), lr=RECIPE["router_lr"],
                                         weight_decay=RECIPE["weight_decay"])
                  for name, router in routers.items()}
    fixed_views = BoundedDegradation(1, mode="fixed").to(device)
    with log_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("step", *routers))
        torch.manual_seed(seed + 101)
        for step, batch in enumerate(batches(data, RECIPE["batch_size"], device, seed + 102), start=1):
            optical, sar, target = inputs(batch, device)
            valid = target != IGNORE_INDEX
            with torch.no_grad():
                optical, sar = fixed_views(optical, sar)
                reference = experts["reference"](optical, sar)
                modes = ("fixed", "learned", "matched")
                alternatives = {name: experts[name](optical, sar) for name in modes}
                ref_loss = F.cross_entropy(reference[0], target, ignore_index=IGNORE_INDEX, reduction="none")
                desired_weights = {}
                for name in modes:
                    robust_loss = F.cross_entropy(alternatives[name][0], target, ignore_index=IGNORE_INDEX,
                                                  reduction="none")
                    desired_weights[name] = (-torch.stack((ref_loss, robust_loss), 1) /
                                             RECIPE["rank_temperature"]).softmax(1)
            losses = []
            for name, router in routers.items():
                mode, _, weight, _ = ROUTERS[name]
                optimizers[name].zero_grad(set_to_none=True)
                out = router(reference, alternatives[mode], optical, sar)
                mix = F.nll_loss(out["log_prob"], target, ignore_index=IGNORE_INDEX)
                rank = -(desired_weights[mode] * out["log_weights"]).sum(1)[valid].mean()
                loss = mix + weight * rank
                loss.backward()
                optimizers[name].step()
                losses.append(loss.detach())
            values = torch.stack(losses).tolist()
            if not all(map(math.isfinite, values)):
                raise ValueError(f"Non-finite router loss at step {step}")
            writer.writerow((step, *values))
            if step % 250 == 0 or step == steps:
                handle.flush()
                print(f"{log_path.stem} {step}/{steps}", flush=True)
            if step == steps:
                return
    raise ValueError(f"Only {step} router batches available")


def profile(experts, routers, device):
    """Count active parameters and Conv2d MACs on one 96×96 chip."""
    macs = {}
    names = {**experts, "router": routers["learned_local"]}
    optical = torch.zeros((1, 4, 96, 96), device=device)
    sar = torch.zeros((1, 1, 96, 96), device=device)
    with torch.inference_mode():
        reference = experts["reference"](optical, sar)
        robust = experts["learned"](optical, sar)
        for name, model in names.items():
            model.eval()
            counts = []
            def count_conv(layer, _args, result):
                counts.append(result.numel() * (layer.in_channels // layer.groups) * math.prod(layer.kernel_size))
            handles = [layer.register_forward_hook(count_conv)
                       for layer in model.modules() if isinstance(layer, nn.Conv2d)]
            if name == "router":
                model(reference, robust, optical, sar)
            else:
                model(optical, sar)
            for handle in handles:
                handle.remove()
            macs[name] = {"parameters": sum(p.numel() for p in model.parameters()), "conv_macs": sum(counts)}
    macs["learned_local_inference"] = {key: sum(macs[name][key] for name in ("reference", "learned", "router"))
                                       for key in ("parameters", "conv_macs")}
    return macs


def coord_box(tiles, city, height, width, fraction, modality, device):
    if fraction == 0:
        return None
    mask = np.zeros((len(tiles["y0"]), 1, height, width), dtype=bool)
    dh = min(height, round(height * math.sqrt(fraction)))
    dw = min(width, round(width * math.sqrt(fraction)))
    for i, (y0, x0) in enumerate(zip(tiles["y0"].tolist(), tiles["x0"].tolist(), strict=True)):
        key = f"{RECIPE['corruption_seed']}|{city}|{y0}|{x0}|{modality}".encode()
        digest = hashlib.sha256(key).digest()
        y = round(int.from_bytes(digest[:8], "big") / (2**64 - 1) * (height - dh))
        x = round(int.from_bytes(digest[8:16], "big") / (2**64 - 1) * (width - dw))
        mask[i, 0, y:y + dh, x:x + dw] = True
    return torch.from_numpy(mask).to(device)


def empty_scores(methods, conditions):
    return {condition: {method: {
        "all": np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64),
        "damaged": np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64),
        "undamaged": np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64),
        "right_weight_total": 0., "one_right": 0, "weight_pixels": 0, "weight_total": 0.,
    } for method in methods} for condition, *_ in conditions}


def update_score(score, pred, target, damaged):
    score["all"] += _confusion_matrix(pred, target, N_CLASSES)
    if damaged is not None:
        score["damaged"] += _confusion_matrix(pred, target.masked_fill(~damaged, IGNORE_INDEX), N_CLASSES)
        score["undamaged"] += _confusion_matrix(pred, target.masked_fill(damaged, IGNORE_INDEX), N_CLASSES)


def update_route(score, robust_weight, pred_ref, pred_rob, target, damaged):
    region = (target != IGNORE_INDEX)
    if damaged is not None:
        region &= damaged
    right_ref, right_rob = pred_ref == target, pred_rob == target
    only_one = region & (right_ref ^ right_rob)
    weight_right = torch.where(right_rob, robust_weight, 1. - robust_weight)
    values = torch.stack((weight_right[only_one].sum(), only_one.sum(),
                          robust_weight[region].sum(), region.sum())).tolist()
    for key, value in zip(("right_weight_total", "one_right", "weight_total", "weight_pixels"), values, strict=True):
        score[key] += value


def summarize_scores(scores):
    return {condition: {method: {
        **{region: metrics_from_confusion(data[region]) for region in ("all", "damaged", "undamaged")
           if data[region].sum()},
        "routing": {
            "mean_weight_to_correct_expert": data["right_weight_total"] / data["one_right"],
            "pixels_where_exactly_one_expert_correct": int(data["one_right"]),
            "mean_robust_weight": data["weight_total"] / data["weight_pixels"],
            "pixels_for_mean_robust_weight": int(data["weight_pixels"]),
        } if data["one_right"] else None,
    } for method, data in methods.items()} for condition, methods in scores.items()}


@torch.inference_mode()
def score(experts, routers, dataset, city, device, batch_size, conditions):
    for model in (*experts.values(), *routers.values()):
        model.eval()
    averages = {f"{mode}_mean": mode for mode in ("fixed", "learned", "matched")}
    scores = empty_scores((*experts, *routers, *averages), conditions)
    for batch in batches(dataset, batch_size, device):
        optical, sar, target = inputs(batch, device)
        height, width = optical.shape[-2:]
        for name, optical_area, sar_area in conditions:
            masks = [coord_box(batch["tile"], city, height, width, fraction, sensor, device)
                     for fraction, sensor in ((optical_area, "s2"), (sar_area, "s1"))]
            o = optical if masks[0] is None else optical.masked_fill(masks[0], 0.)
            s = sar if masks[1] is None else sar.masked_fill(masks[1], 0.)
            available = [mask[:, 0] for mask in masks if mask is not None]
            damaged = None if not available else available[0] if len(available) == 1 else available[0] | available[1]
            results = {method: model(o, s) for method, model in experts.items()}
            predictions = {method: result[0].argmax(1) for method, result in results.items()}
            for method, pred in predictions.items():
                update_score(scores[name][method], pred, target, damaged)
            ref = results["reference"]
            ref_probs = ref[0].softmax(1)
            for method, mode in averages.items():
                fused = ref_probs + results[mode][0].softmax(1)
                update_score(scores[name][method], fused.argmax(1), target, damaged)
                update_route(scores[name][method], torch.full_like(ref_probs[:, 0], 0.5),
                             predictions["reference"], predictions[mode], target, damaged)
            for method, router in routers.items():
                mode = ROUTERS[method][0]
                result = router(ref, results[mode], o, s)
                update_score(scores[name][method], result["prob"].argmax(1), target, damaged)
                update_route(scores[name][method], result["weights"][:, 1], predictions["reference"],
                             predictions[mode], target, damaged)
    return summarize_scores(scores)


def train(args):
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    print(f"Training {protocol['source_city']} at {100 * args.ratio:g}%, seed {args.seed}", flush=True)
    args.out.mkdir(parents=True, exist_ok=False)
    data = MSLCCSourceDataset(args.root, protocol, "train", args.ratio, args.seed)
    train_ids = [i for i, tile_id in enumerate(data.tile_ids) if tile_id in data.selected_by_tile]
    dataset = Subset(data, train_ids)
    device = torch.device(args.device)
    by_seed = next(run["source_mask"] for run in protocol["runs"]
                   if run["seed"] == args.seed and run["ratio"] == args.ratio)
    steps = args.expert_steps or len(dataset) // RECIPE["batch_size"]
    checkpoint_config = {
        **{key: str(value) if isinstance(value, Path) else value
           for key, value in vars(args).items() if key != "handler"},
        **RECIPE, "steps": steps, "label_summary": {key: value for key, value in by_seed.items()
                                                    if key != "selected_by_tile"},
        "source_supervised_tiles": len(dataset), "target_labels_read": False, "grid": "as released",
        "checkpoint_rule": "final fixed step", "source_city": protocol["source_city"],
        "target_city": protocol["target_city"], "protocol_sha256": _sha256(args.protocol),
        "dataset_manifest_sha256": _sha256(args.protocol.with_name("mslcc_dataset_manifest.json")),
        "runner_sha256": _sha256(Path(__file__)), "model_sha256": _sha256(RELEASE / "model.py"),
        "loader_sha256": _sha256(Path(__file__).with_name("train_project2_mslcc.py")),
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
        "conditions": MAIN_CONDITIONS, "classes": CLASS_NAMES, "routers": ROUTERS,
    }
    if not (0 < steps <= len(dataset) // RECIPE["batch_size"] and
            0 < args.router_steps <= len(dataset) // RECIPE["batch_size"]):
        raise ValueError("Training steps must fit the number of supervised windows")
    write_json(args.out / "config.json", checkpoint_config)
    experts = init_experts(args.seed, device)
    deg_fixed = BoundedDegradation(1, mode="fixed").to(device)
    deg_learned = BoundedDegradation(1, mode="learned").to(device)
    first = {key: model for key, model in experts.items() if key != "matched"}
    observed = train_experts(first, {"fixed": deg_fixed, "learned": deg_learned}, dataset,
                             steps, device, args.seed, args.out / "train_experts.csv")
    endpoint = copy.deepcopy(deg_learned).requires_grad_(False)
    train_experts({"matched": experts["matched"]}, {"matched": endpoint}, dataset,
                  steps, device, args.seed, args.out / "train_matched.csv")
    routers = init_routers(args.seed, device)
    train_routers(experts, routers, dataset, args.router_steps, device, args.seed, args.out / "train_routers.csv")
    complexity = profile(experts, routers, device)
    checkpoint = args.out / "weights.pt"
    torch.save({"experts": {name: model.state_dict() for name, model in experts.items()},
                "routers": {name: model.state_dict() for name, model in routers.items()},
                "learned_degradation": deg_learned.state_dict()}, checkpoint)
    info = {"checkpoint_sha256": _sha256(checkpoint), "supervised_pixels_consumed": observed,
            "fixed_strength": deg_fixed.strengths().detach().tolist(),
            "learned_strength": deg_learned.strengths().detach().tolist(),
            "complexity": complexity, "flop_definition": "2 FLOPs per convolution MAC, excluding other operators"}
    write_json(args.out / "training_summary.json", info)
    print(f"Saved {checkpoint}", flush=True)


def evaluate(args):
    config = json.loads((args.out / "config.json").read_text(encoding="utf-8"))
    info = json.loads((args.out / "training_summary.json").read_text(encoding="utf-8"))
    checkpoint = args.out / "weights.pt"
    paths = {"protocol": Path(config["protocol"]), "model": RELEASE / "model.py",
             "runner": Path(__file__), "loader": Path(__file__).with_name("train_project2_mslcc.py"),
             "dataset_manifest": Path(config["protocol"]).with_name("mslcc_dataset_manifest.json")}
    for name, path in paths.items():
        if _sha256(path) != config[f"{name}_sha256"]:
            raise ValueError(f"Checksum mismatch for {path}")
    if _sha256(checkpoint) != info["checkpoint_sha256"]:
        raise ValueError("Checkpoint hash mismatch")
    protocol = json.loads(paths["protocol"].read_text(encoding="utf-8"))
    root, seed, ratio = Path(config["root"]), config["seed"], config["ratio"]
    device = torch.device(config["device"])
    if args.split == "target":
        manifest = json.loads(paths["dataset_manifest"].read_text(encoding="utf-8"))
        city = protocol["target_city"]
        for entry in manifest["files"]:
            if city.lower() in entry["relative_path"].lower():
                path = root / entry["relative_path"]
                if _sha256(path) != entry["sha256"]:
                    raise ValueError(f"Dataset file checksum mismatch: {path}")
        data = CountryWindows(root, protocol)
    else:
        city = protocol["source_city"]
        data = MSLCCSourceDataset(root, protocol, "val", ratio, seed, max_tiles=args.max_tiles)
    if args.split == "target" and args.max_tiles is not None:
        data = Subset(data, range(min(args.max_tiles, len(data))))
    experts, routers = init_experts(seed, device), init_routers(seed, device)
    weights = torch.load(checkpoint, map_location=device, weights_only=True)
    for name, model in experts.items():
        model.load_state_dict(weights["experts"][name])
    for name, model in routers.items():
        model.load_state_dict(weights["routers"][name])
    conditions = MAIN_CONDITIONS
    report = args.out / f"score_{args.split}{'_smoke' if args.max_tiles is not None else ''}.json"
    if report.exists():
        raise FileExistsError(report)
    result = score(experts, routers, data, city, device, args.batch_size, conditions)
    write_json(report, {"split": args.split, "city": city, "tiles": len(data), "conditions": conditions,
                        "checkpoint_sha256": info["checkpoint_sha256"], "batch_size": args.batch_size,
                        "scores": result})
    print(f"{city}, {len(data)} windows, learned local clean mIoU {100 * result['clean']['learned_local']['all']['miou']:.2f}",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(required=True)
    fit = command.add_parser("train")
    fit.add_argument("--root", type=Path, required=True)
    fit.add_argument("--protocol", type=Path, required=True)
    fit.add_argument("--out", type=Path, required=True)
    fit.add_argument("--ratio", type=float, required=True)
    fit.add_argument("--seed", type=int, required=True)
    fit.add_argument("--expert-steps", type=int, default=0, help="0 uses one pass of paired supervised windows")
    fit.add_argument("--router-steps", type=int, default=1000)
    fit.add_argument("--device", default="cuda")
    fit.set_defaults(handler=train)
    test = command.add_parser("score")
    test.add_argument("--out", type=Path, required=True)
    test.add_argument("--split", choices=("val", "target"), required=True)
    test.add_argument("--batch-size", type=int, default=12)
    test.add_argument("--max-tiles", type=int)
    test.set_defaults(handler=evaluate)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()


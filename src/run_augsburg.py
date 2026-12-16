"""Prepare and evaluate a buffered Augsburg HSI–SAR spatial split."""

from __future__ import annotations

import argparse
import copy
import hashlib
import io
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from torch.utils.data import Dataset, Subset

from run_mslcc_experiments import (
    RELEASE, RECIPE, ROUTERS, BoundedDegradation, SegmentationExpert, batches,
    init_routers, inputs, train_experts, train_routers, write_json,
)
from score_mslcc_robustness import corrupt
from summarize_mslcc_release import SEEDS, read_json, sha256
from train_project2_mslcc import IGNORE_INDEX, set_seed


ARCHIVE_SHA256 = "4d853be609eca98a5fb23ccd711bcd0985b7db86a6e89f53f461e1643a7ab6ae"
ARCHIVE_URL = "https://github.com/songyz2019/rs-fusion-datasets-dist/releases/download/v1.0.0/augsburg-ouc.zip"
CLASS_NAMES = ("forest", "residential", "industrial", "low_plants", "allotment", "commercial", "water")
SIZE = 40
STRIDE = 48
ORIGIN = 4
SPLIT_SEED = 20261203
SPLITS = ("train", "val", "target")
RATES = {"1p0": .01, "0p5": .005}
EXPERT_STEPS = 1000
ROUTER_STEPS = 500
CASES = {
    "clean": ("clean", 0),
    "optical_box_50": ("optical_box", .5),
    "sar_box_50": ("sar_box", .5),
    "dual_box_25": ("dual_box", .25),
    "optical_band_drop_50p": ("optical_band_drop", 90),
    "sar_feature_noise_0p35": ("sar_feature_noise", .35),
}
METHODS = ("reference", "fixed", "learned", "matched", "wide_dual_stream", "wide_fixed",
           "learned_mean", "fixed_mean", *ROUTERS)
PREPARED_FILES = ("observations.npy", "labels.npy", "sparse_masks.npz")
SOURCE_FILES = ("config.json", "weights.pt", "score_val.json",
                "train_experts.csv", "train_matched.csv", "train_routers.csv")
PROJECT = Path(__file__).resolve().parents[1]


def read_archive(path):
    from scipy.io import loadmat

    if sha256(path) != ARCHIVE_SHA256:
        raise ValueError(f"Unknown Augsburg archive: {path}")
    arrays, hashes = {}, {}
    with ZipFile(path) as archive:
        for name in ("augsburg_hsi", "augsburg_sar", "augsburg_gt", "augsburg_index"):
            entry = f"Augsburg/{name}.mat"
            data = archive.read(entry)
            hashes[entry] = hashlib.sha256(data).hexdigest()
            arrays.update({k: v for k, v in loadmat(io.BytesIO(data)).items() if not k.startswith("_")})
    optical, sar, labels = (arrays[f"augsburg_{name}"] for name in ("hsi", "sar", "gt"))
    if (optical.shape != (332, 485, 180) or sar.shape != (332, 485, 4)
            or labels.shape != (332, 485) or not np.isfinite(optical).all()
            or not np.isfinite(sar).all() or not np.array_equal(np.unique(labels), np.arange(8))):
        raise ValueError("Augsburg grid, data or labels differ from the audited release")
    train, test = (arrays[f"augsburg_{name}"] for name in ("train", "test"))
    train_ids = np.ravel_multi_index(train.T, labels.shape)
    test_ids = np.ravel_multi_index(test.T, labels.shape)
    if (len(train_ids) != 761 or len(test_ids) != 77533
            or not np.array_equal(np.sort(np.concatenate((train_ids, test_ids))), np.flatnonzero(labels))):
        raise ValueError("Published coordinates do not partition the positive labels")
    return optical, sar, labels, hashes


def spatial_split(labels):
    histogram = np.stack([np.bincount(tile.ravel(), minlength=8)[1:] for tile in labels])
    rng = np.random.default_rng(SPLIT_SEED)
    for attempt in range(1, 10001):
        groups = np.split(rng.permutation(len(labels)), (42, 56))
        if all(np.all(histogram[group].sum(0) >= 100) and
               np.all((histogram[group] > 0).sum(0) >= 2) for group in groups):
            return dict(zip(SPLITS, (sorted(group.tolist()) for group in groups), strict=True)), attempt
    raise ValueError("No split meets class and spatial coverage requirements")


def mask_pack(labels, train):
    rng_eligible = [np.flatnonzero(labels[train].ravel() == category) for category in range(1, 8)]
    total = sum(map(len, rng_eligible))
    quotas = {}
    for name, ratio in RATES.items():
        n = round(total * ratio)
        quotas[name] = [n // len(CLASS_NAMES) + int(category < n % len(CLASS_NAMES))
                        for category in range(len(CLASS_NAMES))]
    if any(len(ids) < n or n == 0 for ids, n in zip(rng_eligible, quotas["1p0"], strict=True)):
        raise ValueError("Training chips do not support the equal-class label budget")
    masks = {}
    for seed in SEEDS:
        sample = [np.random.default_rng([seed, category]).choice(ids, quota, replace=False)
                  for category, (ids, quota) in enumerate(zip(rng_eligible, quotas["1p0"], strict=True))]
        for name, counts in quotas.items():
            chosen = np.sort(np.concatenate([ids[:n] for ids, n in zip(sample, counts, strict=True)]))
            masks[f"{name}_s{seed}"] = chosen.astype(np.int32)
    return masks, quotas, total


def prepare(archive, out):
    optical, sar, labels, source_hashes = read_archive(archive)
    height, width = labels.shape
    coordinates = list(product(range(ORIGIN, height - SIZE + 1, STRIDE),
                               range(ORIGIN, width - SIZE + 1, STRIDE)))
    windows = [np.s_[y:y + SIZE, x:x + SIZE] for y, x in coordinates]
    chips = np.stack([labels[window] for window in windows])
    groups, attempt = spatial_split(chips)
    masks, quotas, eligible = mask_pack(chips, groups["train"])
    observations = np.stack([np.concatenate((optical[window], sar[window]), axis=-1).astype(np.float32)
                             for window in windows])
    train = observations[groups["train"]]
    mean = train.mean(axis=(0, 1, 2), dtype=np.float64).astype(np.float32)
    std = train.std(axis=(0, 1, 2), dtype=np.float64).astype(np.float32)
    if (std <= 0).any():
        raise ValueError("Training imagery has a constant channel")
    normalized = np.ascontiguousarray(((observations - mean) / std).transpose(0, 3, 1, 2))
    decoded = np.where(chips > 0, chips - 1, IGNORE_INDEX).astype(np.uint8)
    out.mkdir(parents=True, exist_ok=False)
    np.save(out / "observations.npy", normalized)
    np.save(out / "labels.npy", decoded)
    np.savez_compressed(out / "sparse_masks.npz", **masks)
    info = {
        "dataset": "Augsburg/S2FL, benchmark HSI–SAR redistribution augsburg-ouc v1.0.0",
        "archive": str(archive.resolve()), "archive_url": ARCHIVE_URL, "archive_sha256": ARCHIVE_SHA256,
        "native_hashes": source_hashes, "grid": labels.shape, "channels": [180, 4],
        "class_names": CLASS_NAMES, "ignored_raw_label": 0, "published_point_split": [761, 77533],
        "native_label_histogram": np.bincount(labels.ravel(), minlength=8).tolist(),
        "chip_size": SIZE, "chip_stride": STRIDE, "chip_origin": ORIGIN, "chip_coordinates": coordinates,
        "split_seed": SPLIT_SEED, "split_attempt": attempt, "split_indices": groups,
        "split_counts_by_class": {split: np.bincount(chips[ids].ravel(), minlength=8)[1:].tolist()
                                  for split, ids in groups.items()},
        "split_rule": "first seeded 42/14/14 partition with at least 100 pixels and two chips per class in each split",
        "normalization": {"fit": "training chips only, all observation pixels", "mean": mean.tolist(), "std": std.tolist()},
        "train_eligible_labels": eligible, "ratios": RATES, "seeds": SEEDS, "class_quotas": quotas,
        "mask_order": "offset into flattened training chips in ascending spatial-chip index; nested by rate",
        "files": {name: sha256(out / name) for name in PREPARED_FILES},
        "preparation_code_sha256": sha256(Path(__file__)),
    }
    write_json(out / "protocol.json", info)
    print(f"Prepared {len(chips)} non-overlapping windows, {eligible} eligible training pixels.", flush=True)
    print(f"Class counts {info['split_counts_by_class']}, quotas {quotas}", flush=True)


class Windows(Dataset):
    def __init__(self, root, protocol, split, mask_key=None):
        self.images = np.load(root / "observations.npy", mmap_mode="r")
        self.ids = protocol["split_indices"][split]
        source = np.load(root / "labels.npy", mmap_mode="r")
        self.labels = source[self.ids]
        self.coords = protocol["chip_coordinates"]
        self.samples = np.arange(len(self.ids))
        if mask_key is not None:
            with np.load(root / "sparse_masks.npz") as bank:
                chosen = bank[mask_key]
            flat = self.labels.reshape(-1)
            count = sum(protocol["class_quotas"][mask_key.split("_")[0]])
            if (len(chosen) != count or np.any(np.diff(chosen) <= 0)
                    or np.any(flat[chosen] >= len(CLASS_NAMES))):
                raise ValueError(f"Invalid sparse supervision in {mask_key}")
            sparse = np.full_like(flat, IGNORE_INDEX)
            sparse[chosen] = flat[chosen]
            self.labels = sparse.reshape(self.labels.shape)
            self.samples = np.flatnonzero((self.labels != IGNORE_INDEX).any(axis=(1, 2)))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        chip = self.ids[sample]
        data = torch.from_numpy(self.images[chip].copy())
        y, x = self.coords[chip]
        return {"optical": data[:180], "sar": data[180:],
                "target": torch.from_numpy(self.labels[sample].astype(np.int64)),
                "tile": {"y0": y, "x0": x}}


def repeated_windows(dataset, steps, seed):
    rng = np.random.default_rng(seed)
    total = steps * RECIPE["batch_size"]
    passes, tail = divmod(total, len(dataset))
    indices = list(range(len(dataset))) * passes + rng.permutation(len(dataset))[:tail].tolist()
    return Subset(dataset, indices)


def models(seed, device):
    set_seed(seed)
    base = SegmentationExpert(180, 4, len(CLASS_NAMES), RECIPE["widths"]).to(device)
    wide = SegmentationExpert(180, 4, len(CLASS_NAMES), RECIPE["wide_widths"]).to(device)
    return {**{name: copy.deepcopy(base) for name in ("reference", "fixed", "learned", "matched")},
            "wide_dual_stream": wide, "wide_fixed": copy.deepcopy(wide)}


def metrics(matrix):
    true = matrix.sum(1)
    predicted = matrix.sum(0)
    tp = np.diag(matrix)
    iou_denominator = true + predicted - tp
    f1_denominator = true + predicted
    iou = np.divide(tp, iou_denominator, where=iou_denominator > 0, out=np.zeros(len(tp)))
    f1 = np.divide(2 * tp, f1_denominator, where=f1_denominator > 0, out=np.zeros(len(tp)))
    return {"oa": float(tp.sum() / matrix.sum()), "macro_f1": float(f1.mean()), "miou": float(iou.mean()),
            "per_class_iou": dict(zip(CLASS_NAMES, iou.tolist(), strict=True)), "support": true.tolist(),
            "confusion_matrix": matrix.tolist()}


@torch.inference_mode()
def score(dataset, experts, routers, device):
    for model in (*experts.values(), *routers.values()):
        model.eval()
    class_count = len(CLASS_NAMES)
    regions = ("all", "damaged", "undamaged")
    results = {name: {method: {region: [] for region in regions} for method in METHODS} for name in CASES}
    routing = {case: np.zeros((2, 2, 2), dtype=np.float64) for case in CASES}
    for batch in batches(dataset, 7, device):
        optical, sar, _ = inputs(batch, device)
        target = batch["target"].numpy()
        valid = target != IGNORE_INDEX
        for name, (kind, level) in CASES.items():
            view_o, view_s, mask = corrupt(optical, sar, batch["tile"], "augsburg", kind, level)
            predictions = {method: model(view_o, view_s) for method, model in experts.items()}
            probabilities = {key: predictions[key][0].softmax(1) for key in ("reference", "fixed", "learned")}
            ref = predictions["reference"]
            routed = {key: router(ref, predictions[ROUTERS[key][0]], view_o, view_s)
                      for key, router in routers.items()}
            outputs = {**{key: pred[0] for key, pred in predictions.items()},
                       **{f"{key}_mean": probabilities["reference"] + probabilities[key]
                          for key in ("fixed", "learned")},
                       **{key: prediction["prob"] for key, prediction in routed.items()}}
            pred = torch.stack([outputs[key].argmax(1) for key in METHODS]).cpu().numpy()
            ref_ok, robust_ok = pred[METHODS.index("reference")] == target, pred[METHODS.index("learned")] == target
            exclusive = (valid & ref_ok & ~robust_ok, valid & robust_ok & ~ref_ok)
            for i, key in enumerate(("learned_global", "learned_local")):
                weights = routed[key]["weights"].cpu().numpy()
                for expert, only_correct in enumerate(exclusive):
                    chosen = weights[:, expert][only_correct]
                    routing[name][i, expert] += [len(chosen), (chosen > .5).sum() + .5 * (chosen == .5).sum()]
            area = [valid]
            if mask is not None:
                damage = mask.cpu().numpy()
                area += [valid & damage, valid & ~damage]
            for i, region in enumerate(area):
                for method, method_pred in zip(METHODS, pred, strict=True):
                    for lbl, pr, include in zip(target, method_pred, region, strict=True):
                        counts = np.bincount(class_count * lbl[include] + pr[include],
                                             minlength=class_count**2).reshape(class_count, class_count)
                        results[name][method][regions[i]].append(counts)
    scores = {
        case: {method: {region: {**metrics(np.sum(matrices, axis=0)),
                                 "chip_confusion_matrices": np.asarray(matrices).tolist()}
                        for region, matrices in by_region.items() if matrices and np.sum(matrices)}
               for method, by_region in by_method.items()}
        for case, by_method in results.items()
    }
    preferences = {}
    for case, outcomes in routing.items():
        preferences[case] = {}
        for key, stats in zip(("learned_global", "learned_local"), outcomes, strict=True):
            support, hits = stats.T
            preferences[case][key] = {"only_correct_pixels": support.astype(int).tolist(),
                                      "balanced_accuracy": float((hits / support).mean()) if np.all(support) else None}
    return {"scores": scores, "preferences_all": preferences, "chip_ids": dataset.ids}


def freeze_config(protocol_path, rate, seed, device, threads, smoke):
    tracked = (Path(__file__), Path(__file__).with_name("run_mslcc_experiments.py"),
               Path(__file__).with_name("score_mslcc_robustness.py"), RELEASE / "model.py")
    return {
        "protocol_sha256": sha256(protocol_path), "rate": rate, "seed": seed, "smoke": smoke,
        "expert_steps": 8 if smoke else EXPERT_STEPS, "router_steps": 4 if smoke else ROUTER_STEPS,
        "recipe": RECIPE, "conditions": {name: list(spec) for name, spec in CASES.items()},
        "torch": str(torch.__version__),
        "device": str(device), "cpu_threads": threads, "selection": "fixed final updates for all methods",
        "code_sha256": {path.name: sha256(path) for path in tracked},
    }


def fit(root, protocol, out, config, device):
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "config.json", config)
    seed, rate = config["seed"], config["rate"]
    train = Windows(root, protocol, "train", f"{rate}_s{seed}")
    val = Windows(root, protocol, "val")
    expert_data = repeated_windows(train, config["expert_steps"], seed)
    router_data = repeated_windows(train, config["router_steps"], seed + 1)
    experts = models(seed, device)
    degraded = {"fixed": BoundedDegradation(4, "fixed").to(device),
                "learned": BoundedDegradation(4, "learned").to(device),
                "wide_fixed": BoundedDegradation(4, "fixed").to(device)}
    exposed = train_experts({key: model for key, model in experts.items() if key != "matched"}, degraded,
                            expert_data, config["expert_steps"], device, seed, out / "train_experts.csv")
    ending = copy.deepcopy(degraded["learned"]).requires_grad_(False)
    if exposed != train_experts({"matched": experts["matched"]}, {"matched": ending}, expert_data,
                                config["expert_steps"], device, seed, out / "train_matched.csv"):
        raise ValueError("Endpoint-fixed control did not receive the same supervision budget")
    routers = init_routers(seed, device)
    train_routers(experts, routers, router_data, config["router_steps"], device, seed, out / "train_routers.csv")
    torch.save({"experts": {key: model.state_dict() for key, model in experts.items()},
                "routers": {key: model.state_dict() for key, model in routers.items()},
                "learned_degradation": ending.state_dict()}, out / "weights.tmp")
    (out / "weights.tmp").replace(out / "weights.pt")
    write_json(out / "score_val.json", score(val, experts, routers, device))
    write_json(out / "source_freeze.json", {
        "files": {name: sha256(out / name) for name in SOURCE_FILES}, "supervised_exposures": exposed,
        "learned_strength": ending.strengths().tolist(), "supervised_training_chips": len(train),
    })


def test(root, protocol, out, device):
    run = read_json(out / "config.json")
    experts, routers = models(run["seed"], device), init_routers(run["seed"], device)
    state = torch.load(out / "weights.pt", weights_only=True, map_location="cpu")
    for group, name in ((experts, "experts"), (routers, "routers")):
        for key, model in group.items():
            model.load_state_dict(state[name][key])
    result = score(Windows(root, protocol, "target"), experts, routers, device)
    result["weights_sha256"] = sha256(out / "weights.pt")
    write_json(out / "score_target.json", result)
    print(f"{out.name} target clean mIoU {100 * result['scores']['clean']['learned_local']['all']['miou']:.2f}",
          flush=True)


def queue(root, out, device_name, threads, smoke, selected_seed):
    protocol_path = root / "protocol.json"
    protocol = read_json(protocol_path)
    for name, digest in protocol["files"].items():
        if sha256(root / name) != digest:
            raise ValueError(f"Prepared Augsburg inputs changed: {name}")
    torch.set_num_threads(threads)
    device = torch.device(device_name)
    rates = ("1p0",) if smoke else RATES
    seeds = (selected_seed,) if selected_seed else ((123,) if smoke else SEEDS)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [out / f"{rate}_s{seed}" for rate, seed in product(rates, seeds)]
    if selected_seed is not None and not smoke:
        jobs = [out / f"{rate}_s{seed}" for rate, seed in product(RATES, SEEDS)]
    for folder in jobs:
        rate, seed = folder.name.split("_s")
        if selected_seed is not None and int(seed) != selected_seed:
            continue
        config = freeze_config(protocol_path, rate, int(seed), device, threads, smoke)
        if not (folder / "source_freeze.json").is_file():
            print(f"Fitting {folder.name}", flush=True)
            fit(root, protocol, folder, config, device)
        elif read_json(folder / "config.json") != config:
            raise ValueError(f"Frozen settings differ in {folder}")
    if smoke or selected_seed is not None:
        return
    seals = {}
    for folder in jobs:
        seal = folder / "source_freeze.json"
        info = read_json(seal)
        for name, digest in info["files"].items():
            if sha256(folder / name) != digest:
                raise ValueError(f"Source file changed for {folder.name}: {name}")
        seals[folder.name] = sha256(seal)
    write_json(out / "pre_target_freeze.json", {"jobs": seals, "protocol_sha256": sha256(protocol_path)})
    for folder in jobs:
        if not (folder / "score_target.json").is_file():
            test(root, protocol, folder, device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("archive", type=Path)
    prep.add_argument("out", type=Path)
    fit_command = commands.add_parser("run")
    fit_command.add_argument("protocol", type=Path)
    fit_command.add_argument("out", type=Path)
    fit_command.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    fit_command.add_argument("--threads", type=int, default=4)
    fit_command.add_argument("--smoke", action="store_true")
    fit_command.add_argument("--fit-seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.archive, args.out)
    else:
        if args.threads < 1:
            parser.error("--threads must be positive")
        queue(args.protocol, args.out, args.device, args.threads, args.smoke, args.fit_seed)


if __name__ == "__main__":
    main()

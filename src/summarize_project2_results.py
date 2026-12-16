"""Check the saved low-label runs and aggregate common test conditions."""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from json import dumps
from pathlib import Path
from statistics import mean

import numpy as np
from tifffile import imread

from summarize_mslcc_release import SEEDS, collect, describe, format_percent, read_json, sha256


ROOT = Path(__file__).resolve().parents[1]
WIDE_CONTROL = ROOT / "ablations" / "mslcc_wide_fixed_20261204"
SPCNET_PAIR = ROOT / "ablations" / "spcnet_augsburg_degradation_pair"
EARLY_UNET = ROOT / "baselines" / "mslcc_early_unet_frozen_protocol"
RECTANGLE = ROOT / "ablations" / "mslcc_rectangle_target_frozen"
RECTANGLE_FEATURES = ROOT / "ablations" / "mslcc_rectangle_feature_frozen"
UNET_RECTANGLE = ROOT / "baselines" / "mslcc_early_unet_rectangle_frozen"
UNET_ARMS = {"clean": "early_unet_clean", "fixed": "early_unet_fixed"}
RATES = {"1p0": .01, "0p5": .005}
METRICS = ("oa", "macro_f1", "miou")
CASES = {
    "clean": ("clean", "0"),
    "optical_box_50": ("optical_box", "0.5"),
    "sar_box_50": ("sar_box", "0.5"),
    "dual_box_25": ("dual_box", "0.25"),
    "optical_band_drop_2": ("optical_band_drop", "2"),
    "sar_feature_noise_0p35": ("sar_feature_noise", "0.35"),
}
PAIRS = {
    "fixed_minus_reference": ("fixed", "reference"),
    "learned_minus_fixed": ("learned", "fixed"),
    "learned_minus_endpoint_fixed": ("learned", "matched"),
    "local_minus_global": ("learned_local", "learned_global"),
    "local_minus_mean": ("learned_local", "learned_mean"),
    "local_minus_robust": ("learned_local", "learned"),
    "fixed_local_minus_global": ("fixed_local", "fixed_global"),
    "fixed_local_minus_robust": ("fixed_local", "fixed"),
    "local_minus_wide": ("learned_local", "wide_dual_stream"),
    "local_minus_wide_fixed": ("learned_local", "wide_fixed"),
    "wide_fixed_minus_wide": ("wide_fixed", "wide_dual_stream"),
    "wide_fixed_minus_fixed": ("wide_fixed", "fixed"),
    "rectangle_minus_wide": ("wide_rectangle", "wide_dual_stream"),
    "wide_fixed_minus_rectangle": ("wide_fixed", "wide_rectangle"),
    "local_minus_rectangle": ("learned_local", "wide_rectangle"),
    "local_minus_no_rank": ("learned_local", "learned_local_no_rank"),
    "local_minus_no_disagreement": ("learned_local", "learned_local_no_disagreement"),
    "local_minus_no_quality": ("learned_local", "learned_local_no_quality"),
    "local_minus_mssnet": ("learned_local", "mssnet_scratch"),
    "unet_fixed_minus_clean": ("early_unet_fixed", "early_unet_clean"),
    "local_minus_unet_fixed": ("learned_local", "early_unet_fixed"),
    "wide_fixed_minus_unet_fixed": ("wide_fixed", "early_unet_fixed"),
    "unet_rectangle_minus_clean": ("early_unet_rectangle", "early_unet_clean"),
    "local_minus_unet_rectangle": ("learned_local", "early_unet_rectangle"),
    "wide_rectangle_minus_unet_rectangle": ("wide_rectangle", "early_unet_rectangle"),
    "local_minus_spcnet": ("learned_local", "spcnet"),
    "spcnet_fixed_minus_clean": ("spcnet_fixed", "spcnet_clean_pair"),
    "spcnet_fixed_minus_wide_fixed": ("spcnet_fixed", "wide_fixed"),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_files(folder, hashes):
    for name, digest in hashes.items():
        path = folder / name
        require(sha256(path) == digest, f"SHA-256 mismatch: {path}")


def sum_column(path, field, length):
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    require(len(rows) == length, f"Wrong number of updates or epochs in {path}")
    return sum(int(row[field]) for row in rows)


def verify_scores(scores, context, expected_support=None):
    supports = {}
    for case, methods in scores.items():
        for method, regions in methods.items():
            for region, data in regions.items():
                if not isinstance(data, dict) or "confusion_matrix" not in data:
                    continue
                matrix = data["confusion_matrix"]
                if matrix is None:
                    continue
                key = f"{context} / {case} / {method} / {region}"
                class_names = list(data["per_class_iou"])
                size = len(class_names)
                require(len(matrix) == size and all(len(row) == size for row in matrix)
                        and all(isinstance(v, int) and v >= 0 for row in matrix for v in row),
                        f"Invalid confusion matrix: {key}")
                if "chip_confusion_matrices" in data:
                    chip_sum = np.sum(data["chip_confusion_matrices"], axis=0)
                    require(np.array_equal(chip_sum, matrix), f"Incomplete chip scores: {key}")
                support = list(map(sum, matrix))
                predicted = list(map(sum, zip(*matrix, strict=True)))
                diag = [matrix[i][i] for i in range(size)]
                iou = [hit / (a + b - hit) if a + b - hit else 0.
                       for hit, a, b in zip(diag, support, predicted, strict=True)]
                f1 = [2 * hit / (a + b) if a + b else 0.
                      for hit, a, b in zip(diag, support, predicted, strict=True)]
                values = (sum(diag) / sum(support), mean(f1), mean(iou))
                require(all(math.isclose(data[k], v, abs_tol=1e-12)
                            for k, v in zip(METRICS, values, strict=True))
                        and all(math.isclose(data["per_class_iou"][name], val, abs_tol=1e-12)
                                for name, val in zip(class_names, iou, strict=True)),
                        f"Metrics differ from the confusion matrix: {key}")
                region_key = (case, region)
                require(supports.setdefault(region_key, support) == support
                        and data.get("support", support) == support
                        and (region != "all" or expected_support is None or support == expected_support),
                        f"Target class counts differ: {key}")
    return supports


def combine(records, score_key):
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for seed, run in records.items():
        for condition, methods in run[score_key].items():
            for method, regions in methods.items():
                for region, values in regions.items():
                    if isinstance(values, dict) and values.get("confusion_matrix") is not None:
                        data[condition][method][region][seed] = values
    results = {}
    for condition, methods in data.items():
        summary = {}
        for name, regions in methods.items():
            summary[name] = {}
            for region, seeds in regions.items():
                if tuple(sorted(seeds)) == SEEDS:
                    sample = next(iter(seeds.values()))
                    summary[name][region] = {
                        **{k: describe({seed: row[k] for seed, row in seeds.items()}) for k in METRICS},
                        "per_class_iou": {
                            category: describe({seed: row["per_class_iou"][category]
                                                for seed, row in seeds.items()})
                            for category in sample["per_class_iou"]
                        },
                    }
        paired = {}
        for name, (head, base) in PAIRS.items():
            if head not in methods or base not in methods:
                continue
            paired[name] = {}
            for region in summary[head].keys() & summary[base].keys():
                a, b = methods[head][region], methods[base][region]
                paired[name][region] = {
                    k: describe({s: a[s][k] - b[s][k] for s in SEEDS}) for k in METRICS
                }
        results[condition] = {"methods": summary, "paired": paired}
    return results


def verify_mslcc_mask(raw, tiles, mask, sample, size, context):
    positions = mask["selected_by_tile"]
    tile_ids = [part["tile_id"] for part in positions]
    require(len(tile_ids) == len(set(tile_ids)) and all(0 <= i < len(tiles) for i in tile_ids)
            and sample == {k: v for k, v in mask.items() if k != "selected_by_tile"},
            f"Invalid source mask metadata: {context}")
    counts = np.zeros(5, dtype=np.int64)
    for part in positions:
        indices = np.asarray(part["flat_pixels"], dtype=np.int64)
        require(len(indices) and indices[0] >= 0 and indices[-1] < size**2 and np.all(np.diff(indices) > 0),
                f"Invalid pixel positions: {context}")
        tile = tiles[part["tile_id"]]
        patch = raw[tile["y0"]:tile["y1"], tile["x0"]:tile["x1"]]
        counts += np.bincount(patch.ravel()[indices], minlength=len(counts))
    require(counts[0] == 0 and counts[1:].tolist() == list(sample["class_counts"].values())
            and int(counts.sum()) == sample["selected_pixels"], f"Mask class counts differ: {context}")


def add_mslcc_wide_control(direction, name, config, reference_seal, consumed, target, val):
    job = f"{direction}/{name}"
    folder = WIDE_CONTROL / job
    queue = read_json(WIDE_CONTROL / "queue.json")
    seal = read_json(folder / "source_freeze.json")
    require(seal == read_json(WIDE_CONTROL / "source_freeze.json")[job], f"Missing wide-arm pre-test seal: {job}")
    verify_files(folder, seal)
    wide = read_json(folder / "config.json")
    inherited = ("ratio", "seed", "protocol_sha256", "dataset_manifest_sha256", "model_sha256", "loader_sha256",
                 "wide_widths", "label_summary", "batch_size", "steps", "expert_lr", "weight_decay")
    require(not wide["smoke"] and not wide["amp"] and not queue["smoke"]
            and all(wide[key] == config[key] for key in inherited)
            and wide["comparison_config_sha256"] == reference_seal["config_sha256"]
            and wide["comparison_weights_sha256"] == reference_seal["weights_sha256"]
            and wide["single_expert_code_sha256"] == queue["script_sha256"]
            and sha256(ROOT / "src" / "run_mslcc_wide_fixed.py") == queue["script_sha256"]
            and sum_column(folder / "train.csv", "labelled_pixels", wide["steps"]) == consumed,
            f"Wide-arm training differs from the reference: {job}")
    for split, city, original in (("val", wide["source_city"], val), ("target", wide["target_city"], target)):
        scored = read_json(folder / f"score_{split}.json")
        require(scored["checkpoint_sha256"] == seal["weights.pt"] and scored["split"] == split
                and scored["city"] == city and set(scored["scores"]) == {row[0] for row in queue["conditions"]},
                f"Wide-arm score is inconsistent: {job}/{split}")
        for case, score in scored["scores"].items():
            original[case]["wide_fixed"] = score["wide_fixed"]
    return {"dir": folder.relative_to(ROOT).as_posix(), "source_seal": seal,
            "target_score_sha256": sha256(folder / "score_target.json")}


def verify_unet_queue(direction, release_queue):
    queue = read_json(EARLY_UNET / "queue.json")
    require(not queue["smoke"] and queue["arms"] == list(UNET_ARMS)
            and queue["conditions"] == list(CASES)[:4]
            and queue["directions"][direction] == {
                "jobs": release_queue["jobs"], "protocol_sha256": release_queue["protocol_sha256"],
            }
            and queue["release_model_sha256"] == sha256(ROOT / "model_release_20261203" / "model.py")
            and queue["code_sha256"] == sha256(ROOT / "src" / "run_mslcc_early_unet.py")
            and queue["fit_score_code_sha256"] == sha256(ROOT / "src" / "run_mslcc_wide_fixed.py"),
            f"U-Net queue differs from frozen protocol: {direction}")
    seals = read_json(EARLY_UNET / "pre_target_freeze.json")
    expected_jobs = {f"{side}/{job['dir']}" for side, schedule in queue["directions"].items()
                     for job in schedule["jobs"]}
    require(len(expected_jobs) == 12 and set(seals) == expected_jobs, "Incomplete U-Net freeze")
    return seals


def add_mslcc_unet(direction, name, config, release_seal, unet_seals, consumed, target, val, target_tiles, val_tiles):
    job = f"{direction}/{name}"
    folder = EARLY_UNET / job
    seal_path = folder / "source_freeze.json"
    require(sha256(seal_path) == unet_seals[job], f"U-Net pre-test seal differs: {job}")
    seal = read_json(seal_path)
    expected = {"config.json", "initial_weights.pt"} | {
        f"{arm}/{file}" for arm in UNET_ARMS for file in ("score_val.json", "train.csv", "weights.pt")
    }
    require(set(seal["files"]) == expected, f"Incomplete U-Net source files: {job}")
    verify_files(folder, seal["files"])
    comparison = read_json(folder / "config.json")
    inherited = ("seed", "ratio", "steps", "protocol_sha256", "batch_size", "expert_lr", "weight_decay", "label_summary")
    require(comparison["anchor_seal"] == release_seal and comparison["job"] == name
            and comparison["source"] == config["source_city"]
            and all(comparison[key] == config[key] for key in inherited), f"U-Net fit differs: {job}")
    target_hashes = {}
    for arm, baseline in UNET_ARMS.items():
        require(sum_column(folder / arm / "train.csv", "labelled_pixels", config["steps"]) == consumed,
                f"U-Net supervision count differs: {job}/{arm}")
        for split, city, scores, tiles in (("val", config["source_city"], val, val_tiles),
                                           ("target", config["target_city"], target, target_tiles)):
            path = folder / arm / f"score_{split}.json"
            row = read_json(path)
            require(row["checkpoint_sha256"] == seal["files"][f"{arm}/weights.pt"] and row["split"] == split
                    and row["city"] == city and row["tiles"] == tiles and set(row["scores"]) == set(list(CASES)[:4]),
                    f"U-Net score differs: {job}/{arm}/{split}")
            for case, regions in row["scores"].items():
                require(regions.keys() == scores[case]["wide_dual_stream"].keys(),
                        f"U-Net score regions differ: {job}/{arm}/{split}/{case}")
                scores[case][baseline] = regions
            if split == "target":
                target_hashes[arm] = sha256(path)
    return {"dir": folder.relative_to(ROOT).as_posix(), "source_seal": seal, "target_score_sha256": target_hashes}


def verify_rectangle_queue(direction, release_queue):
    queue = read_json(RECTANGLE / "queue.json")
    seals = read_json(RECTANGLE / "pre_target_freeze.json")
    summary = read_json(RECTANGLE / "summary.json")
    target_hashes = summary["target_score_sha256"]
    expected = {f"{side}/{job['dir']}" for side, schedule in queue["protocols"].items()
                for job in schedule["jobs"]}
    require(not queue["smoke"] and queue["conditions"] == list(CASES)[:4]
            and queue["protocols"][direction] == {
                "jobs": release_queue["jobs"], "sha256": release_queue["protocol_sha256"],
            }
            and len(expected) == 12 and set(seals) == set(target_hashes) == expected
            and queue["fixed_source_freeze_sha256"] == sha256(WIDE_CONTROL / "source_freeze.json")
            and queue["source_queue_sha256"] == sha256(ROOT / "dev_selection/mslcc_rectangle_val/queue.json")
            and summary["runner_sha256"] == sha256(ROOT / "src/run_mslcc_rectangle_target.py"),
            f"Rectangle queue differs from frozen protocol: {direction}")
    return queue, seals, target_hashes


def add_mslcc_rectangle(job, queue, source_hash, target_hash, wide, consumed, splits):
    folder = RECTANGLE / job
    seal_path = folder / "source_freeze.json"
    seal = read_json(seal_path)
    require(sha256(seal_path) == source_hash and set(seal) == {"config.json", "weights.pt", "score_val.json", "train.csv"},
            f"Incomplete rectangle source freeze: {job}")
    verify_files(folder, seal)
    comparison = read_json(folder / "config.json")
    reference = read_json(WIDE_CONTROL / job / "config.json")
    inherited = ("seed", "ratio", "steps", "protocol_sha256", "dataset_manifest_sha256", "model_sha256", "loader_sha256",
                 "label_summary", "source_supervised_tiles", "batch_size", "expert_lr", "weight_decay", "wide_widths",
                 "comparison_weights_sha256")
    require(not comparison["smoke"] and not comparison["amp"]
            and comparison["device"] == queue["device"] and comparison["augmentation"] == queue["training"]
            and comparison["comparison_initial_weights_sha256"] == wide["source_seal"]["initial_weights.pt"]
            and all(comparison[key] == reference[key] for key in inherited)
            and sum_column(folder / "train.csv", "labelled_pixels", reference["steps"]) == consumed,
            f"Rectangle fit differs: {job}")
    target_path = folder / "score_target.json"
    require(sha256(target_path) == target_hash, f"Rectangle target digest differs: {job}")
    for split, city, scores, tiles in splits:
        record = read_json(folder / f"score_{split}.json")
        require(record["checkpoint_sha256"] == seal["weights.pt"] and record["split"] == split
                and record["city"] == city and record["tiles"] == tiles
                and set(record["scores"]) == set(queue["conditions"]), f"Rectangle score differs: {job}/{split}")
        if split == "val":
            require(record["supervised_pixels_consumed"] == consumed, f"Rectangle supervision differs: {job}")
        for case, arms in record["scores"].items():
            regions = arms["rectangle_only"]
            require(regions.keys() == scores[case]["wide_dual_stream"].keys(),
                    f"Rectangle score regions differ: {job}/{split}/{case}")
            scores[case]["wide_rectangle"] = regions
    return {"dir": folder.relative_to(ROOT).as_posix(), "source_seal": seal, "target_score_sha256": target_hash}


def verify_unet_rectangle_suite(rectangle_seals):
    queue = read_json(UNET_RECTANGLE / "queue.json")
    targets = read_json(UNET_RECTANGLE / "summary.json")["target_score_sha256"]
    seals = read_json(UNET_RECTANGLE / "pre_target_freeze.json")
    require(not queue["smoke"] and set(seals) == set(targets) == set(rectangle_seals),
            "Incomplete rectangle U-Net suite")
    for path, digest in queue["hashes"].items():
        require(sha256(Path(path)) == digest, f"Rectangle U-Net dependency changed: {path}")
    return seals, targets


def add_mslcc_unet_rectangle(job, source_hash, target_hash, unet_hash, rectangle_hash, consumed, splits):
    folder = UNET_RECTANGLE / job
    seal_path = folder / "source_freeze.json"
    seal = read_json(seal_path)
    require(sha256(seal_path) == source_hash and set(seal) == {"config.json", "weights.pt", "score_val.json", "train.csv"},
            f"U-Net rectangle source seal differs: {job}")
    verify_files(folder, seal)
    config = read_json(folder / "config.json")
    original = EARLY_UNET / job
    prior_config = read_json(original / "config.json")
    extra = {"original_source_freeze": unet_hash, "wide_rectangle_source_freeze": rectangle_hash,
             "initial_weights_sha256": sha256(original / "initial_weights.pt")}
    require(config == {**prior_config, **extra} and sum_column(folder / "train.csv", "labelled_pixels", config["steps"]) == consumed
            and sha256(folder / "score_target.json") == target_hash, f"U-Net rectangle fit or score changed: {job}")
    for split, city, scores, tiles in splits:
        record = read_json(folder / f"score_{split}.json")
        require(record["checkpoint_sha256"] == seal["weights.pt"] and record["split"] == split
                and record["city"] == city and record["tiles"] == tiles
                and set(record["scores"]) == set(list(CASES)[:4]), f"U-Net rectangle scoring differs: {job}/{split}")
        for case, regions in record["scores"].items():
            require(regions.keys() == scores[case]["early_unet_clean"].keys(),
                    f"U-Net rectangle score regions differ: {job}/{split}/{case}")
            scores[case]["early_unet_rectangle"] = regions
    return {"dir": folder.relative_to(ROOT).as_posix(), "source_seal": seal, "target_score_sha256": target_hash}


def add_rectangle_feature_scores(path, job, city, tiles, digests, scores):
    record = read_json(path)
    require(record["queue_sha256"] == sha256(RECTANGLE_FEATURES / "queue.json")
            and record["split"] == "target" and record["city"] == city and record["tiles"] == tiles
            and record["seed"] == job["seed"] and record["ratio"] == job["ratio"]
            and record["checkpoints_sha256"] == digests
            and set(record["scores"]) == set(list(CASES)[4:]), f"Rectangle feature scores changed: {path}")
    for case, methods in record["scores"].items():
        require(set(methods) == set(digests), f"Rectangle feature score arms differ: {path}/{case}")
        scores[case].update(methods)


def mslcc(direction):
    release = ROOT / "main_results" / f"released_{direction}_20261203"
    curves = ROOT / "corruption_curves" / f"released_{direction}_full_20261203"
    baseline = ROOT / "baselines" / "mssnet_same_split_20261203"
    source, validation, awaiting = collect(release, "val")
    _, targets, pending = collect(release, "target")
    require(not pending and not awaiting, f"Incomplete MSLCC main model: {release}")
    queue = read_json(release / "queue.json")
    unet_seals = verify_unet_queue(direction, queue) if (EARLY_UNET / "summary.json").is_file() else None
    rectangle_queue = verify_rectangle_queue(direction, queue) if (RECTANGLE / "summary.json").is_file() else None
    unet_rectangle = None
    if (UNET_RECTANGLE / "summary.json").is_file():
        require(unet_seals is not None and rectangle_queue is not None, "Rectangle U-Net needs both reference suites")
        unet_rectangle = verify_unet_rectangle_suite(rectangle_queue[1])
    has_feature_scores = (RECTANGLE_FEATURES / "summary.json").is_file()
    if has_feature_scores:
        verify_files(ROOT, read_json(RECTANGLE_FEATURES / "queue.json")["files"])
    release_seals = {row["dir"]: row for row in read_json(release / "pre_target_freeze.json")}
    protocol_path = Path(queue["protocol"])
    require(sha256(protocol_path) == queue["protocol_sha256"], f"Protocol changed: {protocol_path}")
    protocol = read_json(protocol_path)
    jobs = {(r["ratio"], r["seed"]): r["source_mask"] for r in protocol["runs"]}
    train_tiles = [tile for tile in protocol["source_tiles"] if tile["split"] == "train"]
    raw = imread(Path(queue["root"]) / "annotations" / f"{protocol['source_city']}_anno.tif")
    require(protocol["normalization"]["fit_split"] == "source train tiles only" and
            protocol["normalization"]["fit_city"] == protocol["source_city"] and
            not protocol["normalization"]["uses_target_city"], f"Invalid normalization: {protocol_path}")
    groups, external_pending = {}, []
    for rate_name, ratio in RATES.items():
        records = {}
        baseline_group = baseline / f"{direction}_{rate_name}"
        seals_path = baseline_group / "pre_target_freeze.json"
        external_seals = read_json(seals_path) if seals_path.exists() else None
        for seed in SEEDS:
            name = f"{rate_name}_s{seed}"
            run = targets[ratio][seed]
            target = run["scores"]
            val = validation[ratio][seed]["scores"]
            mask = jobs[ratio, seed]
            verify_mslcc_mask(raw, train_tiles, mask, run["label_count"], protocol["tile"], f"{source}/{name}")
            config = read_json(release / name / "config.json")
            source_summary = read_json(release / name / "training_summary.json")
            consumed = sum_column(release / name / "train_experts.csv", "labelled_pixels", config["steps"])
            matched = sum_column(release / name / "train_matched.csv", "labelled_pixels", config["steps"])
            require(consumed == matched == source_summary["supervised_pixels_consumed"]
                    == mask["selected_pixels"],
                    f"Supervision count differs: {source}/{name}")
            wide_control = None
            if (WIDE_CONTROL / "summary.json").is_file():
                wide_control = add_mslcc_wide_control(direction, name, config, release_seals[name], consumed,
                                                     target, val)
            curve = read_json(curves / f"{name}.json")
            require(curve["checkpoint_sha256"] == run["checkpoint_sha256"]
                    and curve["protocol_sha256"] == config["protocol_sha256"]
                    and curve["city"] == protocol["target_city"] and curve["tiles"] == run["tiles"]
                    and curve["max_tiles_requested"] is None and curve["seed"] == seed
                    and curve["split"] == "target" and curve["label_ratio"] == ratio,
                    f"Curve configuration differs: {source}/{name}")
            for case in ("optical_band_drop_2", "sar_feature_noise_0p35"):
                kind, level = CASES[case]
                target[case] = {arm: {r: row["metrics"][arm] for r, row in curve["scores"][kind][level].items()}
                                for arm in curve["scores"][kind][level]["all"]["metrics"]}
            external = baseline_group / name
            score_path = external / "score_target.json"
            baseline_record = None
            if score_path.exists():
                seal = read_json(external / "source_freeze.json")
                require(external_seals is not None and
                        external_seals["baseline_source_seals"][name] == sha256(external / "source_freeze.json")
                        and external_seals["reference_seals"][name] == release_seals[name],
                        f"External pre-test seal differs: {external}")
                verify_files(external, seal["sha256"])
                baseline_config = read_json(external / "config.json")
                verify_files(ROOT.parent / "tmcnet_official_probe", baseline_config["author_source_hashes"])
                external_score = read_json(score_path)
                external_val = read_json(external / "score_val.json")
                baseline_consumed = sum_column(external / "train.csv", "supervised_pixels", config["steps"])
                require(baseline_config["source_mask"] == run["label_count"]
                        and baseline_config["protocol_sha256"] == config["protocol_sha256"]
                        and baseline_config["dataset_manifest_sha256"] == config["dataset_manifest_sha256"]
                        and baseline_config["code_sha256"] == sha256(ROOT / "src" / "run_mssnet_mslcc.py")
                        and baseline_config["steps"] == config["steps"] and not baseline_config["pretrained"]
                        and baseline_consumed == seal["supervised_pixels_consumed"] == consumed
                        and external_score["weights_sha256"] == external_val["weights_sha256"] == seal["sha256"]["weights.pt"]
                        and external_score["city"] == protocol["target_city"] and external_score["tiles"] == run["tiles"]
                        and external_val["city"] == protocol["source_city"]
                        and external_val["tiles"] == validation[ratio][seed]["tiles"],
                        f"External comparison setup differs: {external}")
                for case, item in external_score["scores"].items():
                    target[case]["mssnet_scratch"] = item
                for case, item in external_val["scores"].items():
                    val.setdefault(case, {})["mssnet_scratch"] = item
                baseline_record = {"dir": external.relative_to(ROOT).as_posix(), "source_seal": seal}
            else:
                external_pending.append(f"{direction}/{name}")
            unet = None
            if unet_seals is not None:
                unet = add_mslcc_unet(direction, name, config, release_seals[name], unet_seals, consumed,
                                     target, val, run["tiles"], validation[ratio][seed]["tiles"])
            rectangle = None
            unet_rectangle_record = None
            feature_digest = None
            if rectangle_queue is not None:
                rect_queue, rect_seals, rect_targets = rectangle_queue
                job = f"{direction}/{name}"
                splits = (("val", config["source_city"], val, validation[ratio][seed]["tiles"]),
                          ("target", config["target_city"], target, run["tiles"]))
                rectangle = add_mslcc_rectangle(job, rect_queue, rect_seals[job], rect_targets[job],
                                               wide_control, consumed, splits)
                if unet_rectangle is not None:
                    seals, targets_by_job = unet_rectangle
                    unet_rectangle_record = add_mslcc_unet_rectangle(job, seals[job], targets_by_job[job],
                                                                    unet_seals[job], rect_seals[job], consumed, splits)
                if has_feature_scores:
                    digests = {"wide_dual_stream": run["checkpoint_sha256"], "wide_rectangle": rectangle["source_seal"]["weights.pt"],
                               "wide_fixed": wide_control["source_seal"]["weights.pt"]}
                    path = RECTANGLE_FEATURES / direction / f"{name}.json"
                    add_rectangle_feature_scores(path, next(j for j in queue["jobs"] if j["dir"] == name),
                                                 config["target_city"], run["tiles"], digests, target)
                    feature_digest = sha256(path)
            support = verify_scores(target, f"{source}/{name}/target")
            verify_scores(val, f"{source}/{name}/validation")
            records[seed] = {
                "target": target, "val": val, "support": support, "mask": run["label_count"],
                "supervised_exposures": consumed, "expert_updates": config["steps"],
                "learned_strength": run["strength"], "fixed_strength": run["fixed_strength"],
                "checkpoint_sha256": run["checkpoint_sha256"],
                "dir": (release / name).relative_to(ROOT).as_posix(),
                "mssnet": baseline_record, "wide_fixed": wide_control, "early_unet": unet, "wide_rectangle": rectangle,
                "early_unet_rectangle": unet_rectangle_record, "rectangle_feature_score_sha256": feature_digest,
            }
        groups[rate_name] = aggregate(records)
    return {"direction": source, "rates": groups, "pending": external_pending,
            "complexity": targets[.01][123]["complexity"]}


def verify_augsburg_run(root, name, protocol_path, ids, support, baseline):
    folder = root / name
    pre_target = read_json(root / "pre_target_freeze.json")
    protocol_hash = sha256(protocol_path)
    seal_path = folder / "source_freeze.json"
    require(pre_target["protocol_sha256"] == protocol_hash
            and pre_target["jobs"][name] == sha256(seal_path), f"Pre-test freeze differs: {folder}")
    seal = read_json(seal_path)
    verify_files(folder, seal["files"])
    config = read_json(folder / "config.json")
    rate, seed = name.split("_s")
    require(config["protocol_sha256"] == protocol_hash and config["rate"] == rate
            and config["seed"] == int(seed) and not config["smoke"], f"Invalid configuration: {folder}")
    if baseline:
        verify_files(ROOT, config["files_sha256"])
    target, val = (read_json(folder / f"score_{split}.json") for split in ("target", "val"))
    require(target["weights_sha256"] == seal["files"]["weights.pt"], f"Wrong weights: {folder}")
    if baseline:
        require(target["pca_sha256"] == seal["files"]["pca.npz"], f"Wrong PCA: {folder}")
        target["scores"] = {case: {"spcnet": data} for case, data in target["scores"].items()}
        val["scores"] = {case: {"spcnet": data} for case, data in val["scores"].items()}
    for split, scored in (("target", target), ("val", val)):
        require(scored["chip_ids"] == ids[split], f"Wrong Augsburg {split} chips: {folder}")
        verify_scores(scored["scores"], f"{folder}/{split}", support[split])
    return config, seal, target, val


def add_spcnet_augmentation_pair(name, path, ids, support, anchor_config, anchor_seal, target, val):
    folder = SPCNET_PAIR / name
    freeze = read_json(SPCNET_PAIR / "pre_target_freeze.json")
    queue = read_json(SPCNET_PAIR / "queue.json")
    seal_path = folder / "source_freeze.json"
    require(freeze["protocol_sha256"] == sha256(path) and freeze["jobs"][name] == sha256(seal_path),
            f"SPCNet pair pre-test seal differs: {name}")
    seal = read_json(seal_path)
    verify_files(folder, seal["files"])
    config = read_json(folder / "config.json")
    inherited = ("author_commit", "protocol_sha256", "rate", "seed", "model", "pca_components", "window",
                 "epochs", "train_batch", "lr", "conditions")
    require(not config["smoke"] and not queue["smoke"]
            and all(config[key] == anchor_config[key] for key in inherited)
            and seal["files"]["pca.npz"] == anchor_seal["files"]["pca.npz"]
            and config["training_code_sha256"] == queue["training_code_sha256"]
            == sha256(ROOT / "src" / "run_spcnet_augsburg_degradation.py"),
            f"SPCNet pair config differs: {name}")
    target_hashes = {}
    for arm, method in (("clean", "spcnet_clean_pair"), ("fixed", "spcnet_fixed")):
        log = folder / arm / "train.csv"
        exposures = sum_column(log, "supervised_centers", config["epochs"])
        require(exposures == anchor_seal["supervised_centers_seen"] == seal["exposures"][arm],
                f"SPCNet pair supervision differs: {name}/{arm}")
        for split, combined in (("val", val), ("target", target)):
            score_file = folder / arm / f"score_{split}.json"
            scored = read_json(score_file)
            require(scored["chip_ids"] == ids[split] and scored["weights_sha256"] == seal["files"][f"{arm}/weights.pt"]
                    and scored["pca_sha256"] == seal["files"]["pca.npz"]
                    and set(scored["scores"]) == set(config["conditions"]),
                    f"SPCNet pair score differs: {name}/{arm}/{split}")
            case_scores = {case: {method: regions} for case, regions in scored["scores"].items()}
            verify_scores(case_scores, f"{name}/{arm}/{split}", support[split])
            for case, values in case_scores.items():
                combined["scores"][case].update(values)
            if split == "target":
                target_hashes[arm] = sha256(score_file)
    return {"dir": folder.relative_to(ROOT).as_posix(), "source_seal": seal, "target_score_sha256": target_hashes}


def augsburg():
    prepared = ROOT / "protocols" / "augsburg_hsi_sar_spatial"
    path = prepared / "protocol.json"
    protocol = read_json(path)
    verify_files(prepared, protocol["files"])
    archive = Path(protocol["archive"])
    require(sha256(archive) == protocol["archive_sha256"], f"Raw data changed: {archive}")
    ids, support = protocol["split_indices"], protocol["split_counts_by_class"]
    require(len(set().union(*ids.values())) == sum(map(len, ids.values())) == 70,
            "Augsburg splits overlap or do not cover the frozen chips")
    main = ROOT / "main_results" / "augsburg_hsi_sar_20261204"
    baseline = ROOT / "baselines" / "spcnet_augsburg_9patch_20261204"
    labels = np.load(prepared / "labels.npy", mmap_mode="r")
    eligible = labels[ids["train"]].ravel()
    require(np.count_nonzero(eligible < len(protocol["class_names"])) == protocol["train_eligible_labels"],
            "Unexpected Augsburg label denominator")
    groups, pending = {}, []
    with np.load(prepared / "sparse_masks.npz") as masks:
        for rate in RATES:
            records = {}
            for seed in SEEDS:
                name = f"{rate}_s{seed}"
                mask = masks[name]
                counts = protocol["class_quotas"][rate]
                require(len(mask) == sum(counts) and np.all(np.diff(mask) > 0)
                        and np.bincount(eligible[mask]).tolist() == counts
                        and np.isin(masks[f"0p5_s{seed}"], masks[f"1p0_s{seed}"]).all(),
                        f"Wrong Augsburg labelled pixels: {name}")
                config, seal, target, val = verify_augsburg_run(main, name, path, ids, support, False)
                experts = sum_column(main / name / "train_experts.csv", "labelled_pixels", config["expert_steps"])
                endpoint = sum_column(main / name / "train_matched.csv", "labelled_pixels", config["expert_steps"])
                require(experts == endpoint == seal["supervised_exposures"], f"Label exposures differ: {name}")
                baseline_record = None
                pair_record = None
                if (baseline / name / "score_target.json").exists():
                    ext_conf, ext_seal, ext_target, ext_val = verify_augsburg_run(
                        baseline, name, path, ids, support, True)
                    exposed = sum_column(baseline / name / "train.csv", "supervised_centers", ext_conf["epochs"])
                    require(exposed == ext_seal["supervised_centers_seen"] == len(mask) * ext_conf["epochs"],
                            f"SPCNet supervision differs: {name}")
                    for scored, external in ((target, ext_target), (val, ext_val)):
                        for case, methods in external["scores"].items():
                            scored["scores"][case].update(methods)
                    baseline_record = {"dir": (baseline / name).relative_to(ROOT).as_posix(),
                                       "source_seal": ext_seal}
                    pair_dir = SPCNET_PAIR / name
                    if all((pair_dir / arm / "score_target.json").is_file() for arm in ("clean", "fixed")):
                        pair_record = add_spcnet_augmentation_pair(name, path, ids, support, ext_conf, ext_seal, target, val)
                else:
                    pending.append(name)
                observed = verify_scores(target["scores"], name, support["target"])
                records[seed] = {
                    "target": target["scores"], "val": val["scores"], "support": observed,
                    "label_count": len(mask), "class_counts": counts, "supervised_exposures": experts,
                    "expert_updates": config["expert_steps"],
                    "learned_strength": seal["learned_strength"],
                    "checkpoint_sha256": target["weights_sha256"],
                    "dir": (main / name).relative_to(ROOT).as_posix(), "spcnet": baseline_record,
                    "spcnet_augmentation_pair": pair_record,
                }
            groups[rate] = aggregate(records)
    return {"direction": "Augsburg spatial holdout", "rates": groups, "pending": pending,
            "protocol_sha256": sha256(path), "class_names": protocol["class_names"],
            "archive_sha256": protocol["archive_sha256"], "source_eligible": protocol["train_eligible_labels"],
            "complexity": augsburg_complexity()}


def augsburg_complexity():
    import torch
    from torch import nn
    from run_augsburg import models
    from run_mslcc_experiments import init_routers

    torch.set_num_threads(2)
    device = torch.device("cpu")
    experts = models(SEEDS[0], device)
    optical = torch.zeros((1, 180, 40, 40))
    sar = torch.zeros((1, 4, 40, 40))
    router = init_routers(SEEDS[0], device)["learned_local"]
    operations = {}

    def profile(model, *observations):
        counts = []

        def count(layer, _inputs, output):
            counts.append(output.numel() * (layer.in_channels // layer.groups) * math.prod(layer.kernel_size))

        hooks = [layer.register_forward_hook(count) for layer in model.modules() if isinstance(layer, nn.Conv2d)]
        result = model.eval()(*observations)
        for hook in hooks:
            hook.remove()
        return result, {"parameters": sum(p.numel() for p in model.parameters()), "conv_macs": sum(counts)}

    with torch.inference_mode():
        ref, operations["reference"] = profile(experts["reference"], optical, sar)
        rob, operations["learned"] = profile(experts["learned"], optical, sar)
        _, operations["router"] = profile(router, ref, rob, optical, sar)
        _, operations["wide_fixed"] = profile(experts["wide_fixed"], optical, sar)
    operations["learned_local_inference"] = {
        key: sum(operations[arm][key] for arm in ("reference", "learned", "router"))
        for key in ("parameters", "conv_macs")
    }
    return operations


def aggregate(records):
    first = records[SEEDS[0]]
    require(all(r["support"] == first["support"] for r in records.values()), "Class support varies by seed")
    return {
        "conditions": combine(records, "target"),
        "source_validation_conditions": combine(records, "val"),
        "target_class_support": {
            case: {r: first["support"][case, r] for c, r in first["support"] if c == case}
            for case in first["target"]
        },
        "runs": {seed: {k: v for k, v in row.items() if k not in ("target", "val", "support")}
                 for seed, row in records.items()},
    }


def complexity_markdown(groups):
    mslcc = groups["berlin_to_munich"]
    augsburg = groups["augsburg"]
    rows = []
    for group, entries in ((mslcc, (("reference", "MSLCC 单专家"), ("learned_local_inference", "MSLCC 完整模型"),
                                    ("wide_dual_stream", "MSLCC 近容量双流"))),
                           (augsburg, (("learned_local_inference", "Augsburg 完整模型"),
                                       ("wide_fixed", "Augsburg 加宽固定退化专家")))):
        input_size = "96×96，RTX 5070 Laptop" if group is mslcc else "40×40，i7‑14650HX"
        for key, label in entries:
            value = group["complexity"][key]
            rows.append((label, input_size, value["parameters"], value["conv_macs"]))
    for group, key, label, parameters, macs, size in (
        (mslcc, "mssnet", "MSSNet 随机初始化", "parameters_registered", "conv_macs", "96×96，RTX 5070 Laptop"),
        (augsburg, "spcnet", "SPCNet", "parameters", "nn_conv2d_macs_per_center", "9×9，每中心像素，i7‑14650HX"),
    ):
        arm = group["rates"]["1p0"]["runs"][123][key]
        if arm:
            cost = arm["source_seal"]["complexity"]
            rows.append((label, size, cost[parameters], cost[macs]))
    unet = mslcc["rates"]["1p0"]["runs"][123]["early_unet"]
    if unet:
        cost = unet["source_seal"]["complexity"]
        rows.append(("早期融合 U-Net", "96×96，RTX 5070 Laptop", cost["parameters"], cost["conv_macs"]))
    return ["", "## 推理成本", "",
            "| 方法 | 单次输入与设备 | 参数量 | 卷积 MACs | 卷积 FLOPs |",
            "|---|---|---:|---:|---:|",
            *(f"| {label} | {size} | {parameters:,} | {macs:,} | {2 * macs:,} |"
              for label, size, parameters, macs in rows),
            "", "卷积 FLOPs 按一次乘加计两次浮点操作。归一化、排序、插值、注意力及 PCA 等算子不在卷积计数中。",
            "MSSNet 列出已注册参数，首个封存种子的实际获梯度参数为 210,923,240。SPCNet 每个 9×9 窗口仅输出中心像素。"]


def markdown(groups):
    title = ["# 项目二同协议评分汇总", "",
             "每组三个种子为 123、456、789。指标为百分数的均值 ± 样本标准差。",
             "配对差用百分点。完整明细见同名 JSON，含验证结果、逐类 IoU 和逐种子差值。", ""]
    table = ["| 数据与标注 | 条件 | 完整模型 OA | Macro-F1 | mIoU | 局部减全局 | 局部减鲁棒 | 近容量双流 mIoU | 加宽固定退化 mIoU | 外部基线 mIoU |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, group in groups.items():
        external = "spcnet" if key == "augsburg" else "mssnet_scratch"
        for rate, data in group["rates"].items():
            for name, condition in data["conditions"].items():
                methods, paired = condition["methods"], condition["paired"]
                primary = methods["learned_local"]["all"]
                scores = [format_percent(primary[k]) for k in METRICS]
                scores += [format_percent(paired[k]["all"]["miou"])
                           for k in ("local_minus_global", "local_minus_robust")]
                for method in ("wide_dual_stream", "wide_fixed", external):
                    row = methods.get(method, {}).get("all")
                    scores.append(format_percent(row["miou"]) if row else "—")
                table.append("| " + " | ".join([f"{key} {100 * RATES[rate]:g}%", name, *scores]) + " |")
    pending = [run for group in groups.values() for run in group["pending"]]
    details = ["", "外部基线为 MSLCC 上从随机权重训练的 MSSNet，以及 Augsburg 上作者结构的 SPCNet。",
               "组内三个种子齐全时才展示外部均值。SPCNet 运行了干净和 50% 光学遮挡两项。",
               "MSLCC 缺带与 SAR 噪声使用损坏曲线相同强度下的评分。SAR 加噪作用于标准化特征。"]
    if pending:
        details += ["", f"尚待出分的外部配置（共 {len(pending)} 组）为 " + "、".join(pending) + "。"]
    return "\n".join(title + table + details + augmentation_markdown(groups) + rectangle_markdown(groups)
                     + unet_markdown(groups) + unet_rectangle_markdown(groups) + complexity_markdown(groups)) + "\n"


def rectangle_markdown(groups):
    rows = []
    for direction in ("berlin_to_munich", "munich_to_berlin"):
        for rate, data in groups[direction]["rates"].items():
            for case in CASES:
                methods, paired = (data["conditions"][case][key] for key in ("methods", "paired"))
                if "wide_rectangle" not in methods:
                    continue
                values = [methods[key]["all"]["miou"] for key in ("wide_dual_stream", "wide_rectangle", "wide_fixed")]
                values.extend(paired[key]["all"]["miou"] for key in
                              ("rectangle_minus_wide", "wide_fixed_minus_rectangle", "local_minus_rectangle"))
                cells = " | ".join(format_percent(value) for value in values)
                rows.append(f"| {direction} {100 * RATES[rate]:g}% | {case} | {cells} |")
    if not rows:
        return []
    return ["", "## MSLCC 仅矩形遮挡对照", "",
            "三臂共享加宽骨干、初始化、标签、更新数和评价像素。矩形与组合退化两臂共享损坏事件。"
            "这一对照在原目标评分后确定。受损区的分数保存在同名 JSON。缺带一次屏蔽两个光学波段。"
            "SAR 加噪强度为 0.35 个源训练标准化单位。", "",
            "| 方向与标注 | 条件 | 干净训练 mIoU | 仅矩形 mIoU | 组合固定 mIoU | 矩形减干净训练 | 组合固定减矩形 | 完整模型减矩形 |",
            "|---|---|---:|---:|---:|---:|---:|---:|", *rows]


def unet_markdown(groups):
    rows = []
    for direction in ("berlin_to_munich", "munich_to_berlin"):
        for rate, data in groups[direction]["rates"].items():
            for condition in list(CASES)[:4]:
                scores = data["conditions"][condition]
                if "early_unet_fixed" not in scores["methods"]:
                    continue
                values = [scores["methods"][key]["all"]["miou"] for key in UNET_ARMS.values()]
                values.extend(scores["paired"][key]["all"]["miou"] for key in (
                    "unet_fixed_minus_clean", "local_minus_unet_fixed", "wide_fixed_minus_unet_fixed",
                ))
                cells = " | ".join(format_percent(value) for value in values)
                rows.append(f"| {direction} {100 * RATES[rate]:g}% | {condition} | {cells} |")
    if not rows:
        return []
    return ["", "## MSLCC 早期融合 U-Net", "",
            "参考 Güneş 的早期融合结构（DOI `10.3390/land15071289`）独立实现低标注适配。"
            "两臂共享初始化、标签、源预处理、样本顺序和更新数。这一对照在原目标评分后确定。", "",
            "| 方向与标注 | 条件 | U-Net 干净训练 mIoU | U-Net 固定退化 mIoU | 固定减干净训练 | 完整模型减 U-Net 固定 | 加宽固定减 U-Net 固定 |",
            "|---|---|---:|---:|---:|---:|---:|", *rows]


def unet_rectangle_markdown(groups):
    rows = []
    for direction in ("berlin_to_munich", "munich_to_berlin"):
        for rate, data in groups[direction]["rates"].items():
            for case in list(CASES)[:4]:
                methods, paired = (data["conditions"][case][key] for key in ("methods", "paired"))
                if "early_unet_rectangle" not in methods:
                    continue
                values = [methods["early_unet_rectangle"]["all"]["miou"]]
                values.extend(paired[key]["all"]["miou"] for key in (
                    "unet_rectangle_minus_clean", "local_minus_unet_rectangle", "wide_rectangle_minus_unet_rectangle",
                ))
                cells = " | ".join(format_percent(value) for value in values)
                rows.append(f"| {direction} {100 * RATES[rate]:g}% | {case} | {cells} |")
    if not rows:
        return []
    return ["", "## MSLCC 早期融合 U-Net 的矩形遮挡配对", "",
            "U-Net 沿用干净训练臂和组合固定臂的初始化与训练预算。项目加宽双流使用同一矩形遮挡策略。"
            "完整模型沿用原配方。这一对照在原目标评分后确定。", "",
            "| 方向与标注 | 条件 | U-Net 矩形 mIoU | U-Net 矩形减 U-Net 干净 | 完整模型减 U-Net 矩形 | 加宽矩形减 U-Net 矩形 |",
            "|---|---|---:|---:|---:|---:|", *rows]


def augmentation_markdown(groups):
    wide = []
    for dataset in ("berlin_to_munich", "munich_to_berlin"):
        for rate, data in groups[dataset]["rates"].items():
            for case in ("clean", "optical_box_50"):
                paired = data["conditions"][case]["paired"]
                if "wide_fixed_minus_wide" in paired:
                    values = [format_percent(paired[key]["all"]["miou"]) for key in
                              ("wide_fixed_minus_wide", "wide_fixed_minus_fixed", "local_minus_wide_fixed")]
                    wide.append("| " + " | ".join([f"{dataset} {100 * RATES[rate]:g}%", case, *values]) + " |")
    spcnet = []
    for rate, data in groups["augsburg"]["rates"].items():
        for case in ("clean", "optical_box_50"):
            methods, paired = (data["conditions"][case][k] for k in ("methods", "paired"))
            if not all(methods.get(k, {}).get("all") for k in ("spcnet_clean_pair", "spcnet_fixed")):
                continue
            values = [format_percent(methods[key]["all"]["miou"]) for key in ("spcnet_clean_pair", "spcnet_fixed")]
            values += [format_percent(paired[key]["all"]["miou"]) for key in
                       ("spcnet_fixed_minus_clean", "spcnet_fixed_minus_wide_fixed")]
            spcnet.append("| " + " | ".join([f"{100 * RATES[rate]:g}%", case, *values]) + " |")
    lines = []
    if wide:
        lines += ["", "## MSLCC 近容量固定退化对照", "",
                  "同一加宽骨干匹配初始化、训练样本顺序和更新数。差值以 mIoU 百分点计。该对照在原目标评分后确定。", "",
                  "| 数据与标注 | 条件 | 加宽固定减无退化加宽 | 加宽固定减原固定 | 完整模型减加宽固定 |",
                  "|---|---|---:|---:|---:|", *wide]
    if spcnet:
        lines += ["", "## Augsburg 的 SPCNet 同退化对照", "",
                  "两臂用 GPU 的 FP32 配方重新训练，共享初始化、标签、PCA、训练步数和随机翻转。固定退化在标准化图块上施加，再作 PCA。两臂均在原目标评分后确定。", "",
                  "| 标注率 | 条件 | SPCNet 干净训练 mIoU | SPCNet 固定退化 mIoU | 固定减干净训练 | SPCNet 固定减项目加宽固定 |",
                  "|---|---|---:|---:|---:|---:|", *spcnet]
    return lines


def main():
    groups = {"berlin_to_munich": mslcc("b2m"), "munich_to_berlin": mslcc("m2b"),
              "augsburg": augsburg()}
    stem = ROOT / "reports" / "project2_verified_results"
    outputs = {stem.with_suffix(".json"): dumps(groups, indent=2, ensure_ascii=False) + "\n",
               stem.with_suffix(".md"): markdown(groups)}
    for path, content in outputs.items():
        pending = path.with_suffix(path.suffix + ".tmp")
        pending.write_text(content, encoding="utf-8")
        pending.replace(path)
    print(stem)


if __name__ == "__main__":
    main()

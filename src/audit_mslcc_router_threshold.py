"""Test a frozen expert-switch threshold on two spatial folds of MSLCC source validation."""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch.utils.data import Subset

from audit_mslcc_router_errors import ROUTER_RUN
from diagnose_mslcc_rectangle_routing import ARM, CONDITIONS
from run_mslcc_experiments import IGNORE_INDEX, LocalExpertRiskRouter, MSLCCSourceDataset, batches, inputs, write_json
from run_mslcc_wide_fixed import DIRECTIONS, RELEASE, init_experts
from score_mslcc_robustness import corrupt
from summarize_mslcc_release import describe, read_json, sha256
from summarize_project2_results import RECTANGLE, ROOT, require, verify_files
from train_project2_mslcc import CLASS_NAMES, metrics_from_confusion


DEVICE = torch.device("cpu")
N_CLASSES = len(CLASS_NAMES)
N_INTERVALS = 20
THRESHOLDS = [i / N_INTERVALS for i in range(N_INTERVALS)] + [None]
CLEAN_TOLERANCE = .005
BLOCK_WIDTH = 384
METHODS = ("reference", "robust", "average", "global", "local")
FOLDS = ("west", "east")


def spatial_folds(data, smoke):
    buffer_column = data.tiles[0]["spatial_shape"][1] // (2 * BLOCK_WIDTH)
    columns = {"west": lambda x: x < buffer_column, "east": lambda x: x > buffer_column}
    indices = {name: [i for i, tile in enumerate(data.tiles) if include(tile["x0"] // BLOCK_WIDTH)]
               for name, include in columns.items()}
    require(all(indices.values()), "Empty source validation fold")
    if smoke:
        indices = {name: ids[:12] for name, ids in indices.items()}
    return indices, buffer_column


def confusion(labels, predictions):
    codes = labels * N_CLASSES + predictions
    return np.bincount(codes, minlength=N_CLASSES**2).reshape(N_CLASSES, N_CLASSES)


def switching_histogram(labels, predictions, intervals):
    codes = (intervals * N_CLASSES + labels) * N_CLASSES + predictions
    return np.bincount(codes, minlength=N_INTERVALS * N_CLASSES**2).reshape(-1, N_CLASSES, N_CLASSES)


@torch.inference_mode()
def collect(data, city, reference, robust, local, global_gate):
    matrices = {case: {arm: np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64) for arm in METHODS}
                for case, *_ in CONDITIONS}
    histograms = {case: np.zeros((2, N_INTERVALS, N_CLASSES, N_CLASSES), dtype=np.int64)
                  for case, *_ in CONDITIONS}
    for batch in batches(data, 16, DEVICE):
        optical, sar, labels = inputs(batch, DEVICE)
        valid = labels != IGNORE_INDEX
        target = labels[valid].numpy()
        for case, kind, level in CONDITIONS:
            opt, radar, _ = corrupt(optical, sar, batch["tile"], city, kind, level)
            ref, rob = reference(opt, radar), robust(opt, radar)
            route = local(ref, rob, opt, radar)
            predicted = {"reference": ref[0], "robust": rob[0], "average": route["ref_prob"] + route["rob_prob"],
                         "global": global_gate(ref, rob, opt, radar)["prob"], "local": route["prob"]}
            predicted = {arm: values.argmax(1)[valid].numpy() for arm, values in predicted.items()}
            for arm, values in predicted.items():
                matrices[case][arm] += confusion(target, values)
            disagreement = predicted["reference"] != predicted["robust"]
            weights = route["weights"][:, 0][valid].numpy()[disagreement]
            intervals = np.searchsorted(THRESHOLDS[1:-1], weights, side="right")
            for hist, arm in zip(histograms[case], ("reference", "robust"), strict=True):
                hist += switching_histogram(target[disagreement], predicted[arm][disagreement], intervals)
    result = {}
    for case, controls in matrices.items():
        support = controls["robust"].sum(axis=1)
        require(support.sum() > 0 and all(np.array_equal(matrix.sum(axis=1), support)
                                          for matrix in controls.values()), "Control support differs")
        ref_hist, rob_hist = histograms[case]
        require(np.array_equal(ref_hist.sum(2), rob_hist.sum(2)), "Switching histograms differ in support")
        change = np.cumsum((ref_hist - rob_hist)[::-1], axis=0)[::-1]
        candidates = np.concatenate((controls["robust"] + change, controls["robust"][None]))
        require(np.all(candidates >= 0) and np.all(candidates.sum(2) == support), "Invalid switching counts")
        switch_count = np.append(rob_hist.sum(axis=(1, 2))[::-1].cumsum()[::-1], 0)
        result[case] = {"controls": {arm: metrics_from_confusion(matrix) for arm, matrix in controls.items()},
                        "candidates": [{**metrics_from_confusion(matrix), "switched_pixels": int(count)}
                                       for matrix, count in zip(candidates, switch_count, strict=True)]}
    return result


def threshold_summary(records):
    def gain(row, fold, case, index, base="robust"):
        score = row[fold][case]
        return score["candidates"][index]["miou"] - score["controls"][base]["miou"]

    result = {}
    for evaluation, calibration in (FOLDS, FOLDS[::-1]):
        curve = [{"min_reference_weight": threshold,
                  "clean_gain": mean(gain(row, calibration, "clean", index) for row in records.values()),
                  "masked_gain": mean(gain(row, calibration, "optical_box_50", index) for row in records.values())}
                 for index, threshold in enumerate(THRESHOLDS)]
        feasible = [i for i, row in enumerate(curve) if row["clean_gain"] >= -CLEAN_TOLERANCE]
        selected = max(feasible, key=lambda i: (curve[i]["masked_gain"], i))
        result[evaluation] = {"calibration_fold": calibration, "selected": curve[selected],
                              "calibration_curve": curve, "evaluation": {}}
        for case, *_ in CONDITIONS:
            case_rows = {seed: row[evaluation][case] for seed, row in records.items()}
            result[evaluation]["evaluation"][case] = {
                "gain": {base: describe({seed: gain(row, evaluation, case, selected, base)
                                         for seed, row in records.items()}) for base in METHODS},
                "selected_scores": {seed: row["candidates"][selected] for seed, row in case_rows.items()},
                "controls": {seed: row["controls"] for seed, row in case_rows.items()},
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=False)
    router_queue = ROUTER_RUN / "queue.json"
    rectangle_index = RECTANGLE / "pre_target_freeze.json"
    earlier_audit = ROOT / "dev_selection" / "mslcc_router_errors_cpu"
    verify_files(ROOT, read_json(router_queue)["sha256"])
    rectangle_seals = read_json(rectangle_index)
    write_json(args.out / "queue.json", {
        "scope": "Existing 1% source development, after original target scoring. Dense source validation labels for threshold selection only.",
        "split": "West and east sets of source validation tiles with the central 384-pixel block column excluded",
        "selection": "Best mean three-seed masked mIoU gain over robust on the opposite fold subject to the mean clean loss limit. Ties favor fewer switches.",
        "rule": "Switch to reference on disagreements if the frozen reference-router weight reaches the threshold. Null means always robust.",
        "thresholds": THRESHOLDS, "clean_tolerance": CLEAN_TOLERANCE, "conditions": CONDITIONS,
        "threads": args.threads, "torch": str(torch.__version__), "smoke": args.smoke,
        "sha256": {path.relative_to(ROOT).as_posix(): sha256(path)
                   for path in (Path(__file__), router_queue, rectangle_index, RELEASE / "model.py")},
    })

    summary = {}
    for direction in DIRECTIONS[:1] if args.smoke else DIRECTIONS:
        release = ROOT / "main_results" / f"released_{direction}_20261203"
        queue = read_json(release / "queue.json")
        raw, protocol_path = Path(queue["root"]), Path(queue["protocol"])
        require(sha256(protocol_path) == queue["protocol_sha256"], f"Protocol differs: {direction}")
        protocol = read_json(protocol_path)
        city = protocol["source_city"]
        manifest = read_json(protocol_path.with_name("mslcc_dataset_manifest.json"))
        source_files = {item["relative_path"]: item["sha256"] for item in manifest["files"]
                        if city in item["relative_path"].lower()}
        require(len(source_files) == 3, f"Expected three source rasters: {city}")
        verify_files(raw, source_files)
        sealed = {entry["dir"]: entry["weights_sha256"] for entry in read_json(release / "pre_target_freeze.json")}
        jobs = [job for job in queue["jobs"] if float(job["ratio"]) == .01]
        records = {}
        for job in jobs[:1] if args.smoke else jobs:
            name, seed = job["dir"], job["seed"]
            key = f"{direction}/{name}"
            reference_hash = sealed[name]
            verify_files(release / name, {"weights.pt": reference_hash})
            rectangle, routed = RECTANGLE / key, ROUTER_RUN / key
            verify_files(rectangle, {"source_freeze.json": rectangle_seals[key]})
            robust_hash = read_json(rectangle / "source_freeze.json")["weights.pt"]
            verify_files(rectangle, {"weights.pt": robust_hash})
            audit = read_json(earlier_audit / f"{direction}_{name}.json")
            verify_files(routed, {"source_freeze.json": audit["router_seal_sha256"]})
            router_seal = read_json(routed / "source_freeze.json")
            verify_files(routed, router_seal)
            config = read_json(routed / "config.json")
            require(config["seed"] == seed and config["protocol_sha256"] == queue["protocol_sha256"]
                    and config["checkpoint_sha256"] == {"reference": reference_hash, "robust": robust_hash},
                    f"Wrong frozen model for {key}")

            data = MSLCCSourceDataset(raw, protocol, "val", .01, seed)
            folds, buffer = spatial_folds(data, args.smoke)
            reference = init_experts(seed, DEVICE)[ARM].eval()
            reference.load_state_dict(torch.load(release / name / "weights.pt", map_location=DEVICE,
                                                 weights_only=True)["experts"][ARM])
            robust = deepcopy(reference)
            robust.load_state_dict(torch.load(rectangle / "weights.pt", map_location=DEVICE, weights_only=True))
            weights = torch.load(routed / "router_weights.pt", map_location=DEVICE, weights_only=True)
            routers = {arm: LocalExpertRiskRouter(1., arm).eval() for arm in ("local", "global")}
            for arm, router in routers.items():
                router.load_state_dict(weights[arm])
            records[seed] = {fold: collect(Subset(data, ids), city, reference, robust, routers["local"], routers["global"])
                             for fold, ids in folds.items()}
            write_json(args.out / f"{direction}_{name}.json", {
                "city": city, "seed": seed, "buffer_column": buffer, "window_indices": folds,
                "protocol_sha256": queue["protocol_sha256"], "weights_sha256": {
                    "reference": reference_hash, "robust": robust_hash, "routers": router_seal["router_weights.pt"]},
                "scores": records[seed],
            })
            print(f"{city} seed {seed}: {len(folds['west'])} west / {len(folds['east'])} east windows", flush=True)
        summary[city] = threshold_summary(records)
    write_json(args.out / "summary.json", summary)


if __name__ == "__main__":
    main()

"""Recalculate article metrics from frozen predictions and verify completed fits."""

from __future__ import annotations

import argparse
import csv
from itertools import product
from json import dumps
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from audit_spatial_uncertainty import paired_interval
from summarize_mslcc_release import read_json, sha256
from summarize_project2_results import ROOT, require, verify_files


DIRECTIONS = ("b2m", "m2b")
SEEDS = (123, 456, 789)
RATES = ("1p0", "0p5")
CLASSES = ("agriculture", "forest", "built_up", "water")
EARTH_CLASSES = ("background", "building", "road", "water", "barren", "forest", "agriculture", "playground")
CASES = ("clean", "optical_box_50")
REGIONS = ("all", "damaged", "undamaged")
ROUTE = ROOT / "ablations" / "mslcc_route_grid_target_replay_20261204"
FILL = ROOT / "ablations" / "mslcc_occlusion_fill_20261204"
AREA = ROOT / "dev_selection" / "mslcc_area_confirm_20261204"
MSS = ROOT / "baselines" / "mslcc_mssnet_rectangle_20261204"
EARTH = ROOT / "main_results" / "earthmiss_router_casablanca_rotterdam_20261204"
EXPOSURES = {"b2m": (2080, 370842), "m2b": (1438, 248951)}


def stats(values):
    return {"mean": mean(values.values()), "sd": stdev(values.values()), "by_seed": values}


def compatible(actual, expected, label):
    require(np.allclose(actual, expected, atol=1e-12, rtol=0), f"Metric differs: {label}")


def scores(matrix, classes=CLASSES, only_present=False):
    matrix = np.asarray(matrix)
    require(matrix.shape == (len(classes), len(classes)) and (matrix >= 0).all(), "Invalid confusion matrix")
    n = matrix.sum()
    tp = matrix.diagonal()
    populations = matrix.sum(1)
    votes = matrix.sum(0)
    mask = populations > 0 if only_present else np.ones(len(classes), dtype=bool)
    union = populations + votes - tp
    iou = np.divide(tp, union, out=np.zeros(len(tp)), where=union > 0)
    f1 = np.divide(2 * tp, populations + votes, out=np.zeros(len(tp)), where=populations + votes > 0)
    return {"oa": float(tp.sum() / n), "macro_f1": float(f1[mask].mean()), "miou": float(iou[mask].mean()),
            "per_class_iou": {label: float(value) if present else None
                              for label, value, present in zip(classes, iou, mask, strict=True)}}


def validate_metric(actual, expected, label):
    compatible([actual[key] for key in ("oa", "macro_f1", "miou")],
               [expected[key] for key in ("oa", "macro_f1", "miou")], label)
    for name, value in actual["per_class_iou"].items():
        other = expected["per_class_iou"][name]
        if value is None:
            require(other is None, f"Absent class differs: {label}/{name}")
        else:
            compatible(value, other, f"{label}/{name}")


def validate_csv(path, column, expected_steps, expected_count):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    require([int(row["step"]) for row in rows] == list(range(1, expected_steps + 1)), f"Invalid steps: {path}")
    counts = [int(row[column]) for row in rows]
    require(min(counts) > 0 and sum(counts) == expected_count, f"Invalid supervision exposure: {path}")
    return counts


def source_selections(plan):
    source = Path(plan["source"])
    verify_files(source, {"summary.json": plan["source_summary_sha256"], "plan.json": plan["source_plan_sha256"]})
    grid = read_json(source / "plan.json")
    variants = grid["variants"]
    quantiles = [*grid["quantiles"], None]

    def miou(counts):
        tp = np.diagonal(counts, axis1=-2, axis2=-1)
        union = counts.sum(-1) + counts.sum(-2) - tp
        return np.divide(tp, union, out=np.zeros(tp.shape), where=union > 0).mean(-1)

    output = {}
    for direction in DIRECTIONS:
        fold_gains, label_counts = [], {}
        for fold in ("west", "east"):
            rows, support = [], []
            for seed in SEEDS:
                folder = source / direction / f"1p0_s{seed}"
                verify_files(folder, read_json(folder / "score_freeze.json"))
                with np.load(folder / f"{fold}_scores.npz", allow_pickle=False) as cache:
                    fallback = cache["controls"][:, 1].sum(-3)
                    candidate = cache["candidates"].sum(-3)
                    rows.append(miou(candidate) - miou(fallback)[:, None, None, None])
                    support.append(int(fallback[0].sum()))
            require(len(set(support)) == 1, f"Label counts differ between seeds: {direction}/{fold}")
            label_counts[fold] = support[0]
            fold_gains.append(np.mean(rows, axis=0))
        both = np.mean(fold_gains, axis=0)
        candidates = product(range(len(variants)), range(len(quantiles)))
        eligible = [(variant, threshold) for variant, threshold in candidates
                    if all(gain[0, variant, 0, threshold] >= -.005 for gain in fold_gains)]
        order = lambda item: (both[1, item[0], 0, item[1]], item[1],
                              -len(grid["evidence"][variants[item[0]][0]]), -item[0])

        def selected(choices, gains):
            v, t = choices
            feature, penalty = variants[v]
            return {"features": feature, "ridge": penalty, "positive_quantile": quantiles[t],
                    "clean_gain": float(gains[0, v, 0, t]), "masked_gain": float(gains[1, v, 0, t])}

        index = max(eligible, key=order)
        separate = {}
        for fold, gain in zip(("west", "east"), fold_gains, strict=True):
            feasible = [(v, t) for v, t in product(range(len(variants)), range(len(quantiles)))
                        if gain[0, v, 0, t] >= -.005]
            choice = max(feasible, key=lambda item: (gain[1, item[0], 0, item[1]], *order(item)[1:]))
            separate[fold] = selected(choice, gain)
        output[direction] = {"joint_source_folds": selected(index, both),
                             "per_fold": separate, "dense_validation_labels": label_counts}
    return output


def audit_route():
    seal = read_json(ROUTE / "score_freeze.json")
    require(len(seal) == 14, "Expected twelve independent route scoring files and two metadata files")
    verify_files(ROUTE, seal)
    plan = read_json(ROUTE / "plan.json")
    summary = read_json(ROUTE / "summary.json")
    selections = source_selections(plan)
    output = {}
    for direction, rate in product(DIRECTIONS, RATES):
        rows = {}
        for seed in SEEDS:
            key = f"{direction}/{rate}_s{seed}"
            path = ROUTE / f"{key.replace('/', '_')}.json"
            record = read_json(path)
            require(record["job"] == plan["jobs"][key], f"Different replay inputs: {key}")
            matrix = np.asarray(record["counts"])
            require(matrix.shape[3] == len(record["blocks"]) and (matrix >= 0).all(), f"Invalid block scores: {key}")
            require(np.array_equal(matrix[1, :, 0], matrix[1, :, 1] + matrix[1, :, 2]),
                    f"Regions do not sum to the full prediction: {key}")
            require((matrix.sum(-1) == matrix[:, :1].sum(-1)).all(), f"Method support differs: {key}")
            rows[seed] = matrix
        for i, case in enumerate(CASES):
            for j, region in enumerate(REGIONS[:1] if case == "clean" else REGIONS):
                recorded = summary[direction][rate][case][region]
                names = list(recorded["metrics"])
                for k, name in enumerate(names):
                    calculated = {seed: scores(matrix[i, k, j].sum(0)) for seed, matrix in rows.items()}
                    for seed, value in calculated.items():
                        validate_metric(value, recorded["per_seed"][str(seed)][name], f"{direction}/{rate}/{case}/{seed}/{name}")
                    for measure in ("oa", "macro_f1", "miou"):
                        recomputed = stats({seed: row[measure] for seed, row in calculated.items()})
                        compatible([recomputed["mean"], recomputed["sd"]],
                                   [recorded["metrics"][name][measure][k] for k in ("mean", "sd")], name)
                winner = selections[direction]["joint_source_folds"]
                known = plan["rules"]["selected_correctness"]
                require(all(winner[name] == known[name] for name in ("features", "ridge", "positive_quantile")),
                        f"Unscored policy selected from {direction}")
                alternatives = {"all": "selected_correctness", "confidence": "confidence_correctness",
                                "quality_without_local_weight": "without_local_weight_correctness"}
                contrasts = [("selected_correctness", base) for base in ("robust", "confidence_correctness",
                                                                         "global", "local")]
                contrasts.extend((alternatives[rule["features"]], "robust")
                                 for rule in selections[direction]["per_fold"].values())
                contrasts = list(dict.fromkeys(contrasts))
                paired = paired_interval(np.stack([row[i, :, j] for row in rows.values()]), names, contrasts)
                output.setdefault(f"{direction}/{rate}", {}).setdefault(case, {})[region] = paired["contrasts"]
    return {"files": len(seal) - 2, "source_selection": selections, "paired": output}


def audit_fill():
    seal = read_json(FILL / "score_freeze.json")
    require(len(seal) == 8, "Expected six fill-value scoring files")
    verify_files(FILL, seal)
    filled = read_json(FILL / "summary.json")
    original = read_json(ROUTE / "summary.json")
    subset = ("reference", "robust", "equal", "global", "local", "optical_availability",
              "selected_correctness", "confidence_correctness")
    names = tuple(name if name != "optical_availability" else "availability" for name in subset)
    for direction in DIRECTIONS:
        clean_key = original[direction]["1p0"]["optical_box_50"]["all"]
        cols = [list(clean_key["metrics"]).index(name) for name in subset]
        for seed in SEEDS:
            filename = f"{direction}_1p0_s{seed}.json"
            baseline_path = ROUTE / filename
            row = read_json(FILL / filename)
            base = read_json(baseline_path)
            require(row["zero_score_sha256"] == sha256(baseline_path) and row["blocks"] == base["blocks"],
                    f"Zero fill reference differs: {filename}")
            baseline = np.asarray(base["counts"])[1, cols]
            observed = np.asarray(row["observed_mean"])
            require(np.array_equal(observed.sum(-1), baseline.sum(-1)), f"Fill altered class support: {filename}")
            require(np.array_equal(observed[:, 0], observed[:, 1] + observed[:, 2]), "Fill regions fail to add up")
            for j, region in enumerate(REGIONS):
                for key, array in (("zero", baseline), ("observed_mean", observed)):
                    for k, name in enumerate(names):
                        score = scores(array[k, j].sum(0))
                        recorded = filled[direction][region]["per_seed"][str(seed)][f"{key}/{name}"]
                        validate_metric(score, recorded, f"{filename}/{key}/{region}/{name}")
    return {"files": len(seal) - 2, "paired": {direction: {
        region: row["spatial_intervals"]["contrasts"] for region, row in regions.items()}
        for direction, regions in filled.items()}}


def audit_area():
    plan = read_json(AREA / "plan.json")
    verify_files(ROOT, plan["sha256"])
    summary = read_json(AREA / "summary.json")
    verified, endpoints = 0, {}
    for direction in DIRECTIONS:
        by_seed = {}
        for seed in SEEDS:
            job = f"1p0_s{seed}"
            release = read_json(ROOT / "main_results" / f"released_{direction}_20261203" / job / "config.json")
            by_seed[seed] = {}
            anchor, original_counts, original_support = None, None, None
            for arm in plan["arms"]:
                folder = AREA / direction / job / arm
                seal = read_json(folder / "seal.json")
                verify_files(folder, seal)
                config = read_json(folder / "config.json")
                config_arm = config.pop("arm")
                if arm == "endpoint":
                    require(config.pop("learned_endpoint_sha256") == sha256(folder.parent / "learn_adversarial" / "degrader.json"),
                            f"Endpoint refers to a different learned arm: {folder}")
                counts = validate_csv(folder / "train.csv", "labelled_pixels", *EXPOSURES[direction])
                require(config_arm == arm and config["label_hash"] == release["label_summary"]["mask_sha256"],
                        f"Wrong area fit inputs: {folder}")
                source = read_json(folder / "scores.json")
                support = {}
                for case, regions in source.items():
                    for region, row in regions.items():
                        matrix = np.asarray(row["confusion_matrix"])
                        validate_metric(scores(matrix), row, str(folder))
                        support[case, region] = matrix.sum(-1).tolist()
                if anchor is None:
                    anchor, original_counts, original_support = config, counts, support
                require(config == anchor and counts == original_counts and support == original_support,
                        f"Area controls are not paired: {folder}")
                by_seed[seed][arm] = source
                verified += 1
            learned = read_json(AREA / direction / job / "learn_adversarial" / "degrader.json")
            endpoint = read_json(AREA / direction / job / "endpoint" / "degrader.json")
            require(learned == endpoint, f"Fixed endpoint differs from learned area: {direction}/{job}")
            endpoints[f"{direction}/{job}"] = learned["median_continuous_area"]
        for contrast, conditions in summary[f"{direction}/0.01"].items():
            left, right = contrast.split("_minus_")
            for case, regions in conditions.items():
                for region, reported in regions.items():
                    deltas = {seed: row[left][case][region]["miou"] - row[right][case][region]["miou"]
                              for seed, row in by_seed.items()}
                    compatible([mean(deltas.values()), stdev(deltas.values())], [reported["mean"], reported["sd"]], contrast)
    require(verified == 36, "Expected thirty-six trained area arms")
    return {"arms": verified, "endpoint_areas": endpoints}


def audit_mss():
    seal = read_json(MSS / "score_freeze.json")
    verify_files(MSS, {"plan.json": seal["plan_sha256"], "summary.json": seal["summary_sha256"],
                       "pre_target_freeze.json": seal["source_manifest_sha256"]})
    source = read_json(MSS / "pre_target_freeze.json")
    require(len(seal["scores"]) == len(source["source_seals"]) == 6, "Expected six MSSNet jobs")
    baseline_folders = {"mssnet_clean": ROOT / "baselines" / "mssnet_same_split_20261203",
                        "wide_rectangle": ROOT / "ablations" / "mslcc_rectangle_target_frozen",
                        "unet_rectangle": ROOT / "baselines" / "mslcc_early_unet_rectangle_frozen"}
    plan, summary = read_json(MSS / "plan.json"), read_json(MSS / "summary.json")
    for direction in DIRECTIONS:
        values = {}
        for seed in SEEDS:
            leaf = f"1p0_s{seed}"
            key = f"{direction}/{leaf}"
            folder = MSS / key
            verify_files(folder, {"source_freeze.json": source["source_seals"][key], "score_target.json": seal["scores"][key]})
            source_hashes = read_json(folder / "source_freeze.json")
            verify_files(folder, source_hashes)
            config = read_json(folder / "config.json")
            expected = EXPOSURES[direction]
            require((config["steps"], config["source_mask"]["selected_pixels"]) == expected, f"Wrong budget: {key}")
            validate_csv(folder / "train.csv", "supervised_pixels", *expected)
            record = read_json(folder / "score_target.json")
            require(record["weights_sha256"] == source_hashes["weights.pt"], f"Scored a different checkpoint: {key}")
            links = plan["jobs"][key]
            configs = (("mssnet_clean", "clean_target", f"{direction}_1p0/{leaf}"),
                       ("wide_rectangle", "rectangle_target", key), ("unet_rectangle", "unet_target", key))
            controls = {}
            for arm, digest, job in configs:
                base = baseline_folders[arm] / job
                verify_files(base, {"score_target.json": links[digest]})
                controls[arm] = read_json(base / "score_target.json")["scores"]
            values[seed] = {"mssnet_rectangle": record["scores"], **controls}
        for case, regions in summary[direction].items():
            for region, row in regions.items():
                supports = []
                for name, aggregate in row["scores"].items():
                    derived = {}
                    for seed in SEEDS:
                        original = values[seed][name][case]
                        if name == "wide_rectangle":
                            original = original["rectangle_only"]
                        original = original[region]
                        matrix = np.asarray(original["confusion_matrix"])
                        derived[seed] = scores(matrix)
                        validate_metric(derived[seed], original, f"{direction}/{case}/{region}/{name}/{seed}")
                        supports.append(matrix.sum(-1))
                    for measure in ("miou", "macro_f1", "oa"):
                        require(set(aggregate[measure]["by_seed"]) == set(map(str, SEEDS)), f"Missing seeds: {name}")
                        compatible([derived[seed][measure] for seed in SEEDS],
                                   [aggregate[measure]["by_seed"][str(seed)] for seed in SEEDS], name)
                require(all(np.array_equal(row, supports[0]) for row in supports), f"Test pixels differ: {case}/{region}")
    return {"jobs": len(seal["scores"]), "profile": read_json(MSS / "b2m/1p0_s123/profile.json")}


def audit_earth(area_run):
    verify_files(EARTH, read_json(EARTH / "score_manifest.json"))
    baseline = EARTH.with_name(EARTH.name.replace("_20261204", "_baselines_20261204"))
    verify_files(baseline, read_json(baseline / "score_freeze.json"))
    plan = read_json(EARTH / "plan.json")
    raw = read_json(EARTH / "raw_file_hashes.json")
    verify_files(Path(plan["raw_root"]), {name: row["sha256"] for name, row in raw["files"].items()})
    original = read_json(EARTH / "summary.json")["pooled"]
    baselines = read_json(baseline / "summary.json")["scores"]["pooled"]
    artifacts, score_names = 0, set()
    if area_run:
        verify_files(area_run, read_json(area_run / "score_freeze.json"))
        area_plan = read_json(area_run / "plan.json")
        verify_files(ROOT, area_plan["sha256"])
        area_seal = read_json(area_run / "pre_target_freeze.json")
        area_summary = read_json(area_run / "summary.json")["pooled"]
        require(area_seal["plan_sha256"] == sha256(area_run / "plan.json"), "EarthMiss area plan differs")
        for name, digest in area_seal["jobs"].items():
            folder = area_run / name
            verify_files(folder, {"source_freeze.json": digest})
            verify_files(folder, read_json(folder / "source_freeze.json"))
            validate_csv(folder / "training.csv", "labelled_pixels", 744, 4 * 33161)
            artifacts += 1
        require(artifacts == 15, "Expected fifteen EarthMiss fits")
    for seed in SEEDS:
        name = f"10permille_s{seed}"
        record = read_json(EARTH / name / "score.json")["matrices"]
        ext = read_json(baseline / f"{name}.json")["counts"]
        if area_run:
            area = read_json(area_run / f"{name}.json")
            require(area["model_seal"] == sha256(area_run / "pre_target_freeze.json"), f"Area used a different seal: {seed}")
        for case in CASES:
            for j, region in enumerate(REGIONS[:1] if case == "clean" else REGIONS):
                arms = ((record, original[case][region]["by_seed"][str(seed)]),
                        (ext, baselines[case][region]["per_seed"][str(seed)]))
                if area_run:
                    arms += ((area["counts"], area_summary[case][region]["by_seed"][str(seed)]),)
                target_support = np.asarray(record[case]["robust"])[j].sum(-1)
                for matrix_source, result in arms:
                    for method, matrices in matrix_source[case].items():
                        matrix = np.asarray(matrices)[j]
                        require(np.array_equal(matrix.sum(-1), target_support), f"EarthMiss supports differ: {method}")
                        validate_metric(scores(matrix.sum(0), EARTH_CLASSES, True), result[method], f"{seed}/{case}/{region}/{method}")
                        score_names.add(method)
    return {"tiff_count": len(raw["files"]), "scored_methods": sorted(score_names), "area_arms": artifacts, "seeds": list(SEEDS)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--earth-area", type=Path)
    args = parser.parse_args()
    report = {}
    for name, audit in (("route", audit_route), ("fill", audit_fill), ("area", audit_area),
                        ("mssnet", audit_mss), ("earthmiss", lambda: audit_earth(args.earth_area))):
        report[name] = audit()
        print(f"Verified {name}", flush=True)
    args.output.write_text(dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

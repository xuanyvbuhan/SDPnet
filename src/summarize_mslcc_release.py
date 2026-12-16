"""Verify MSLCC run files and combine metrics across the registered seeds."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


SEEDS = (123, 456, 789)
REGIONS = ("all", "damaged", "undamaged")
METRICS = ("oa", "macro_f1", "miou")
COMPARISONS = {
    "fixed_minus_reference": ("fixed", "reference"),
    "learned_minus_fixed": ("learned", "fixed"),
    "learned_minus_endpoint_fixed": ("learned", "matched"),
    "local_minus_global": ("learned_local", "learned_global"),
    "local_minus_average": ("learned_local", "learned_mean"),
    "local_minus_wide_dual_stream": ("learned_local", "wide_dual_stream"),
    "local_minus_no_risk_supervision": ("learned_local", "learned_local_no_rank"),
    "local_minus_no_disagreement": ("learned_local", "learned_local_no_disagreement"),
    "local_minus_no_quality_features": ("learned_local", "learned_local_no_quality"),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def collect(run, split):
    queue = read_json(run / "queue.json")
    seal_path = run / "pre_target_freeze.json"
    seal = {row["dir"]: row for row in read_json(seal_path)} if seal_path.exists() else {}
    names = {job["dir"] for job in queue["jobs"]}
    if split == "target" and set(seal) != names:
        raise ValueError(f"Missing or incomplete pre-target freeze: {seal_path}")
    stats = defaultdict(dict)
    pending = []
    for job in queue["jobs"]:
        folder = run / job["dir"]
        score_path = folder / f"score_{split}.json"
        if not score_path.exists():
            pending.append(job["dir"])
            continue
        config = read_json(folder / "config.json")
        summary = read_json(folder / "training_summary.json")
        score = read_json(score_path)
        checksum = sha256(folder / "weights.pt")
        city_key = "target_city" if split == "target" else "source_city"
        if (score["checkpoint_sha256"] != checksum or summary["checkpoint_sha256"] != checksum
                or score["split"] != split or score["city"] != config[city_key]
                or config["seed"] != job["seed"] or config["ratio"] != float(job["ratio"])
                or config["runner_sha256"] != queue["runner_sha256"]
                or config["protocol_sha256"] != queue["protocol_sha256"]):
            raise ValueError(f"Run configuration or score mismatch in {folder}")
        if split == "target":
            expected = seal[job["dir"]]
            if (expected["weights_sha256"] != checksum
                    or expected["config_sha256"] != sha256(folder / "config.json")
                    or expected["validation_sha256"] != sha256(folder / "score_val.json")):
                raise ValueError(f"File changed since target freeze: {folder}")
        stats[config["ratio"]][config["seed"]] = {
            "scores": score["scores"],
            "tiles": score["tiles"],
            "label_count": config["label_summary"],
            "strength": summary["learned_strength"],
            "fixed_strength": summary["fixed_strength"],
            "complexity": summary["complexity"],
            "checkpoint_sha256": checksum,
        }
    return queue["direction"], stats, pending


def describe(values):
    if not all(math.isfinite(v) for v in values.values()):
        raise ValueError("Non-finite metric")
    return {"mean": mean(values.values()), "sd": stdev(values.values()) if len(values) > 1 else None,
            "by_seed": values}


def summarize(group):
    first = next(iter(group.values()))
    conditions = {}
    for condition, initial_scores in first["scores"].items():
        methods = {}
        for method, initial in initial_scores.items():
            per_seed = {seed: value["scores"][condition][method] for seed, value in group.items()}
            combined = {}
            for region in REGIONS:
                if region not in initial:
                    continue
                if any(value[region]["confusion_matrix"] is None for value in per_seed.values()):
                    raise ValueError(f"Missing confusion matrix for {condition} / {method} / {region}")
                combined[region] = {
                    **{key: describe({seed: value[region][key] for seed, value in per_seed.items()})
                       for key in METRICS},
                    "per_class_iou": {
                        key: describe({seed: value[region]["per_class_iou"][key]
                                       for seed, value in per_seed.items()})
                        for key in initial[region]["per_class_iou"]
                    },
                }
            if all(value["routing"] is not None for value in per_seed.values()):
                combined["routing"] = {
                    key: describe({seed: value["routing"][key] for seed, value in per_seed.items()})
                    for key in initial["routing"]
                }
            methods[method] = combined
        paired = {}
        for name, (first_method, second_method) in COMPARISONS.items():
            paired[name] = {
                region: {key: describe({
                    seed: run["scores"][condition][first_method][region][key]
                    - run["scores"][condition][second_method][region][key]
                    for seed, run in group.items()
                }) for key in METRICS}
                for region in REGIONS if region in methods[first_method]
            }
        conditions[condition] = {"methods": methods, "paired": paired}
    return {"seeds": sorted(group), "conditions": conditions,
            "runs": {seed: {key: value for key, value in row.items() if key != "scores"}
                     for seed, row in group.items()}}


def format_percent(value):
    deviation = f" ± {100 * value['sd']:.2f}" if value["sd"] is not None else ""
    return f"{100 * value['mean']:.2f}{deviation}"


def markdown(direction, split, groups, pending):
    lines = ["# MSLCC 冻结实验汇总", "", f"方向为 `{direction}`。评分划分为 `{split}`。",
             "指标用百分数表示，± 后是种子间的样本标准差。配对差的单位为百分点。", ""]
    if pending:
        lines += [f"等待评分的任务为 {', '.join(pending)}。", ""]
    for ratio, result in sorted(groups.items(), reverse=True):
        lines += [f"## {100 * ratio:g}% 有效训练像素标注", "",
                  f"种子为 {', '.join(map(str, result['seeds']))}。", "",
                  "| 条件 | 区域 | 完整模型 OA | 完整模型 Macro-F1 | 完整模型 mIoU | 鲁棒专家相对参考专家 mIoU 差（可学习） | 局部相对全局 mIoU 差 | 局部相对等权 mIoU 差 |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"]
        for name, condition in result["conditions"].items():
            for region in ("all", "damaged"):
                if region not in condition["methods"]["learned_local"]:
                    continue
                full = condition["methods"]["learned_local"][region]
                reference = condition["methods"]["reference"][region]
                robust = condition["methods"]["learned"][region]
                improvement = describe({seed: val - reference["miou"]["by_seed"][seed]
                                        for seed, val in robust["miou"]["by_seed"].items()})
                values = [full[key] for key in METRICS] + [improvement, *(
                    condition["paired"][key][region]["miou"]
                    for key in ("local_minus_global", "local_minus_average")
                )]
                lines.append("| " + " | ".join([name, region, *(format_percent(v) for v in values)]) + " |")
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--split", choices=("val", "target"), required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    direction, runs, pending = collect(args.run, args.split)
    if not args.allow_partial and (pending or any(tuple(sorted(group)) != SEEDS for group in runs.values())):
        raise ValueError(f"Expected all three seeds at each label rate. Still waiting for {pending}.")
    groups = {ratio: summarize(group) for ratio, group in runs.items()}
    report = markdown(direction, args.split, groups, pending)
    print(report)
    if args.out is not None:
        args.out.with_suffix(".md").write_text(report, encoding="utf-8")
        args.out.with_suffix(".json").write_text(json.dumps({
            "direction": direction, "split": args.split, "pending": pending, "rates": groups,
        }, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()

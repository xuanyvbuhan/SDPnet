"""Audit where saved routers help or harm the same frozen experts on MSLCC source validation."""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import torch

from diagnose_mslcc_rectangle_routing import ARM, CONDITIONS, WIDTH, dilate
from run_mslcc_experiments import IGNORE_INDEX, LocalExpertRiskRouter, MSLCCSourceDataset, batches, inputs, write_json
from run_mslcc_rectangle_routers import ROUTING
from run_mslcc_wide_fixed import DIRECTIONS, init_experts
from score_mslcc_robustness import corrupt
from summarize_mslcc_release import describe, read_json, sha256
from summarize_project2_results import RECTANGLE, ROOT, require, verify_files


ROUTER_RUN = ROOT / "dev_selection" / "mslcc_rectangle_learned_routers"
AUGMENTED_REGIONS = ("all", "damage_interior", "damage_boundary", "unmasked_interior")
COUNTS = ("pixels", "robust_correct", "reference_only", "robust_only", "prefer_reference",
          "pick_reference_when_only_reference_correct", "pick_robust_when_only_robust_correct",
          "changed_class", "corrected", "spoiled", "both_experts_wrong_fusion_right")
FRACTIONS = {
    "reference_only": ("reference_only", "pixels"),
    "robust_only": ("robust_only", "pixels"),
    "prefer_reference": ("prefer_reference", "pixels"),
    "ref_only_preference_recall": ("pick_reference_when_only_reference_correct", "reference_only"),
    "rob_only_preference_recall": ("pick_robust_when_only_robust_correct", "robust_only"),
    "changed_class": ("changed_class", "pixels"),
    "corrected": ("corrected", "pixels"),
    "spoiled": ("spoiled", "pixels"),
}


@torch.inference_mode()
def audit(reference, robust, routers, data, city, device):
    totals = {
        case: {region: {arm: dict.fromkeys(COUNTS, 0) for arm in routers} for region in regions}
        for case, regions in (("clean", ("all",)), ("optical_box_50", AUGMENTED_REGIONS))
    }
    for batch in batches(data, 16, device):
        optical, sar, target = inputs(batch, device)
        valid = target != IGNORE_INDEX
        for case, kind, level in CONDITIONS:
            o, s, damaged = corrupt(optical, sar, batch["tile"], city, kind, level)
            ref, rob = reference(o, s), robust(o, s)
            ref_pred, rob_pred = ref[0].argmax(1), rob[0].argmax(1)
            ref_right, rob_right = ref_pred == target, rob_pred == target
            ref_only, rob_only = ref_right & ~rob_right, rob_right & ~ref_right
            regions = {"all": valid}
            if damaged is not None:
                near_damage = dilate(damaged)
                near_clear = dilate(~damaged)
                regions.update(damage_interior=valid & damaged & ~near_clear,
                               damage_boundary=valid & near_clear & near_damage,
                               unmasked_interior=valid & ~damaged & ~near_damage)
            for arm, router in routers.items():
                result = router(ref, rob, o, s)
                fused_pred = result["prob"].argmax(1)
                fused_right = fused_pred == target
                w = result["weights"]
                prefer_ref = w[:, 0] > w[:, 1]
                masks = (valid, rob_right, ref_only, rob_only, prefer_ref,
                         prefer_ref & ref_only, ~prefer_ref & rob_only, fused_pred != rob_pred,
                         fused_right & ~rob_right, rob_right & ~fused_right, fused_right & ~rob_right & ~ref_right)
                for region, selected in regions.items():
                    counts = torch.stack([(selected & mask).count_nonzero() for mask in masks]).tolist()
                    row = totals[case][region][arm]
                    for key, observed in zip(COUNTS, counts, strict=True):
                        row[key] += observed
    return totals


def compare_to_frozen_scores(counts, anchor, smoke):
    for case, regions in counts.items():
        for arm, row in regions["all"].items():
            if case == "optical_box_50":
                for key in COUNTS:
                    require(row[key] == sum(regions[region][arm][key] for region in AUGMENTED_REGIONS[1:]),
                            f"Spatial partition fails: {case}/{arm}/{key}")
            if smoke:
                continue
            robust = anchor[case]["robust_rectangle"]["all"]
            fused = anchor[case][arm]["all"]
            require(row["pixels"] == sum(map(sum, robust["confusion_matrix"])), "Validation support differs")
            fused_correct = row["robust_correct"] + row["corrected"] - row["spoiled"]
            # The saved scores ran on CUDA. Allow small cross-device argmax differences.
            require(abs(row["robust_correct"] / row["pixels"] - robust["oa"]) <= 0.0002
                    and abs(fused_correct / row["pixels"] - fused["oa"]) <= 0.0002,
                    f"CPU predictions differ from the saved scores: {case}/{arm}")


def summarize(records):
    result = {}
    for case, template in next(iter(records.values())).items():
        result[case] = {}
        for region, arms in template.items():
            result[case][region] = {}
            for arm in arms:
                rows = {seed: record[case][region][arm] for seed, record in records.items()}
                stats = {}
                for label, (numerator, denominator) in FRACTIONS.items():
                    values = {seed: row[numerator] / row[denominator]
                              for seed, row in rows.items() if row[denominator]}
                    stats[label] = describe(values) if values else None
                stats["net_oa"] = describe({seed: (row["corrected"] - row["spoiled"]) / row["pixels"]
                                             for seed, row in rows.items()})
                result[case][region][arm] = stats
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--threads", default=8, type=int)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    device = torch.device("cpu")
    args.out.mkdir(parents=True, exist_ok=False)
    router_queue = read_json(ROUTER_RUN / "queue.json")
    verify_files(ROOT, router_queue["sha256"])
    code = Path(__file__).resolve()
    write_json(args.out / "queue.json", {"scope": "exploratory source validation at 1%",
               "conditions": CONDITIONS, "boundary_pixels": WIDTH, "threads": args.threads,
               "torch": str(torch.__version__), "audit_sha256": sha256(code), "smoke": args.smoke,
               "router_queue_sha256": sha256(ROUTER_RUN / "queue.json")})
    rectangle_seals = read_json(RECTANGLE / "pre_target_freeze.json")
    results = {}
    for direction in DIRECTIONS[:1] if args.smoke else DIRECTIONS:
        release = ROOT / "main_results" / f"released_{direction}_20261203"
        schedule = read_json(release / "queue.json")
        protocol_path, raw = Path(schedule["protocol"]), Path(schedule["root"])
        verify_files(protocol_path.parent, {protocol_path.name: schedule["protocol_sha256"]})
        protocol = read_json(protocol_path)
        city = protocol["source_city"]
        manifest = read_json(protocol_path.with_name("mslcc_dataset_manifest.json"))
        source_files = {row["relative_path"]: row["sha256"] for row in manifest["files"]
                        if city.lower() in row["relative_path"].lower()}
        require(len(source_files) == 3, f"Expected optical, SAR and label TIFFs: {city}")
        verify_files(raw, source_files)
        original_seals = {seal["dir"]: seal for seal in read_json(release / "pre_target_freeze.json")}
        jobs = [job for job in schedule["jobs"] if float(job["ratio"]) == .01]
        records = {}
        for job in jobs[:1] if args.smoke else jobs:
            name, seed = job["dir"], job["seed"]
            key = f"{direction}/{name}"
            folder = ROUTER_RUN / key
            require(read_json(folder / "config.json")["seed"] == seed, f"Different router seed: {key}")
            verify_files(folder, read_json(folder / "source_freeze.json"))
            original = release / name
            reference_hash = original_seals[name]["weights_sha256"]
            verify_files(original, {"weights.pt": reference_hash})
            rectangle = RECTANGLE / key
            verify_files(rectangle, {"source_freeze.json": rectangle_seals[key]})
            robust_hash = read_json(rectangle / "source_freeze.json")["weights.pt"]
            verify_files(rectangle, {"weights.pt": robust_hash})
            config = read_json(folder / "config.json")
            require(config["checkpoint_sha256"] == {"reference": reference_hash, "robust": robust_hash}
                    and config["protocol_sha256"] == schedule["protocol_sha256"], f"Mismatched frozen inputs: {key}")
            reference = init_experts(seed, device)[ARM].eval()
            reference.load_state_dict(torch.load(original / "weights.pt", map_location=device, weights_only=True)["experts"][ARM])
            robust = deepcopy(reference)
            robust.load_state_dict(torch.load(rectangle / "weights.pt", map_location=device, weights_only=True))
            saved = torch.load(folder / "router_weights.pt", map_location=device, weights_only=True)
            routers = {arm: LocalExpertRiskRouter(1., "global" if arm == "global" else "local").eval() for arm in ROUTING}
            for arm, router in routers.items():
                router.load_state_dict(saved[arm])
            val = MSLCCSourceDataset(raw, protocol, "val", .01, seed, max_tiles=12 if args.smoke else None)
            counts = audit(reference, robust, routers, val, city, device)
            compare_to_frozen_scores(counts, read_json(folder / "score_val.json")["scores"], args.smoke)
            write_json(args.out / f"{direction}_{name}.json", {"source_city": city, "tiles": len(val),
                       "seed": seed, "router_seal_sha256": sha256(folder / "source_freeze.json"), "counts": counts})
            records[seed] = counts
            print(f"Audited {city}, seed {seed}, {len(val)} validation tiles", flush=True)
        results[city] = summarize(records)
    write_json(args.out / "summary.json", results)


if __name__ == "__main__":
    main()

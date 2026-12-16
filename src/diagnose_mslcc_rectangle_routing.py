"""Quantify expert complementarity and availability-based routing on source validation."""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import torch
from torch.nn import functional as F

from run_mslcc_experiments import IGNORE_INDEX, MSLCCSourceDataset, batches, empty_scores, inputs
from run_mslcc_experiments import summarize_scores, update_score, write_json
from run_mslcc_wide_fixed import DIRECTIONS, RELEASE, init_experts, verify_mslcc_files, verify_queue
from score_mslcc_robustness import corrupt
from summarize_mslcc_release import describe, read_json, sha256
from summarize_project2_results import RECTANGLE, ROOT, require, verify_files, verify_scores


CONDITIONS = (("clean", "clean", 0), ("optical_box_50", "optical_box", .5))
METHODS = ("reference", "robust_rectangle", "availability", "availability_halo8", "oracle")
REGIONS = ("all", "damaged", "undamaged", "damage_boundary")
WIDTH = 8
ARM = "wide_dual_stream"


def dilate(mask):
    size = 2 * WIDTH + 1
    across = F.max_pool2d(mask[:, None].float(), (1, size), stride=1, padding=(0, WIDTH))
    return F.max_pool2d(across, (size, 1), stride=1, padding=(WIDTH, 0))[:, 0].bool()


@torch.inference_mode()
def score(ref, robust, data, city, device):
    totals = empty_scores(METHODS, CONDITIONS)
    boundary_totals = empty_scores(METHODS, CONDITIONS)
    counts = {case: {region: [0] * 5 for region in REGIONS} for case, *_ in CONDITIONS}
    for batch in batches(data, 16, device):
        opt, sar, target = inputs(batch, device)
        valid = target != IGNORE_INDEX
        for case, kind, amount in CONDITIONS:
            optical, radar, damaged = corrupt(opt, sar, batch["tile"], city, kind, amount)
            reference = ref(optical, radar)[0].argmax(1)
            resilient = robust(optical, radar)[0].argmax(1)
            ref_correct, rob_correct = reference == target, resilient == target
            missing = (optical == 0).all(dim=1)
            halo = dilate(missing)
            prefer_reference = ref_correct & ~rob_correct
            predictions = (reference, resilient, torch.where(missing, resilient, reference),
                           torch.where(halo, resilient, reference), torch.where(prefer_reference, reference, resilient))
            regions = {"all": valid}
            if damaged is not None:
                boundary = dilate(damaged) & dilate(~damaged)
                regions.update(damaged=valid & damaged, undamaged=valid & ~damaged,
                               damage_boundary=valid & boundary)
                boundary_target = target.masked_fill(~boundary, IGNORE_INDEX)
            for arm, prediction in zip(METHODS, predictions, strict=True):
                update_score(totals[case][arm], prediction, target, damaged)
                if damaged is not None:
                    update_score(boundary_totals[case][arm], prediction, boundary_target, None)
            for region, mask in regions.items():
                groups = (mask & prefer_reference, mask & rob_correct & ~ref_correct, mask & rob_correct & ref_correct,
                          mask & ~rob_correct & ~ref_correct, mask & missing)
                observed = torch.stack([item.count_nonzero() for item in groups]).tolist()
                counts[case][region] = [a + b for a, b in zip(counts[case][region], observed, strict=True)]
    scores = summarize_scores(totals)
    for case, methods in summarize_scores(boundary_totals).items():
        for arm, metrics in methods.items():
            if "all" in metrics:
                scores[case][arm]["damage_boundary"] = metrics["all"]
    diagnostics = {}
    supports = verify_scores(scores, city)
    for case, _, _ in CONDITIONS:
        diagnostics[case] = {}
        for region, (ref_only, robust_only, both, neither, missing) in counts[case].items():
            pixels = ref_only + robust_only + both + neither
            if pixels:
                require(pixels == sum(supports[(case, region)]), f"Expert counts differ: {city}/{case}/{region}")
                require(abs(ref_only / pixels - (scores[case]["oracle"][region]["oa"]
                                                - scores[case]["robust_rectangle"][region]["oa"])) < 1e-12,
                        f"Oracle accuracy differs: {city}/{case}/{region}")
                diagnostics[case][region] = {
                    "pixels": pixels, "reference_only": ref_only, "robust_only": robust_only, "both": both,
                    "neither": neither, "missing": missing, "oracle_oa_gain": ref_only / pixels,
                }
    return scores, diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    freeze = RECTANGLE / "pre_target_freeze.json"
    rectangles = read_json(freeze)
    args.out.mkdir(parents=True, exist_ok=False)
    files = (Path(__file__), freeze, RELEASE / "model.py", Path(__file__).with_name("score_mslcc_robustness.py"))
    write_json(args.out / "queue.json", {"scope": "source validation, exploratory after the initial target runs",
               "device": args.device, "threads": args.threads, "smoke": args.smoke, "ratio": .01,
               "torch": str(torch.__version__), "conditions": CONDITIONS, "halo_pixels": WIDTH,
               "availability_rule": "all current optical channels equal zero",
               "oracle_rule": "use reference only when reference is right and robust is wrong",
               "sha256": {path.relative_to(ROOT).as_posix(): sha256(path) for path in files}})
    summaries = {}
    for direction in (DIRECTIONS[:1] if args.smoke else DIRECTIONS):
        release = ROOT / "main_results" / f"released_{direction}_20261203"
        queue, released_seals = verify_queue(release)
        root, protocol_file = Path(queue["root"]), Path(queue["protocol"])
        verify_mslcc_files(root, protocol_file)
        protocol = read_json(protocol_file)
        jobs = [job for job in queue["jobs"] if float(job["ratio"]) == .01]
        records = {}
        for job in (jobs[:1] if args.smoke else jobs):
            name, seed = job["dir"], job["seed"]
            key = f"{direction}/{name}"
            rectangle_folder = RECTANGLE / key
            rectangle_seal = rectangle_folder / "source_freeze.json"
            require(rectangles[key] == sha256(rectangle_seal), f"Rectangle seal changed: {key}")
            rectangle_files = read_json(rectangle_seal)
            verify_files(rectangle_folder, rectangle_files)
            reference_path = release / name / "weights.pt"
            reference_hash = released_seals[name]["weights_sha256"]
            require(reference_hash == sha256(reference_path), f"Reference checkpoint changed: {key}")
            ref = init_experts(seed, device)[ARM].eval()
            ref.load_state_dict(torch.load(reference_path, map_location=device, weights_only=True)["experts"][ARM])
            robust = deepcopy(ref)
            robust.load_state_dict(torch.load(rectangle_folder / "weights.pt", map_location=device, weights_only=True))
            data = MSLCCSourceDataset(root, protocol, "val", .01, seed, max_tiles=12 if args.smoke else None)
            city = protocol["source_city"]
            scores, diagnostic = score(ref, robust, data, city, device)
            expected = read_json(release / name / "score_val.json")["scores"]["clean"][ARM]["all"]["confusion_matrix"]
            verify_scores(scores, key, None if args.smoke else list(map(sum, expected)))
            record = {"scores": scores, "diagnostics": diagnostic, "city": city, "tiles": len(data),
                      "split": "val", "protocol_sha256": sha256(protocol_file), "reference_sha256": reference_hash,
                      "rectangle_sha256": rectangle_files["weights.pt"]}
            write_json(args.out / f"{direction}_{name}.json", record)
            records[seed] = record
            print(f"Source validation complete: {key}", flush=True)
        first = next(iter(records.values()))
        summaries[direction] = {case: {region: {
            "miou": {arm: describe({seed: row["scores"][case][arm][region]["miou"] for seed, row in records.items()})
                     for arm in METHODS},
            "difference_from_robust": {
                arm: describe({seed: row["scores"][case][arm][region]["miou"]
                                     - row["scores"][case]["robust_rectangle"][region]["miou"]
                               for seed, row in records.items()}) for arm in METHODS if arm != "robust_rectangle"},
            "oracle_oa_gain": describe({seed: row["diagnostics"][case][region]["oracle_oa_gain"]
                                       for seed, row in records.items()}),
        } for region in first["diagnostics"][case]} for case, *_ in CONDITIONS}
    write_json(args.out / "summary.json", summaries)


if __name__ == "__main__":
    main()

"""Score the sealed MSLCC area-training controls on the historical target cities."""

from __future__ import annotations

import argparse
from pathlib import Path
from copy import deepcopy

import numpy as np
import torch
from torch.utils.data import Subset

from audit_spatial_uncertainty import paired_interval
from replay_mslcc_source_routes import BLOCK
from run_mslcc_experiments import batches, init_experts, inputs, write_json
from score_mslcc_robustness import corrupt
from score_mslcc_target import TargetWindows, verify_queue
from summarize_mslcc_release import describe, read_json, sha256
from summarize_project2_results import ROOT, require, verify_files
from sweep_mslcc_routing_fills import CASES
from sweep_mslcc_source_routing import DIRECTIONS, IGNORE_INDEX, N_CLASSES, REGIONS, SEEDS, archive, bincount
from train_project2_mslcc import metrics_from_confusion
from verify_project2_followups import AREA, audit_area


TWO_FILLS = ROOT / "ablations" / "mslcc_two_fills_target_20261204"
LEARNED = "learn_adversarial"
CONTRASTS = tuple((LEARNED, name) for name in ("rectangle", "fixed_mid", "fixed_high", "endpoint"))
CONTRASTS += (("rectangle", "clean"), ("fixed_high", "rectangle"), ("endpoint", "rectangle"))


@torch.inference_mode()
def score_block(data, ids, models, batch_size, device):
    counts = np.zeros((len(CASES), len(models), len(REGIONS), N_CLASSES, N_CLASSES), dtype=np.int64)
    for batch in batches(Subset(data, ids), batch_size, device):
        optical, radar, target = inputs(batch, device)
        zero, _, damaged = corrupt(optical, radar, batch["tile"], data.city, "optical_box", .5)
        mask = damaged[:, None]
        means = zero.sum(dim=(-2, -1), keepdim=True) / (~mask).sum(dim=(-2, -1), keepdim=True)
        views = (optical, zero, torch.where(mask, means, optical))
        valid = target != IGNORE_INDEX
        truth = target[valid].cpu().numpy()
        affected = damaged[valid].cpu().numpy()
        clear = np.zeros_like(affected)
        for j, model in enumerate(models):
            predictions = torch.stack([model(view, radar)[0].argmax(1)[valid] for view in views]).cpu().numpy()
            for i, prediction in enumerate(predictions):
                totals = bincount(truth, prediction, affected if i else clear)
                counts[i, j, 0] += totals.sum(axis=0)
                counts[i, j, 1] += totals[1]
                counts[i, j, 2] += totals[0]
    return counts


def summarize(counts, methods):
    result = {}
    for i, case in enumerate(CASES):
        result[case] = {}
        for j, region in enumerate(REGIONS[:1] if i == 0 else REGIONS):
            group = np.stack([counts[seed][i, :, j] for seed in SEEDS])
            per_seed = {
                str(seed): {
                    method: metrics_from_confusion(group[k, a].sum(axis=0))
                    for a, method in enumerate(methods)
                }
                for k, seed in enumerate(SEEDS)
            }
            intervals = paired_interval(group, methods, CONTRASTS)
            for contrast in intervals["contrasts"].values():
                contrast["seed_differences_pp"] = {str(k): v for k, v in contrast["seed_differences_pp"].items()}
            result[case][region] = {
                "per_seed": per_seed,
                "metrics": {
                    method: {
                        metric: describe({seed: row[method][metric] for seed, row in per_seed.items()})
                        for metric in ("oa", "macro_f1", "miou")
                    }
                    for method in methods
                },
                "spatial_intervals": intervals,
            }
    return result


def prepare(out, args):
    report = audit_area()
    methods = read_json(AREA / "plan.json")["arms"]
    require(set(methods) == {"clean", "rectangle", "fixed_mid", "fixed_high", LEARNED, "endpoint"},
            "Unexpected area controls")
    target_anchor = TWO_FILLS / "freeze.json"
    verify_files(TWO_FILLS, read_json(target_anchor))
    stages, jobs = {}, {}
    for direction in DIRECTIONS:
        release = ROOT / "main_results" / f"released_{direction}_20261203"
        queue, _ = verify_queue(release)
        path = Path(queue["protocol"])
        protocol, root = read_json(path), Path(queue["root"])
        data_hashes = {row["relative_path"]: row["sha256"] for row in
                       read_json(path.with_name("mslcc_dataset_manifest.json"))["files"]
                       if protocol["target_city"] in row["relative_path"].lower()}
        require(len(data_hashes) == 3, f"Incomplete target data: {direction}")
        verify_files(root, data_hashes)
        stages[direction] = (root, protocol)
        for seed in SEEDS:
            name = f"1p0_s{seed}"
            source = AREA / direction / name
            jobs[f"{direction}/{name}"] = {
                "protocol_sha256": sha256(path), "target_files_sha256": data_hashes,
                "source_arm_seals": {method: sha256(source / method / "seal.json") for method in methods},
                "mask_sha256": read_json(source / "clean" / "config.json")["label_hash"],
                "learned_endpoint_optical_sar": report["endpoint_areas"][f"{direction}/{name}"],
            }
    plan = {
        "scope": "Retrospective scoring of source-confirmed arm weights in both MSLCC target cities",
        "primary": ["zero", "all", "learn_adversarial_minus_endpoint"],
        "secondary_fills": ["observed_mean"],
        "paired_controls": [list(pair) for pair in CONTRASTS],
        "cases": list(CASES), "methods": methods, "block": BLOCK, "seeds": list(SEEDS),
        "source_plan_sha256": sha256(AREA / "plan.json"), "area_train_summary_sha256": sha256(AREA / "summary.json"),
        "target_support_freeze_sha256": sha256(target_anchor), "entry_sha256": sha256(Path(__file__)),
        "batch": args.batch, "device": args.device, "threads": args.threads, "torch": str(torch.__version__),
        "jobs": jobs,
    }
    destination = out / "plan.json"
    if destination.exists():
        require(read_json(destination) == plan, "Archived area replay plan differs")
    else:
        require(not args.verify, "Missing area replay plan")
        write_json(destination, plan)
    return plan, stages


def work(out, args):
    plan, stages = prepare(out, args)
    device = torch.device(args.device)
    methods = plan["methods"]
    sealed, totals = {"plan.json": sha256(out / "plan.json")}, {}
    for direction, (root, protocol) in stages.items():
        data = TargetWindows(root, protocol)
        groups = {}
        for i, tile in enumerate(data.tiles):
            y, x = tile["y0"], tile["x0"]
            require(y % protocol["tile"] == x % protocol["tile"] == 0, "Tile grid does not match spatial blocks")
            groups.setdefault((y // BLOCK, x // BLOCK), []).append(i)
        raw = {}
        for seed in SEEDS:
            subdir = f"{direction}/1p0_s{seed}"
            folder, source, anchor = out / subdir, AREA / subdir, TWO_FILLS / subdir
            folder.mkdir(parents=True, exist_ok=True)
            anchor_seal = read_json(anchor / "freeze.json")
            verify_files(anchor, anchor_seal["outputs"])
            coords = [list(point) for point in groups]
            require(coords == anchor_seal["inputs"]["coords"], f"Block order differs: {subdir}")
            meta = {"coords": coords, **plan["jobs"][subdir]}
            seal_path = folder / "freeze.json"
            if seal_path.exists():
                seal = read_json(seal_path)
                require(seal["inputs"] == meta, f"Archived scoring inputs differ: {subdir}")
                verify_files(folder, seal["outputs"])
            else:
                require(not args.verify, f"Missing scored job: {subdir}")
                template = init_experts(seed, device)["wide_dual_stream"]
                models = [deepcopy(template).eval() for _ in methods]
                for method, model in zip(methods, models, strict=True):
                    checkpoint = source / method / "weights.pt"
                    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
                print(f"{subdir}: {len(data)} tiles x {len(methods)} methods, three fills", flush=True)
                blocks = []
                for i, ids in enumerate(groups.values(), start=1):
                    blocks.append(score_block(data, ids, models, args.batch, device))
                    if i % 20 == 0:
                        print(f"{subdir}: scored {i}/{len(groups)} blocks", flush=True)
                blocks = np.stack(blocks, axis=3)
                archive(folder / "counts.npz", counts=blocks)
                write_json(seal_path, {"inputs": meta, "outputs": {"counts.npz": sha256(folder / "counts.npz")}})
            with np.load(folder / "counts.npz", allow_pickle=False) as matrices:
                raw[seed] = counts = matrices["counts"]
            with np.load(anchor / "counts.npz", allow_pickle=False) as matrices:
                expected = matrices["counts"][:, :1].sum(-1)
            require(np.issubdtype(counts.dtype, np.integer) and (counts >= 0).all()
                    and np.array_equal(counts[:, :, 0], counts[:, :, 1] + counts[:, :, 2])
                    and (counts.sum(-1) == expected).all(), f"Unpaired target pixels: {subdir}")
            sealed[f"{subdir}/freeze.json"] = sha256(seal_path)
            print(f"{subdir}: verified all method and region supports", flush=True)
        totals[direction] = summarize(raw, methods)
        del data
    summary = out / "summary.json"
    if args.verify:
        require(read_json(summary) == totals, "Area scores did not recalculate")
    else:
        write_json(summary, totals)
    sealed[summary.name] = sha256(summary)
    if args.verify:
        require(read_json(out / "freeze.json") == sealed, "Area replay hashes differ")
        print("Verified six target jobs, per-class metrics and paired spatial contrasts", flush=True)
    else:
        write_json(out / "freeze.json", sealed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    work(args.out, args)


if __name__ == "__main__":
    main()

"""Estimate paired spatial uncertainty from frozen target predictions."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from summarize_mslcc_release import SEEDS, read_json, sha256
from summarize_project2_results import RATES, ROOT, require, verify_augsburg_run, verify_files


CASES = ("clean", "optical_box_50")
MSLCC_METHODS = ("reference", "fixed", "learned", "learned_global", "learned_local")
MSLCC_PAIRS = (("fixed", "reference"), ("learned_local", "learned_global"),
               ("learned_local", "learned"))
AUGSBURG_METHODS = ("learned_local", "wide_fixed", "spcnet")
AUGSBURG_PAIRS = (("learned_local", "wide_fixed"), ("wide_fixed", "spcnet"),
                 ("learned_local", "spcnet"))
REPLICATES = 2000
DRAW_SEED = 316107


def miou(matrix):
    tp = np.diagonal(matrix, axis1=-2, axis2=-1)
    union = matrix.sum(axis=-1) + matrix.sum(axis=-2) - tp
    return np.divide(tp, union, out=np.zeros_like(tp, dtype=float), where=union > 0).mean(axis=-1)


def paired_interval(counts, names, pairs):
    """Share spatial draws across all methods and all three fitted seeds."""
    # Shape [seed, method, block, class, class].
    truth = counts[0, 0].sum(axis=-1)
    require(np.all(counts.sum(axis=-1) == truth), "Class counts differ by model or seed")
    nblocks, classes = truth.shape
    generator = np.random.default_rng(DRAW_SEED)
    weights = generator.multinomial(nblocks, np.full(nblocks, 1 / nblocks), size=REPLICATES)
    keep = (weights @ truth > 0).all(axis=-1)
    require(np.any(keep), "No resample covers the complete class set")
    totals = np.einsum("db,smbij->dsmij", weights[keep], counts, optimize=True)
    replicates = miou(totals).mean(axis=1)
    observed = miou(counts.sum(axis=2))
    contrasts = {}
    for method, comparator in pairs:
        a, b = names.index(method), names.index(comparator)
        by_seed = 100 * (observed[:, a] - observed[:, b])
        limits = 100 * np.quantile(replicates[:, a] - replicates[:, b], (.025, .975))
        contrasts[f"{method}_minus_{comparator}"] = {
            "mean_pp": float(by_seed.mean()), "seed_sample_sd_pp": float(by_seed.std(ddof=1)),
            "seed_differences_pp": dict(zip(map(str, SEEDS), by_seed.tolist(), strict=True)),
            "spatial_percentile_95_pp": limits.tolist(),
        }
    return {"blocks": nblocks, "classes": classes, "retained_draws": int(keep.sum()),
            "contrasts": contrasts}


def block_totals(tile_counts, coordinates, width):
    keys, index = np.unique(coordinates // width, axis=0, return_inverse=True)
    totals = np.zeros((len(keys), *tile_counts.shape[1:]), dtype=np.int64)
    np.add.at(totals, index, tile_counts)
    return totals


def mslcc(direction, out, device_name, threads):
    import torch

    from run_mslcc_experiments import N_CLASSES, batches, init_experts, init_routers, inputs
    from score_mslcc_robustness import corrupt
    from score_mslcc_target import TargetWindows, verify_queue

    torch.set_num_threads(threads)
    device = torch.device(device_name)
    release = ROOT / "main_results" / f"released_{direction}_20261203"
    queue, freezes = verify_queue(release)
    root, protocol_path = Path(queue["root"]), Path(queue["protocol"])
    protocol = read_json(protocol_path)
    city = protocol["target_city"]
    files = {row["relative_path"]: row["sha256"]
             for row in read_json(protocol_path.with_name("mslcc_dataset_manifest.json"))["files"]
             if city.lower() in row["relative_path"].lower()}
    require(len(files) == 3, f"Incomplete target file list for {city}")
    verify_files(root, files)
    data = TargetWindows(root, protocol)
    coordinates = np.array([(tile["y0"], tile["x0"]) for tile in data.tiles])
    tile_size = protocol["tile"]
    require((coordinates % tile_size == 0).all(), "Tile crosses a spatial block boundary")
    cases = (("clean", 0.), ("optical_box", .5))
    inputs_used = {}
    results = {}
    for rate in RATES:
        per_seed = []
        for seed in SEEDS:
            job = f"{rate}_s{seed}"
            expected_file = release / job / "score_target.json"
            expected = read_json(expected_file)["scores"]
            local_file = out / f"{direction}_{job}_tile_confusions.npz"
            if local_file.is_file():
                with np.load(local_file) as saved:
                    require(str(saved["weights_sha256"]) == freezes[job]["weights_sha256"]
                            and np.array_equal(saved["coordinates"], coordinates)
                            and str(saved["device"]) == device_name,
                            f"Inconsistent stored replay: {local_file}")
                    tile_counts = saved["counts"]
            else:
                with torch.inference_mode():
                    experts = init_experts(seed, device)
                    routers = init_routers(seed, device)
                    state = torch.load(release / job / "weights.pt", map_location=device, weights_only=True)
                    for names, models, group in ((MSLCC_METHODS[:3], experts, "experts"),
                                                  (MSLCC_METHODS[3:], routers, "routers")):
                        for name in names:
                            models[name].load_state_dict(state[group][name])
                            models[name].eval()
                    tile_counts = np.zeros((len(cases), len(MSLCC_METHODS), len(data), N_CLASSES, N_CLASSES),
                                           dtype=np.int64)
                    offset = 0
                    for batch in batches(data, 24, device):
                        optical, sar, _ = inputs(batch, device)
                        labels = batch["target"].numpy()
                        valid = (labels >= 0) & (labels < N_CLASSES)
                        size = len(labels)
                        indices = np.broadcast_to(np.arange(size)[:, None, None], labels.shape)[valid]
                        codes = N_CLASSES * (N_CLASSES * indices + labels[valid])
                        for case_index, (kind, level) in enumerate(cases):
                            o, s, _ = corrupt(optical, sar, batch["tile"], city, kind, level)
                            ref, fixed, learned = (experts[name](o, s) for name in MSLCC_METHODS[:3])
                            outputs = [ref[0], fixed[0], learned[0]]
                            outputs.extend(routers[name](ref, learned, o, s)["prob"] for name in MSLCC_METHODS[3:])
                            for arm, output in enumerate(outputs):
                                codes_arm = codes + output.argmax(1).cpu().numpy()[valid]
                                tile_counts[case_index, arm, offset:offset + size] = np.bincount(
                                    codes_arm, minlength=size * N_CLASSES**2).reshape(size, N_CLASSES, N_CLASSES)
                        offset += size
                    require(offset == len(data), "Replay missed target tiles")
            max_delta = 0.
            for i, case in enumerate(CASES):
                for j, method in enumerate(MSLCC_METHODS):
                    matrix = tile_counts[i, j].sum(axis=0)
                    baseline = expected[case][method]["all"]
                    require(np.array_equal(matrix.sum(1), np.asarray(baseline["confusion_matrix"]).sum(1)),
                            f"Replayed target class counts differ for {city}/{job}/{case}/{method}")
                    max_delta = max(max_delta, float(abs(miou(matrix) - baseline["miou"])))
            require(max_delta <= .0001, f"Replayed mIoU differs by {100 * max_delta:.4f} pp for {city}/{job}")
            if not local_file.exists():
                staged = local_file.with_suffix(".tmp.npz")
                np.savez_compressed(staged, counts=tile_counts, coordinates=coordinates, device=device_name,
                                    weights_sha256=freezes[job]["weights_sha256"])
                staged.replace(local_file)
            inputs_used[job] = {"sealed_score_sha256": sha256(expected_file),
                                "checkpoint_sha256": freezes[job]["weights_sha256"],
                                "replay_sha256": sha256(local_file),
                                "max_replay_miou_difference_pp": 100 * max_delta}
            per_seed.append(tile_counts)
            print(f"{direction}/{job} verified, max mIoU difference {100 * max_delta:.5f} pp", flush=True)
        stacked = np.stack(per_seed)
        grouped = {}
        for width in (384, 768):
            grouped[str(width)] = {}
            for i, case in enumerate(CASES):
                by_block = np.stack([
                    [block_totals(stacked[s, i, m], coordinates, width)
                     for m in range(len(MSLCC_METHODS))] for s in range(len(SEEDS))
                ])
                grouped[str(width)][case] = paired_interval(by_block, MSLCC_METHODS, MSLCC_PAIRS)
        results[rate] = grouped
    return {"city": city, "protocol_sha256": sha256(protocol_path), "inputs": inputs_used,
            "device": device_name, "threads": threads, "results": results}


def augsburg():
    protocol_path = ROOT / "protocols" / "augsburg_hsi_sar_spatial" / "protocol.json"
    protocol = read_json(protocol_path)
    ids, support = protocol["split_indices"], protocol["split_counts_by_class"]
    main = ROOT / "main_results" / "augsburg_hsi_sar_20261204"
    external = ROOT / "baselines" / "spcnet_augsburg_9patch_20261204"
    results, sources = {}, {}
    for rate in RATES:
        per_seed = []
        for seed in SEEDS:
            name = f"{rate}_s{seed}"
            _, _, target, _ = verify_augsburg_run(main, name, protocol_path, ids, support, False)
            _, _, cmp, _ = verify_augsburg_run(external, name, protocol_path, ids, support, True)
            per_case = []
            for case in CASES:
                methods = {**target["scores"][case], **cmp["scores"][case]}
                per_case.append([methods[arm]["all"]["chip_confusion_matrices"] for arm in AUGSBURG_METHODS])
            per_seed.append(per_case)
            sources[name] = {path.name: sha256(path / name / "score_target.json") for path in (main, external)}
        stack = np.array(per_seed)
        results[rate] = {case: paired_interval(stack[:, i], AUGSBURG_METHODS, AUGSBURG_PAIRS)
                         for i, case in enumerate(CASES)}
    return {"protocol_sha256": sha256(protocol_path), "inputs": sources,
            "chip_ids": ids["target"], "results": results}


def main():
    from run_mslcc_experiments import write_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("b2m", "m2b", "augsburg"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report = augsburg() if args.dataset == "augsburg" else mslcc(args.dataset, args.out, args.device, args.threads)
    output = args.out / f"{args.dataset}_paired_intervals.json"
    write_json(output, {"purpose": "post-hoc target spatial uncertainty with fixed fitted weights",
                        "sampling": "non-overlapping blocks, shared draws, condition on all classes present",
                        "seed": DRAW_SEED, "seeds": SEEDS, "draws": REPLICATES, **report})
    print(output, flush=True)


if __name__ == "__main__":
    main()

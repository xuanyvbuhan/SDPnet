"""Compare learned routers on the same frozen MSLCC rectangle-trained expert pair."""

from __future__ import annotations

import argparse
import csv
from copy import deepcopy
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import Subset

from diagnose_mslcc_cutout_control import RectangleOnly
from run_mslcc_experiments import (
    IGNORE_INDEX, RECIPE, LocalExpertRiskRouter, MSLCCSourceDataset, batches,
    empty_scores, inputs, summarize_scores, update_route, update_score, write_json,
)
from run_mslcc_wide_fixed import DIRECTIONS, RELEASE, init_experts, verify_mslcc_files, verify_queue
from score_mslcc_robustness import corrupt
from summarize_mslcc_release import describe, read_json, sha256
from summarize_project2_results import RECTANGLE, ROOT, require, sum_column, verify_files, verify_scores
from train_project2_mslcc import set_seed


ARM = "wide_dual_stream"
CONDITIONS = (("clean", "clean", 0.), ("optical_box_50", "optical_box", .5))
ROUTING = ("global", "local", "local_exclusive")
METHODS = ("reference", "robust_rectangle", "mean", *ROUTING)
ARTIFACTS = ("config.json", "router_weights.pt", "train.csv", "score_val.json")


def fit(routers, reference, robust, data, steps, device, seed, log):
    optimizers = {
        name: torch.optim.AdamW(router.parameters(), lr=RECIPE["router_lr"],
                                weight_decay=RECIPE["weight_decay"])
        for name, router in routers.items()
    }
    view = RectangleOnly(1, "fixed").to(device)
    torch.manual_seed(seed + 101)
    with log.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("step", "labelled_pixels", "reference_only", "robust_only", *ROUTING))
        for step, batch in enumerate(batches(data, RECIPE["batch_size"], device, seed + 102), 1):
            optical, sar, target = inputs(batch, device)
            valid = target != IGNORE_INDEX
            with torch.no_grad():
                optical, sar = view(optical, sar)
                ref, rob = reference(optical, sar), robust(optical, sar)
                observed = target[valid]
                logits = (ref[0].permute(0, 2, 3, 1)[valid], rob[0].permute(0, 2, 3, 1)[valid])
                per_expert_ce = torch.stack([F.cross_entropy(x, observed, reduction="none") for x in logits], 1)
                preferred = (-per_expert_ce / RECIPE["rank_temperature"]).softmax(1)
                right_ref, right_rob = [x.argmax(1) == observed for x in logits]
                exclusive = torch.stack((right_ref & ~right_rob, right_rob & ~right_ref), 1)
                group_sizes = exclusive.sum(0)
            losses = []
            for name, router in routers.items():
                optimizer = optimizers[name]
                optimizer.zero_grad(set_to_none=True)
                output = router(ref, rob, optical, sar)
                mixture = F.nll_loss(output["log_prob"], target, ignore_index=IGNORE_INDEX)
                log_weights = output["log_weights"].permute(0, 2, 3, 1)[valid]
                if name == "local_exclusive":
                    group_loss = -(exclusive * log_weights).sum(0) / group_sizes.clamp_min(1)
                    risk = group_loss.sum() / (group_sizes > 0).sum().clamp_min(1)
                else:
                    risk = -(preferred * log_weights).sum(1).mean()
                loss = mixture + RECIPE["rank_weight"] * risk
                loss.backward()
                optimizer.step()
                losses.append(loss.detach())
            losses = torch.stack(losses)
            require(bool(losses.isfinite().all()), f"Non-finite router loss at update {step}")
            writer.writerow((step, observed.numel(), *group_sizes.tolist(), *losses.tolist()))
            if step % 250 == 0 or step == steps:
                stream.flush()
                print(f"  router updates {step}/{steps}", flush=True)
            if step == steps:
                return
    raise ValueError(f"Ran out of supervised batches before update {steps}")


@torch.inference_mode()
def score(reference, robust, routers, data, city, device):
    totals = empty_scores(METHODS, CONDITIONS)
    for batch in batches(data, 16, device):
        optical, sar, target = inputs(batch, device)
        for case, kind, level in CONDITIONS:
            observed_opt, observed_sar, damaged = corrupt(optical, sar, batch["tile"], city, kind, level)
            ref, rob = reference(observed_opt, observed_sar), robust(observed_opt, observed_sar)
            pred_ref, pred_rob = ref[0].argmax(1), rob[0].argmax(1)
            group = totals[case]
            update_score(group["reference"], pred_ref, target, damaged)
            update_score(group["robust_rectangle"], pred_rob, target, damaged)
            average = (ref[0].softmax(1) + rob[0].softmax(1)).argmax(1)
            update_score(group["mean"], average, target, damaged)
            for method, router in routers.items():
                result = router(ref, rob, observed_opt, observed_sar)
                update_score(group[method], result["prob"].argmax(1), target, damaged)
                update_route(group[method], result["weights"][:, 1], pred_ref, pred_rob, target, damaged)
    return summarize_scores(totals)


def run_one(out, config, paths, root, protocol, device):
    seed = config["seed"]
    rate = config["ratio"]
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "config.json", config)
    reference = init_experts(seed, device)[ARM]
    checkpoint = torch.load(paths["reference"], map_location=device, weights_only=True)
    reference.load_state_dict(checkpoint["experts"][ARM])
    del checkpoint
    robust = deepcopy(reference)
    robust.load_state_dict(torch.load(paths["robust"], map_location=device, weights_only=True))
    reference.eval().requires_grad_(False)
    robust.eval().requires_grad_(False)
    set_seed(seed + 1)
    template = LocalExpertRiskRouter(1., "local").to(device)
    routers = {name: deepcopy(template) for name in ROUTING}
    routers["global"].routing = "global"
    train = MSLCCSourceDataset(root, protocol, "train", rate, seed)
    labelled = [i for i, tile_id in enumerate(train.tile_ids) if tile_id in train.selected_by_tile]
    require(len(labelled) == config["supervised_tiles"], "Router training tile count differs")
    fit(routers, reference, robust, Subset(train, labelled), config["steps"], device, seed, out / "train.csv")
    del train
    for router in routers.values():
        router.eval()
    torch.save({name: router.state_dict() for name, router in routers.items()}, out / "router_weights.pt")
    val = MSLCCSourceDataset(root, protocol, "val", rate, seed,
                             max_tiles=12 if config["smoke"] else None)
    result = score(reference, robust, routers, val, protocol["source_city"], device)
    expected = None if config["smoke"] else read_json(paths["source_score"])
    supports = verify_scores(result, str(out))
    if expected is not None:
        for (case, region), support in supports.items():
            anchor = expected["scores"][case][ARM][region]["confusion_matrix"]
            require(support == list(map(sum, anchor)), f"Validation pixel support differs: {case}/{region}")
    record = {"split": "val", "city": protocol["source_city"], "tiles": len(val), "scores": result}
    write_json(out / "score_val.json", record)
    write_json(out / "source_freeze.json", {name: sha256(out / name) for name in ARTIFACTS})
    return record


def summarize(records):
    first = next(iter(records.values()))
    return {
        case: {
            region: {
                "miou": {name: describe({seed: rec["scores"][case][name][region]["miou"]
                                          for seed, rec in records.items()}) for name in METHODS},
                "paired_miou": {
                    f"{name}_minus_{base}": describe({
                        seed: rec["scores"][case][name][region]["miou"]
                        - rec["scores"][case][base][region]["miou"] for seed, rec in records.items()
                    })
                    for name in ROUTING for base in ("robust_rectangle", "mean", "global") if name != base
                },
            } for region in ("all", "damaged", "undamaged") if region in first["scores"][case]["reference"]
        } for case, *_ in CONDITIONS
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    base_freeze = RECTANGLE / "pre_target_freeze.json"
    rectangle_seals = read_json(base_freeze)
    directions = DIRECTIONS[:1] if args.smoke else DIRECTIONS
    paths = (Path(__file__), base_freeze, RELEASE / "model.py",
             *(Path(__file__).with_name(name) for name in (
                 "diagnose_mslcc_cutout_control.py", "run_mslcc_experiments.py",
                 "score_mslcc_robustness.py", "train_project2_mslcc.py")))
    queue = {
        "scope": "source validation at 1%, exploratory after the initial test scores",
        "primary": "all labelled source validation pixels at optical_box_50, paired against robust_rectangle",
        "secondary": "clean, masked and unmasked pixels, global and equal-weight controls",
        "training_view": "same RectangleOnly sampler used for the frozen robust expert, on sparse source masks",
        "training_loss": "mixture NLL + 0.2 × risk loss; exclusive arm averages the available exclusive groups",
        "checkpoint": "last step, same update budget as the released routers, match both experts and views across arms",
        "directions": list(directions), "conditions": [list(case) for case in CONDITIONS],
        "device": args.device, "threads": args.threads, "torch": str(torch.__version__), "smoke": args.smoke,
        "sha256": {path.relative_to(ROOT).as_posix(): sha256(path) for path in paths},
    }
    args.out.mkdir(parents=True, exist_ok=args.resume)
    queue_path = args.out / "queue.json"
    if queue_path.exists():
        require(read_json(queue_path) == queue, "Resume queue differs")
    else:
        write_json(queue_path, queue)
    results = {}
    for direction in directions:
        release = ROOT / "main_results" / f"released_{direction}_20261203"
        schedule, release_seals = verify_queue(release)
        root, protocol_path = Path(schedule["root"]), Path(schedule["protocol"])
        verify_mslcc_files(root, protocol_path)
        protocol = read_json(protocol_path)
        jobs = [job for job in schedule["jobs"] if float(job["ratio"]) == .01]
        records = {}
        for job in jobs[:1] if args.smoke else jobs:
            name, seed = job["dir"], job["seed"]
            key = f"{direction}/{name}"
            rectangle = RECTANGLE / key
            rectangle_seal_path = rectangle / "source_freeze.json"
            require(sha256(rectangle_seal_path) == rectangle_seals[key], f"Rectangle seal differs: {key}")
            rectangle_seal = read_json(rectangle_seal_path)
            verify_files(rectangle, rectangle_seal)
            original = release / name
            reference = original / "weights.pt"
            reference_hash = release_seals[name]["weights_sha256"]
            require(sha256(reference) == reference_hash, f"Reference weights differ: {key}")
            released = read_json(original / "config.json")
            masked = read_json(rectangle / "config.json")
            fields = ("protocol_sha256", "label_summary", "wide_widths", "steps", "ratio", "seed")
            require(all(released[field] == masked[field] for field in fields), f"Expert pair differs: {key}")
            config = {
                **queue, "seed": seed, "ratio": released["ratio"], "protocol_sha256": sha256(protocol_path),
                "mask_sha256": released["label_summary"]["mask_sha256"],
                "steps": 4 if args.smoke else released["router_steps"],
                "supervised_tiles": released["source_supervised_tiles"],
                "checkpoint_sha256": {"reference": reference_hash, "robust": rectangle_seal["weights.pt"]},
            }
            out = args.out / key
            print(f"Source validation comparison {key}", flush=True)
            if (out / "source_freeze.json").exists():
                require(read_json(out / "config.json") == config, f"Resume settings differ: {key}")
                sealed = read_json(out / "source_freeze.json")
                require(set(sealed) == set(ARTIFACTS), f"Incomplete run seal: {key}")
                verify_files(out, sealed)
                record = read_json(out / "score_val.json")
            else:
                # Write interrupted attempts to distinct directories and keep their logs.
                if out.exists():
                    previous = sum(1 for _ in out.parent.glob(f"{name}.interrupted_*"))
                    out.rename(out.with_name(f"{name}.interrupted_{previous + 1}"))
                record = run_one(out, config, {"reference": reference, "robust": rectangle / "weights.pt",
                                                "source_score": original / "score_val.json"},
                                 root, protocol, device)
            verify_scores(record["scores"], key)
            used = sum_column(out / "train.csv", "labelled_pixels", config["steps"])
            require(used > 0, f"Empty router supervision: {key}")
            records[seed] = record
            write_json(args.out / f"summary_{direction}_partial.json", summarize(records))
            print(f"  scored {record['tiles']} validation tiles, {used} labelled pixel exposures", flush=True)
        results[direction] = summarize(records)
    write_json(args.out / "summary.json", results)


if __name__ == "__main__":
    main()

"""Resume target scoring from a fully sealed MSLCC training queue."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import Subset

from run_mslcc_experiments import (
    MAIN_CONDITIONS, RELEASE, CountryWindows, init_experts, init_routers, score, write_json,
)
from summarize_mslcc_release import collect, read_json, sha256


class TargetWindows(CountryWindows):
    def __getitem__(self, index):
        row = super().__getitem__(index)
        # Only spatial coordinates are required for scoring. The protocol also
        # stores optional annotations that cannot be collated by DataLoader.
        row["tile"] = {axis: row["tile"][axis] for axis in ("y0", "x0")}
        return row


def verify_queue(run):
    queue = read_json(run / "queue.json")
    direction, _, pending = collect(run, "val")
    seals = {row["dir"]: row for row in read_json(run / "pre_target_freeze.json")}
    if pending or set(seals) != {job["dir"] for job in queue["jobs"]} or direction != queue["direction"]:
        raise ValueError(f"Incomplete validation or pre-target seal: {run}")
    for name, seal in seals.items():
        for key, filename in (("config_sha256", "config.json"), ("validation_sha256", "score_val.json"),
                              ("weights_sha256", "weights.pt")):
            path = run / name / filename
            if sha256(path) != seal[key]:
                raise ValueError(f"File changed since target freeze: {path}")
    collect(run, "target")
    return queue, seals


def run_scores(run, batch_size, limit):
    queue, seals = verify_queue(run)
    root, protocol_file = Path(queue["root"]), Path(queue["protocol"])
    protocol = read_json(protocol_file)
    inputs_manifest = protocol_file.with_name("mslcc_dataset_manifest.json")
    city = protocol["target_city"]
    for entry in read_json(inputs_manifest)["files"]:
        if city.lower() in entry["relative_path"].lower():
            path = root / entry["relative_path"]
            if sha256(path) != entry["sha256"]:
                raise ValueError(f"Dataset file checksum mismatch: {path}")
    data = TargetWindows(root, protocol)
    if limit is not None:
        data = Subset(data, range(min(limit, len(data))))
    here = Path(__file__)
    inputs = {"protocol": protocol_file, "model": RELEASE / "model.py", "dataset_manifest": inputs_manifest,
              "loader": here.with_name("train_project2_mslcc.py"), "runner": here.with_name("run_mslcc_experiments.py")}
    hashes = {f"{key}_sha256": sha256(path) for key, path in inputs.items()}
    for job in queue["jobs"][:1] if limit is not None else queue["jobs"]:
        name = job["dir"]
        folder = run / name
        path = folder / ("score_target_smoke.json" if limit else "score_target.json")
        if path.exists():
            continue
        config = read_json(folder / "config.json")
        if any(config[key] != digest for key, digest in hashes.items()):
            raise ValueError(f"Target scoring inputs changed since training: {folder}")
        seed, device = config["seed"], torch.device(config["device"])
        experts, routers = init_experts(seed, device), init_routers(seed, device)
        saved = torch.load(folder / "weights.pt", map_location=device, weights_only=True)
        for models, group in ((experts, "experts"), (routers, "routers")):
            for arm, model in models.items():
                model.load_state_dict(saved[group][arm])
        print(f"Scoring {name}, {city}, {len(data)} windows", flush=True)
        result = score(experts, routers, data, city, device, batch_size, MAIN_CONDITIONS)
        write_json(path, {"split": "target", "city": city, "tiles": len(data), "conditions": MAIN_CONDITIONS,
                          "checkpoint_sha256": seals[name]["weights_sha256"], "batch_size": batch_size,
                          "score_code_sha256": sha256(here), "scores": result})
        miou = 100 * result["clean"]["learned_local"]["all"]["miou"]
        print(f"Verified {name}, clean mIoU {miou:.2f}", flush=True)
    if limit is None:
        _, _, pending = collect(run, "target")
        if pending:
            raise ValueError(f"Missing final scores for {pending}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--max-tiles", type=int)
    args = parser.parse_args()
    if args.batch_size < 1 or (args.max_tiles is not None and args.max_tiles < 1):
        parser.error("batch size and tile limit must be positive")
    run_scores(args.run, args.batch_size, args.max_tiles)


if __name__ == "__main__":
    main()

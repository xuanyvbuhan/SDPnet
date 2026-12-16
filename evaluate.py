"""Evaluate a frozen SDPnet run on the complete MSLCC target grid."""

import argparse
import json
from pathlib import Path

from sdpnet.data import Tiles
from sdpnet.evaluation import evaluate
from sdpnet.runtime import configure, load_run, save_json, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True, help="Run directory from train.py")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    model, config = load_run(args.run, configure(args.device))
    path = args.run / "protocol.json"
    if sha256(path) != config["protocol_sha256"]:
        raise ValueError("The protocol does not match the source selection.")
    target = Tiles(args.data, json.loads(path.read_text(encoding="utf-8")), "target")
    gamma = config["gamma"]
    results = evaluate(model, target, target.city, counts=config["prior_counts"], gammas=(gamma,))[gamma]
    for name, record in results.items():
        print(f"{target.city} {name}: OA {record['oa']:.2f}  AA {record['aa']:.2f}  mIoU {record['miou']:.2f}")
    save_json(args.run / "target.json", {
        "city": target.city, "tiles": len(target), "gamma": gamma, "scores": results,
        "weights_sha256": config["weights_sha256"],
    })


if __name__ == "__main__":
    main()

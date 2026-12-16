"""Predict a single aligned MSLCC tile from raw bands and an optional optical gap mask."""

import argparse
from pathlib import Path

import numpy as np
import torch

from sdpnet.data import SIZE
from sdpnet.evaluation import score_weights
from sdpnet.runtime import configure, load_run


def standardize(raw, stats):
    mean = np.asarray(stats["mean"], dtype=np.float32)[:, None, None]
    std = np.asarray(stats["std"], dtype=np.float32)[:, None, None]
    if raw.shape != (len(mean), SIZE, SIZE):
        raise ValueError(f"Expected raw array shape {(len(mean), SIZE, SIZE)}, got {raw.shape}.")
    return (raw.astype(np.float32) - mean) / np.maximum(std, 1e-6)


@torch.inference_mode()
def predict(model, config, optical, sar, missing=None):
    stats = config["normalization"]
    optical = standardize(optical, stats["s2"])
    sar = standardize(sar, stats["s1"])
    if missing is not None:
        if missing.shape != (SIZE, SIZE) or not np.isin(missing, (0, 1)).all():
            raise ValueError("missing must be a binary 96 x 96 mask.")
        optical[:, missing.astype(bool)] = 0
    if not (np.isfinite(optical).all() and np.isfinite(sar).all()):
        raise ValueError("Input contains nonfinite values outside the optical gap.")
    device = next(model.parameters()).device
    weights = score_weights(config["prior_counts"], config["gamma"], device)
    logits = model(torch.from_numpy(optical[None]).to(device), torch.from_numpy(sar[None]).to(device))
    labels = (logits.softmax(1) * weights).argmax(1)
    return labels[0].cpu().numpy().astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Path with selection.json and sdpnet.pt")
    parser.add_argument("--input", type=Path, required=True, help="NPZ with optical, sar and optional missing")
    parser.add_argument("--out", type=Path, required=True, help="Destination NPY file")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    model, config = load_run(args.run, configure(args.device))
    with np.load(args.input, allow_pickle=False) as tile:
        prediction = predict(model, config, tile["optical"], tile["sar"], tile.get("missing"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as f:
        np.save(f, prediction, allow_pickle=False)
    print(f"Saved {prediction.shape} class map to {args.out}")


if __name__ == "__main__":
    main()

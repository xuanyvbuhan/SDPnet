"""Train SDPnet on one MSLCC source city and select scores on source folds."""

import argparse
from pathlib import Path

import torch

from sdpnet.data import CITIES, Tiles, make_protocol
from sdpnet.evaluation import select_scores
from sdpnet.model import SDPnet
from sdpnet.runtime import configure, save_json, sha256
from sdpnet.training import fit_stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="MSLCC folder with images/ and annotations/")
    parser.add_argument("--encoder", type=Path, required=True, help="MiT-B2 ImageNet pytorch_model.bin")
    parser.add_argument("--out", type=Path, required=True, help="A new run directory")
    parser.add_argument("--direction", choices=CITIES, required=True)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new --out directory to avoid overwriting a previous run.")
    if not args.encoder.is_file():
        parser.error("MiT-B2 file missing. See the pretrained encoder link in README.md.")
    device = configure(args.device)
    protocol = make_protocol(args.data, args.direction, args.seed)
    train = Tiles(args.data, protocol, "train")
    val = Tiles(args.data, protocol, "val")
    args.out.mkdir(parents=True, exist_ok=False)
    save_json(args.out / "protocol.json", protocol)
    print(f"{device} | {train.city} | {len(train)} train tiles | {len(val)} validation tiles", flush=True)

    warm = args.out / "warmup.pt"
    final = args.out / "sdpnet.pt"
    first = fit_stage(train, val, args.seed, device, args.encoder, warm, warmup=True)
    second = fit_stage(train, val, args.seed, device, warm, final, warmup=False)
    model = SDPnet()
    model.load_state_dict(torch.load(final, map_location="cpu", weights_only=True))
    selection = select_scores(model.to(device), val)
    selection.update(
        direction=args.direction,
        seed=args.seed,
        device=str(device),
        torch_version=str(torch.__version__),
        normalization=protocol["normalization"]["stats"],
        warmup=first,
        continuation=second,
        protocol_sha256=sha256(args.out / "protocol.json"),
        encoder_sha256=sha256(args.encoder),
        weights_sha256=sha256(final),
    )
    save_json(args.out / "selection.json", selection)
    print(f"Selected source exponent {selection['gamma']}. Saved run in {args.out}.")


if __name__ == "__main__":
    main()

"""Runtime configuration and file formats shared by the command-line tools."""

import hashlib
import json
from pathlib import Path

import torch

from .model import SDPnet


def configure(device):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Select --device cpu or install a CUDA build of PyTorch.")
    return torch.device(device)


def sha256(path: Path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_run(folder: Path, device):
    config = json.loads((folder / "selection.json").read_text(encoding="utf-8"))
    weights = folder / "sdpnet.pt"
    if sha256(weights) != config["weights_sha256"]:
        raise ValueError("The checkpoint does not match the selection file.")
    model = SDPnet()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.to(device).eval(), config

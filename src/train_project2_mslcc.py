"""Reproducible source-city training and evaluation for project two."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import json
import random
from pathlib import Path
import sys
from typing import Dict, List, Optional

import numpy as np
import tifffile
import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from project2_model import TwoExpertRiskRoutingModel, ModelOutput


N_CLASSES = 4
IGNORE_INDEX = 255
CLASS_NAMES = ("agriculture", "forest", "built_up", "water")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _city_path(root: Path, city: str, kind: str, sensor: Optional[str] = None) -> Path:
    if kind == "annotation":
        return root / "annotations" / f"{city}_anno.tif"
    if kind == "image" and sensor is not None:
        return root / "images" / f"{city.capitalize()}_{sensor}.tif"
    raise ValueError(f"invalid MSLCC path request: {kind} {sensor}")


def _open_memmap(path: Path) -> np.ndarray:
    try:
        return tifffile.memmap(path)
    except ValueError:
        return tifffile.imread(path)


def _raster_window(raster: np.ndarray, tile: dict) -> np.ndarray:
    y0, y1, x0, x1 = tile["y0"], tile["y1"], tile["x0"], tile["x1"]
    if raster.ndim == 2:
        patch = raster[y0:y1, x0:x1][None]
    elif raster.shape[:2] == tuple(tile["spatial_shape"]):
        patch = np.moveaxis(raster[y0:y1, x0:x1, :], -1, 0)
    elif raster.shape[-2:] == tuple(tile["spatial_shape"]):
        patch = raster[:, y0:y1, x0:x1]
    else:
        raise ValueError(f"raster layout {raster.shape} does not match tile grid {tile['spatial_shape']}")
    return np.asarray(patch, dtype=np.float32)


def _decode_labels(raw: np.ndarray) -> np.ndarray:
    labels = np.full(raw.shape, IGNORE_INDEX, dtype=np.int64)
    for raw_value, class_index in ((1, 0), (2, 1), (3, 2), (4, 3)):
        labels[raw == raw_value] = class_index
    return labels


class MSLCCSourceDataset(Dataset):
    def __init__(self, root: Path, protocol: dict, split: str, ratio: float,
                 seed: int, max_tiles: Optional[int] = None) -> None:
        self.root = root
        self.protocol = protocol
        self.city = protocol["source_city"]
        self.split = split
        self.ratio = float(ratio)
        self.seed = int(seed)
        spatial_shape = tuple(protocol["audits"][self.city]["shape"])
        self.tiles = [dict(tile, spatial_shape=spatial_shape)
                      for tile in protocol["source_tiles"] if tile["split"] == split]
        if max_tiles is not None:
            self.tiles = self.tiles[:max_tiles]
        self.optical = _open_memmap(_city_path(root, self.city, "image", "s2"))
        self.sar = _open_memmap(_city_path(root, self.city, "image", "s1"))
        raw_annotation = tifffile.imread(_city_path(root, self.city, "annotation"))
        self.labels = _decode_labels(raw_annotation)
        self.optical_stats = protocol["normalization"]["stats"]["s2"]
        self.sar_stats = protocol["normalization"]["stats"]["s1"]
        self.selected_by_tile: Dict[int, np.ndarray] = {}
        if split == "train":
            train_tiles = [tile for tile in protocol["source_tiles"] if tile["split"] == "train"]
            train_tile_index = {
                (tile["y0"], tile["x0"], tile["y1"], tile["x1"]): index
                for index, tile in enumerate(train_tiles)
            }
            run = next(
                run for run in protocol["runs"]
                if int(run["seed"]) == self.seed and abs(float(run["ratio"]) - self.ratio) < 1e-12
            )
            for entry in run["source_mask"]["selected_by_tile"]:
                self.selected_by_tile[int(entry["tile_id"])] = np.asarray(
                    entry["flat_pixels"], dtype=np.int64
                )
            self.tile_ids = [train_tile_index[(tile["y0"], tile["x0"], tile["y1"], tile["x1"])]
                             for tile in self.tiles]
        else:
            self.tile_ids = list(range(len(self.tiles)))

    def __len__(self) -> int:
        return len(self.tiles)

    @staticmethod
    def _normalize(patch: np.ndarray, stats: dict) -> np.ndarray:
        mean = np.asarray(stats["mean"], dtype=np.float32)[:, None, None]
        std = np.asarray(stats["std"], dtype=np.float32)[:, None, None]
        return (patch - mean) / np.maximum(std, 1e-6)

    def __getitem__(self, index: int) -> dict:
        tile = self.tiles[index]
        optical = self._normalize(_raster_window(self.optical, tile), self.optical_stats)
        sar = self._normalize(_raster_window(self.sar, tile), self.sar_stats)
        target = np.full((tile["y1"] - tile["y0"], tile["x1"] - tile["x0"]),
                         IGNORE_INDEX, dtype=np.int64)
        labels = self.labels[tile["y0"]:tile["y1"], tile["x0"]:tile["x1"]]
        if self.split == "train":
            selected = self.selected_by_tile.get(self.tile_ids[index], np.empty(0, dtype=np.int64))
            if selected.size:
                target.reshape(-1)[selected] = labels.reshape(-1)[selected]
        else:
            target = labels.copy()
        return {
            "optical": torch.from_numpy(np.ascontiguousarray(optical)),
            "sar": torch.from_numpy(np.ascontiguousarray(sar)),
            "target": torch.from_numpy(np.ascontiguousarray(target)),
            "tile": tile,
        }


def _confusion_matrix(prediction: Tensor, target: Tensor, num_classes: int) -> np.ndarray:
    prediction = prediction.detach().cpu().numpy().reshape(-1)
    target = target.detach().cpu().numpy().reshape(-1)
    valid = (target >= 0) & (target < num_classes)
    encoded = num_classes * target[valid] + prediction[valid]
    matrix = np.bincount(encoded, minlength=num_classes * num_classes)
    return matrix.reshape(num_classes, num_classes)


def metrics_from_confusion(matrix: np.ndarray) -> dict:
    true_positive = np.diag(matrix).astype(np.float64)
    support = matrix.sum(axis=1).astype(np.float64)
    predicted = matrix.sum(axis=0).astype(np.float64)
    total = matrix.sum()
    iou_denominator = support + predicted - true_positive
    iou = np.divide(true_positive, iou_denominator,
                    out=np.zeros_like(true_positive), where=iou_denominator > 0)
    f1_denominator = support + predicted
    f1 = np.divide(2.0 * true_positive, f1_denominator,
                   out=np.zeros_like(true_positive), where=f1_denominator > 0)
    return {
        "oa": float(true_positive.sum() / total) if total else 0.0,
        "macro_f1": float(f1.mean()),
        "miou": float(iou.mean()),
        "per_class_iou": {CLASS_NAMES[index]: float(value) for index, value in enumerate(iou)},
        "per_class_f1": {CLASS_NAMES[index]: float(value) for index, value in enumerate(f1)},
        "confusion_matrix": matrix.astype(int).tolist(),
    }


def _segmentation_loss(output: ModelOutput, target: Tensor, routing: str,
                       expert_weight: float, risk_weight: float,
                       risk_target_temperature: float) -> Dict[str, Tensor]:
    valid = target != IGNORE_INDEX
    if not torch.any(valid):
        raise ValueError("batch contains no labeled pixels")
    fused_loss = F.nll_loss(output.fused_log_probs, target, ignore_index=IGNORE_INDEX)
    reference_loss = F.cross_entropy(output.reference_logits, target, ignore_index=IGNORE_INDEX)
    robust_loss = F.cross_entropy(output.robust_logits, target, ignore_index=IGNORE_INDEX)
    if routing == "reference_only":
        total = reference_loss
        risk_loss = fused_loss.detach() * 0.0
    elif routing == "robust_only":
        total = robust_loss
        risk_loss = fused_loss.detach() * 0.0
    elif routing == "fixed_average":
        total = fused_loss + expert_weight * (reference_loss + robust_loss)
        risk_loss = fused_loss.detach() * 0.0
    else:
        pixel_reference = F.cross_entropy(output.reference_logits, target,
                                          ignore_index=IGNORE_INDEX, reduction="none")
        pixel_robust = F.cross_entropy(output.robust_logits, target,
                                       ignore_index=IGNORE_INDEX, reduction="none")
        risk_target = torch.sigmoid((pixel_reference - pixel_robust)
                                    / risk_target_temperature).detach()
        robust_weight = output.expert_weights[:, 1].clamp(1e-6, 1.0 - 1e-6)
        risk_loss = F.binary_cross_entropy(robust_weight[valid], risk_target[valid])
        total = fused_loss + expert_weight * (reference_loss + robust_loss) + risk_weight * risk_loss
    return {
        "total": total,
        "fused_segmentation": fused_loss,
        "reference_segmentation": reference_loss,
        "robust_segmentation": robust_loss,
        "risk_supervision": risk_loss,
    }


@torch.no_grad()
def evaluate(model: TwoExpertRiskRoutingModel, loader: DataLoader, device: torch.device,
             routing: str) -> dict:
    model.eval()
    matrix = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    robust_weights = []
    for batch in loader:
        optical = batch["optical"].to(device, non_blocking=True)
        sar = batch["sar"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        output = model(optical, sar, routing=routing, apply_degradation=False)
        prediction = output.fused_log_probs.argmax(dim=1)
        matrix += _confusion_matrix(prediction, target, N_CLASSES)
        robust_weights.append(float(output.expert_weights[:, 1].mean().cpu()))
    metrics = metrics_from_confusion(matrix)
    metrics["robust_weight_mean"] = float(np.mean(robust_weights)) if robust_weights else 0.0
    return metrics


@dataclass
class RunConfig:
    dataset: str
    source_city: str
    target_city: str
    ratio: float
    seed: int
    routing: str
    epochs: int
    max_steps: int
    batch_size: int
    width: int
    learning_rate: float
    weight_decay: float
    sigma_min: float
    sigma_max: float
    initial_sigma: float
    clean_probability: float
    route_temperature: float
    expert_loss_weight: float
    risk_loss_weight: float
    risk_target_temperature: float
    train_tiles: Optional[int]
    val_tiles: Optional[int]
    device: str


def _json_default(value):
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def run(config: RunConfig, root: Path, protocol_path: Path, out_dir: Path) -> dict:
    set_seed(config.seed)
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    config.source_city = protocol["source_city"]
    config.target_city = protocol["target_city"]
    device = torch.device(config.device)
    train_set = MSLCCSourceDataset(root, protocol, "train", config.ratio, config.seed,
                                   config.train_tiles)
    val_set = MSLCCSourceDataset(root, protocol, "val", config.ratio, config.seed,
                                 config.val_tiles)
    train_loader = DataLoader(train_set, batch_size=config.batch_size, shuffle=True,
                              num_workers=0, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_set, batch_size=config.batch_size, shuffle=False,
                            num_workers=0, pin_memory=device.type == "cuda")
    model = TwoExpertRiskRoutingModel(
        optical_channels=4,
        sar_channels=1,
        num_classes=N_CLASSES,
        width=config.width,
        sigma_min=config.sigma_min,
        sigma_max=config.sigma_max,
        initial_sigma=config.initial_sigma,
        clean_probability=config.clean_probability,
        route_temperature=config.route_temperature,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                  weight_decay=config.weight_decay)
    history: List[dict] = []
    validation_history: List[dict] = []
    global_step = 0
    best_validation = None
    best_epoch = None
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out_dir / "checkpoint.pt"
    for epoch in range(config.epochs):
        model.train()
        for batch in train_loader:
            optical = batch["optical"].to(device, non_blocking=True)
            sar = batch["sar"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            output = model(optical, sar, routing=config.routing, apply_degradation=True)
            losses = _segmentation_loss(
                output,
                target,
                config.routing,
                expert_weight=config.expert_loss_weight,
                risk_weight=config.risk_loss_weight,
                risk_target_temperature=config.risk_target_temperature,
            )
            losses["total"].backward()
            optimizer.step()
            global_step += 1
            record = {
                "epoch": epoch,
                "step": global_step,
                "loss": float(losses["total"].detach().cpu()),
                "fused_segmentation": float(losses["fused_segmentation"].detach().cpu()),
                "reference_segmentation": float(losses["reference_segmentation"].detach().cpu()),
                "robust_segmentation": float(losses["robust_segmentation"].detach().cpu()),
                "risk_supervision": float(losses["risk_supervision"].detach().cpu()),
                "sigma_optical": float(output.degradation_strengths["optical"].detach().cpu()),
                "sigma_sar": float(output.degradation_strengths["sar"].detach().cpu()),
            }
            history.append(record)
            if config.max_steps and global_step >= config.max_steps:
                break
        if config.max_steps and global_step >= config.max_steps:
            epoch_complete = True
        else:
            epoch_complete = False
        validation = evaluate(model, val_loader, device, config.routing)
        validation_record = {"epoch": epoch, **validation}
        validation_history.append(validation_record)
        if best_validation is None or validation["miou"] > best_validation["miou"]:
            best_validation = validation
            best_epoch = epoch
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "step": global_step, "epoch": epoch, "config": asdict(config)},
                       checkpoint_path)
        if epoch_complete:
            break

    (out_dir / "protocol.json").write_text(protocol_path.read_text(encoding="utf-8"), encoding="utf-8")
    (out_dir / "config.json").write_text(json.dumps(asdict(config), indent=2, default=_json_default), encoding="utf-8")
    (out_dir / "train_metrics.jsonl").write_text(
        "\n".join(json.dumps(record) for record in history) + "\n", encoding="utf-8"
    )
    with (out_dir / "train_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        if history:
            writer = csv.DictWriter(handle, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
    summary = {
        "status": "ok",
        "config": asdict(config),
        "protocol": str(protocol_path),
        "steps": global_step,
        "best_epoch": best_epoch,
        "best_validation": best_validation,
        "validation_history": validation_history,
        "checkpoint": str(checkpoint_path),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=_json_default),
                                            encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path,
                        default=Path(r"D:\datasets\MSLCC\extracted\multi_sensor_landcover_classification"))
    parser.add_argument("--protocol", type=Path,
                        default=project_root / "protocols" / "mslcc_berlin_to_munich_equal_class.json")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--ratio", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--routing", choices=("reference_only", "robust_only", "fixed_average",
                                                "global_gate", "local"), default="local")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--sigma-min", type=float, default=0.05)
    parser.add_argument("--sigma-max", type=float, default=0.50)
    parser.add_argument("--initial-sigma", type=float, default=0.25)
    parser.add_argument("--clean-probability", type=float, default=0.25)
    parser.add_argument("--route-temperature", type=float, default=1.0)
    parser.add_argument("--expert-loss-weight", type=float, default=0.25)
    parser.add_argument("--risk-loss-weight", type=float, default=0.10)
    parser.add_argument("--risk-target-temperature", type=float, default=0.20)
    parser.add_argument("--train-tiles", type=int, default=None)
    parser.add_argument("--val-tiles", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    config = RunConfig(
        dataset="MSLCC",
        source_city=protocol["source_city"],
        target_city=protocol["target_city"],
        ratio=args.ratio,
        seed=args.seed,
        routing=args.routing,
        epochs=args.epochs,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        width=args.width,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        sigma_min=args.sigma_min,
        sigma_max=args.sigma_max,
        initial_sigma=args.initial_sigma,
        clean_probability=args.clean_probability,
        route_temperature=args.route_temperature,
        expert_loss_weight=args.expert_loss_weight,
        risk_loss_weight=args.risk_loss_weight,
        risk_target_temperature=args.risk_target_temperature,
        train_tiles=args.train_tiles,
        val_tiles=args.val_tiles,
        device=args.device,
    )
    summary = run(config, args.root, args.protocol, args.out_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()

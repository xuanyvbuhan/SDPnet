"""MSLCC cross-city grids, class-balanced sparse labels and source statistics."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import tifffile
import torch
from torch.utils.data import Dataset


CLASSES = ("agriculture", "forest", "built_up", "water")
CITIES = {"b2m": ("berlin", "munich"), "m2b": ("munich", "berlin")}
IGNORE = 255
SIZE = 96
BLOCK = 384
RATIO = 0.01


def _labels(root, city):
    raw = tifffile.imread(root / "annotations" / f"{city}_anno.tif")
    if raw.ndim != 2 or raw.dtype.kind not in "ui" or raw.min() < 0 or raw.max() > 4:
        raise ValueError(f"Expected a 2D MSLCC label map with values 0 to 4 for {city}")
    return np.array([IGNORE, 0, 1, 2, 3], dtype=np.uint8)[raw]


def _raster(root, city, sensor, shape):
    """Return a CHW view for either interleaved or band-first GeoTIFFs."""
    path = root / "images" / f"{city.capitalize()}_{sensor}.tif"
    try:
        raw = tifffile.memmap(path, mode="r")
    except ValueError:
        raw = tifffile.imread(path)
    channels = 4 if sensor == "s2" else 1
    if raw.ndim == 2:
        raw = raw[None]
    elif raw.shape == (*shape, channels):
        raw = np.moveaxis(raw, -1, 0)
    if raw.shape != (channels, *shape):
        raise ValueError(f"Expected {channels} channels on the {shape} grid for {city}/{sensor}")
    return raw


def _patch(arr, tile):
    return arr[..., tile["y0"]:tile["y1"], tile["x0"]:tile["x1"]]


def _grid(city, shape, labels=None):
    h, w = shape
    for y in range(0, h - SIZE + 1, SIZE):
        for x in range(0, w - SIZE + 1, SIZE):
            count, split = None, "test"
            if labels is not None:
                count = int(np.count_nonzero(labels[y:y + SIZE, x:x + SIZE] != IGNORE))
                if count < SIZE * SIZE // 20:
                    continue
                bucket = ((y // BLOCK) * 1009 + (x // BLOCK) * 9176) % 5
                split = "val" if bucket == 0 else "train"
            yield dict(city=city, y0=y, x0=x, y1=y + SIZE, x1=x + SIZE,
                       split=split, valid_pixels=count)


def _stats(image, labels, train):
    sums = np.zeros(len(image), dtype=np.float64)
    squares = np.zeros_like(sums)
    count = 0
    for tile in train:
        valid = _patch(labels, tile) != IGNORE
        values = _patch(image, tile)[:, valid].astype(np.float64)
        sums += values.sum(axis=1)
        squares += np.square(values).sum(axis=1)
        count += values.shape[1]
    mean = sums / count
    std = np.sqrt(np.maximum(squares / count - mean**2, 1e-12))
    return dict(mean=mean.tolist(), std=std.tolist(), pixels=count)


def _sample(city, labels, train, seed):
    """Sample class-wise ranks in tile order and map them back to local pixels."""
    counts = np.array([np.bincount(_patch(labels, t).ravel(), minlength=4)[:4] for t in train])
    totals = counts.sum(axis=0)
    eligible = int(totals.sum())
    wanted = max(1, round(eligible * RATIO))
    base, remainder = divmod(wanted, len(CLASSES))
    quotas = np.full(len(CLASSES), base)
    quotas[np.argsort(-totals)[:remainder]] += 1
    if np.any(totals == 0) or np.any(quotas > totals):
        raise ValueError(f"Insufficient valid source pixels for class quotas {quotas}")

    # Keep only the sampled ranks in memory, not a city-wide list of positions.
    rng = np.random.default_rng(seed)
    draws = [np.sort(rng.choice(n, size=k, replace=False)) for n, k in zip(totals, quotas)]
    ends = counts.cumsum(axis=0)
    cuts = [np.searchsorted(draw, end) for draw, end in zip(draws, ends.T)]
    selected, offset = [], 0
    digest = hashlib.sha256()
    for i, tile in enumerate(train):
        patch = _patch(labels, tile).ravel()
        indices = []
        for c, draw in enumerate(draws):
            start = cuts[c][i - 1] if i else 0
            ranks = draw[start:cuts[c][i]] - (ends[i, c] - counts[i, c])
            if ranks.size:
                indices.extend(np.flatnonzero(patch == c)[ranks].tolist())
        if indices:
            indices.sort()
            selected.append(dict(tile_id=i, flat_pixels=indices))
            valid_ranks = offset + np.searchsorted(np.flatnonzero(patch != IGNORE), indices)
            digest.update(valid_ranks.astype("<i8").tobytes())
        offset += tile["valid_pixels"]
    if sum(len(entry["flat_pixels"]) for entry in selected) != wanted:
        raise RuntimeError("Sparse label budget mismatch")
    return dict(city=city, ratio=RATIO, seed=seed, source_split="train",
                selected_pixels=wanted, eligible_pixels=eligible, selected_by_tile=selected,
                mask_strategy="equal_class", class_counts=dict(zip(CLASSES, quotas.tolist())),
                mask_sha256=digest.hexdigest())


def make_protocol(root: Path, direction: str, seed: int) -> dict:
    """Build one JSON-serializable 1% protocol from the extracted MSLCC directory.

    Only the target SAR header is needed to lay out the target grid. All sampling
    and normalization use the source training blocks, excluding validation.
    """
    if direction not in CITIES:
        raise ValueError("direction must be b2m or m2b")
    root = Path(root)
    source, target = CITIES[direction]
    labels = _labels(root, source)
    with tifffile.TiffFile(root / "images" / f"{target.capitalize()}_s1.tif") as tif:
        shape = tuple(int(v) for v in tif.series[0].shape)
    if len(shape) == 3 and 1 in (shape[0], shape[-1]):
        shape = shape[1:] if shape[0] == 1 else shape[:-1]
    if len(shape) != 2 or min(shape) < SIZE:
        raise ValueError(f"Expected a single-channel target SAR grid, got {shape}")
    source_tiles = list(_grid(source, labels.shape, labels))
    train = [t for t in source_tiles if t["split"] == "train"]
    if not train or len(train) == len(source_tiles):
        raise ValueError("Both training and validation tiles are required")
    stats = {s: _stats(_raster(root, source, s, labels.shape), labels, train)
             for s in ("s1", "s2")}
    mask = _sample(source, labels, train, int(seed))
    return {
        "source_city": source, "target_city": target, "tile": SIZE, "stride": SIZE,
        "class_names": list(CLASSES), "mask_strategy": "equal_class",
        "audits": {source: {"shape": list(labels.shape)}, target: {"shape": list(shape)}},
        "source_tiles": source_tiles, "target_tiles": list(_grid(target, shape)),
        "normalization": dict(fit_city=source, fit_split="source train tiles only",
                              uses_target_city=False, stats=stats),
        "runs": [dict(seed=int(seed), ratio=RATIO, source_mask=mask)],
    }


class Tiles(Dataset):
    """Read one city. Training targets are sparse, validation and test targets dense."""

    def __init__(self, root: Path, protocol: dict, split: str):
        if split not in ("train", "val", "target"):
            raise ValueError("split must be train, val or target")
        root = Path(root)
        group = "target" if split == "target" else "source"
        self.city = protocol[f"{group}_city"]
        self.labels = _labels(root, self.city)
        shape = tuple(protocol["audits"][self.city]["shape"])
        if shape != self.labels.shape:
            raise ValueError("Label map and protocol grids differ")
        self.optical = _raster(root, self.city, "s2", shape)
        self.sar = _raster(root, self.city, "s1", shape)
        self.stats = protocol["normalization"]["stats"]
        self.tiles = [dict(t, spatial_shape=shape) for t in protocol[f"{group}_tiles"]
                      if split == "target" or t["split"] == split]
        self.positions = None
        if split == "train":
            run, = protocol["runs"]
            selected = run["source_mask"]["selected_by_tile"]
            self.tiles = [self.tiles[row["tile_id"]] for row in selected]
            self.positions = [np.asarray(row["flat_pixels"], dtype=np.int64) for row in selected]

    def __len__(self):
        return len(self.tiles)

    def _normalized(self, image, tile, sensor):
        stats = self.stats[sensor]
        mean = np.asarray(stats["mean"], dtype=np.float32)[:, None, None]
        std = np.asarray(stats["std"], dtype=np.float32)[:, None, None]
        patch = _patch(image, tile).astype(np.float32, copy=False)
        return torch.from_numpy(np.ascontiguousarray((patch - mean) / np.maximum(std, 1e-6)))

    def __getitem__(self, index):
        tile = self.tiles[index]
        labels = _patch(self.labels, tile)
        if self.positions is None:
            target = labels.astype(np.int64)
        else:
            target = np.full(labels.shape, IGNORE, dtype=np.int64)
            pos = self.positions[index]
            target.ravel()[pos] = labels.ravel()[pos]
        return {
            "optical": self._normalized(self.optical, tile, "s2"),
            "sar": self._normalized(self.sar, tile, "s1"),
            "target": torch.from_numpy(target),
            "tile": {"x0": tile["x0"], "y0": tile["y0"]},
        }

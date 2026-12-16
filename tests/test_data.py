"""Exercise the MSLCC protocol on tiny generated TIFFs without downloads."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile
import torch

from sdpnet.data import Tiles, make_protocol


class DataTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.images = self.root / "images"
        self.labels = self.root / "annotations"
        self.images.mkdir()
        self.labels.mkdir()

        # Four validation tiles, two training tiles and an invalid tile.
        raw = np.tile(np.arange(1, 5, dtype=np.uint8), (96, 168))
        raw[0, 0] = 0
        raw[:, 576:] = 0
        tifffile.imwrite(self.labels / "berlin_anno.tif", raw)
        sar = np.full(raw.shape, 1000, dtype=np.uint16)
        sar[:, 384:576] = np.tile([9, 11], 96)
        optical = sar[..., None] + np.arange(4, dtype=np.uint16)
        tifffile.imwrite(self.images / "Berlin_s1.tif", sar)
        tifffile.imwrite(self.images / "Berlin_s2.tif", optical, photometric="rgb")

        # Only the target grid is available during source preparation.
        tifffile.imwrite(self.images / "Munich_s1.tif", np.full((96, 96), 12, dtype=np.uint16))
        self.protocol = json.loads(json.dumps(make_protocol(self.root, "b2m", 123)))

    def test_sparse_sampling_and_block_split(self):
        train = Tiles(self.root, self.protocol, "train")
        val = Tiles(self.root, self.protocol, "val")
        self.assertEqual([t["x0"] for t in train.tiles], [384, 480])
        self.assertEqual([t["x0"] for t in val.tiles], [0, 96, 192, 288])
        self.assertEqual(val[0]["target"][0, :5].tolist(), [255, 1, 2, 3, 0])
        sparse = torch.stack([item["target"] for item in train])
        self.assertEqual(sparse.dtype, torch.long)
        self.assertEqual(torch.bincount(sparse[sparse != 255]).tolist(), [46] * 4)
        self.assertEqual(self.protocol["runs"], make_protocol(self.root, "b2m", 123)["runs"])
        self.assertNotEqual(self.protocol["runs"], make_protocol(self.root, "b2m", 456)["runs"])

    def test_source_only_normalization_and_target_loading(self):
        stats = self.protocol["normalization"]["stats"]
        self.assertEqual(stats["s1"]["pixels"], 2 * 96 * 96)
        self.assertEqual(stats["s2"]["mean"], [10, 11, 12, 13])
        self.assertEqual(stats["s2"]["std"], [1] * 4)
        optical = np.broadcast_to(np.arange(12, 16, dtype=np.uint16)[:, None, None], (4, 96, 96))
        tifffile.imwrite(self.images / "Munich_s2.tif", optical, photometric="minisblack")
        tifffile.imwrite(self.labels / "munich_anno.tif", np.full((96, 96), 4, dtype=np.uint8))
        sample = Tiles(self.root, self.protocol, "target")[0]
        self.assertEqual(sample["optical"].shape, (4, 96, 96))
        self.assertEqual(sample["sar"].shape, (1, 96, 96))
        self.assertTrue((sample["optical"] == 2).all())
        self.assertTrue((sample["sar"] == 2).all())
        self.assertTrue((sample["target"] == 3).all())

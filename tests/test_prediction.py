"""Test the prediction interface without a trained checkpoint."""

import unittest

import numpy as np
import torch

from predict import predict


class StubPredictor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.tensor([0.1, 0.0, -2.0, -2.0]))

    def forward(self, optical, sar):
        self.inputs = optical, sar
        return self.bias[None, :, None, None].expand(1, 4, 96, 96)


class PredictionTests(unittest.TestCase):
    def setUp(self):
        self.model = StubPredictor().eval()
        self.config = {
            "normalization": {"s2": {"mean": [2] * 4, "std": [2] * 4},
                              "s1": {"mean": [6], "std": [2]}},
            "prior_counts": [1, 97, 1, 1],
            "gamma": 0.6,
        }
        self.optical = np.full((4, 96, 96), 4.0)
        self.sar = np.full((1, 96, 96), 10.0)

    def test_mask_after_standardization_and_score_adjustment(self):
        gap = np.zeros((96, 96), dtype=bool)
        gap[:3] = True
        self.optical[:, :3] = np.nan
        result = predict(self.model, self.config, self.optical, self.sar, gap)
        optical, sar = self.model.inputs
        self.assertTrue((optical[:, :, :3] == 0).all())
        self.assertTrue((optical[:, :, 3:] == 1).all())
        self.assertTrue((sar == 2).all())
        self.assertEqual(result.shape, (96, 96))
        self.assertEqual(result.dtype, np.uint8)
        self.assertTrue((result == 1).all())

    def test_reject_invalid_mask_or_missing_sar(self):
        with self.assertRaises(ValueError):
            predict(self.model, self.config, self.optical, self.sar, np.full((96, 96), 2))
        self.sar[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            predict(self.model, self.config, self.optical, self.sar)


if __name__ == "__main__":
    unittest.main()

"""Check metric conventions, geometry, and source-only score selection."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from sdpnet.evaluation import (
    GAMMAS, metrics, optical_gap, score_weights, select_scores, source_folds,
)


class EvaluationTests(unittest.TestCase):
    def test_confusion_matrix_conventions(self):
        result = metrics([[3, 1, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        self.assertAlmostEqual(result["oa"], 80.0)
        self.assertAlmostEqual(result["aa"], 87.5)
        self.assertAlmostEqual(result["miou"], 31.25)
        with self.assertRaises(ValueError):
            metrics(np.zeros((4, 4)))

    def test_gap_is_fixed_by_location(self):
        tile = {"y0": torch.tensor([96, 192]), "x0": torch.tensor([0, 480])}
        optical = torch.ones((2, 4, 96, 96))
        view = optical_gap(optical, tile, "berlin")
        self.assertTrue((view[:, 0].eq(0).sum((1, 2)) == 68**2).all())
        self.assertTrue(torch.equal(view[:, :1].expand_as(view), view))
        other = optical_gap(optical[1:], {k: v[1:] for k, v in tile.items()}, "berlin")
        self.assertTrue(torch.equal(view[1:], other))

    def test_source_counts_and_floor(self):
        w = score_weights([0, 1, 49, 50], 1.0, "cpu")
        torch.testing.assert_close(w.flatten(), torch.tensor([0.015, 0.015, 0.49, 0.50]))
        self.assertTrue((score_weights(None, 0.0, "cpu") == 1).all())
        with self.assertRaises(ValueError):
            score_weights([0] * 4, 0.6, "cpu")

    def test_cross_fitting_omits_the_central_block(self):
        val = SimpleNamespace(
            city="berlin",
            tiles=[dict(x0=x, x1=x+2, y0=0, y1=1, spatial_shape=(1, 1152))
                   for x in (0, 384, 768)],
            labels=np.repeat([[0, 1, 2]], 384, axis=1),
        )
        self.assertEqual(source_folds(val), {"west": [0], "east": [2]})
        seen = []

        def fake_evaluate(model, subset, city, *, counts, gammas):
            seen.append([subset.indices, counts.tolist()])
            return {g: {"masked": {"oa": 50, "aa": 60, "miou": 40},
                        "clean": {"miou": 10 if g == GAMMAS[2] else 5}} for g in gammas}

        with patch("sdpnet.evaluation.evaluate", side_effect=fake_evaluate):
            result = select_scores(None, val)
        self.assertEqual(seen, [[[0], [0, 0, 2, 0]], [[2], [2, 0, 0, 0]]])
        self.assertEqual(result["prior_counts"], [2, 0, 2, 0])
        self.assertEqual(result["gamma"], GAMMAS[2])


if __name__ == "__main__":
    unittest.main()

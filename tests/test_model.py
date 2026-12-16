"""Offline CPU checks using generated tensors and an untrained network."""

import unittest
from unittest.mock import patch

import torch

from sdpnet.model import SDPnet
from sdpnet.perturbations import SensorPerturbation, WarmupMask


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(123)
            cls.model = SDPnet().eval()

    @torch.inference_mode()
    def test_full_resolution_logits(self):
        optical = torch.ones(1, 4, 96, 96)
        sar = torch.ones(1, 1, 96, 96)
        logits = self.model(optical, sar)
        self.assertEqual(logits.shape, (1, 4, 96, 96))
        self.assertTrue(torch.isfinite(logits).all())
        self.assertEqual(sum(p.numel() for p in self.model.parameters()), 27_355_972)

    def test_invalid_inputs(self):
        optical = torch.ones(2, 4, 32, 32)
        sar = torch.ones(2, 1, 32, 32)
        for x, y in [
            (optical[0], sar),
            (optical[:, :3], sar),
            (optical, sar.expand(-1, 2, -1, -1)),
            (optical, sar[:1]),
            (optical, sar[:, :, :-1]),
        ]:
            with self.subTest(optical=x.shape, sar=y.shape), self.assertRaises(ValueError):
                self.model(x, y)


class PerturbationTests(unittest.TestCase):
    def setUp(self):
        self.optical = torch.ones(24, 4, 32, 32, requires_grad=True)
        self.sar = torch.ones(24, 1, 32, 32, requires_grad=True)
        self.augment = SensorPerturbation()

    def test_warmup_preserves_random_state(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(456)
            state = torch.get_rng_state()
            outputs = WarmupMask()(self.optical, self.sar)
            self.assertTrue(torch.equal(torch.get_rng_state(), state))
        for masked in outputs:
            self.assertTrue(((masked == 0) | (masked == 1)).all())
            self.assertTrue((masked == 0).any())
            self.assertTrue((masked == 1).any())

    def test_reproducibility_and_gradients(self):
        inputs = (self.optical, self.sar)
        first = self.augment(*inputs, torch.Generator().manual_seed(123))
        second = self.augment(*inputs, torch.Generator().manual_seed(123))
        for x, a, b in zip(inputs, first, second):
            self.assertEqual(a.shape, x.shape)
            self.assertTrue(torch.isfinite(a).all())
            self.assertTrue(torch.equal(a, b))
            self.assertTrue((x == 1).all())
        sum(x.square().mean() for x in first).backward()
        for x in (*inputs, self.augment.area_logits):
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertTrue((x.grad != 0).any())

    def test_binary_masks_and_reversed_area_gradient(self):
        # With constant inputs, a larger gap decreases the visible sum. Only
        # reversal on the mask path makes its area gradient positive.
        with patch.object(self.augment, "_radiometry", lambda image, *args: image):
            optical, sar = self.augment(self.optical, self.sar, torch.Generator().manual_seed(789))
        for masked in (optical, sar):
            self.assertTrue(((masked == 0) | (masked == 1)).all())
            self.assertTrue((masked == 0).any())
        self.assertTrue(torch.equal(optical, optical[:, :1].expand_as(optical)))
        (optical.sum() + sar.sum()).backward()
        self.assertTrue((self.augment.area_logits.grad > 0).all())

    def test_penalty_gradient_points_away_from_zero(self):
        self.assertEqual(self.augment.penalty().item(), 0.0)
        z = self.augment.area_logits
        with torch.no_grad():
            z.copy_(torch.tensor([-0.5, 0.8]))
        self.augment.penalty().backward()
        p = z.detach().sigmoid()
        torch.testing.assert_close(z.grad, (p - 0.5) * p * (1 - p))
        self.assertTrue((z.grad * z > 0).all())


if __name__ == "__main__":
    unittest.main()

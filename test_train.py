"""CPU-only checks on synthetic complex arrays, independent of the RF files."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from train import CardiacCNN, amu, fit, split_data


class TestTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_complex_maxout(self):
        # 3+4j beats 4+0j. In group two the first tied value wins.
        r = torch.tensor([4., 3., 1., 1., -8., 8., 0., 1.]).reshape(1, 8, 1, 1)
        i = torch.tensor([0., 4., 1., 1., 0., 0., 7., 0.]).reshape(1, 8, 1, 1)
        real, imag = amu(r, i)
        self.assertEqual(real.flatten().tolist(), [3., -8.])
        self.assertEqual(imag.flatten().tolist(), [4., 0.])

    def test_architectures(self):
        for name, count in [("paper", 962056), ("released", 972296)]:
            model = CardiacCNN(name)
            self.assertEqual(sum(p.numel() for p in model.parameters()), count)
            out = model(torch.randn(2, 3, 10, 7, dtype=torch.complex64))
            self.assertEqual(out.shape, (2, 10, 7))
            self.assertEqual(out.dtype, torch.complex64)
            out.abs().square().mean().backward()
            for param in model.parameters():
                self.assertTrue(torch.isfinite(param.grad).all())

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        rng = np.random.default_rng(99)
        for index, split in enumerate(("train", "val", "test")):
            case = self.root / split / f"case{index}"
            case.mkdir(parents=True)
            for j in range(2 if split == "train" else 1):
                x = rng.normal(size=(3, 9, 7, 2)).astype("f4").view("c8")[..., 0]
                np.savez(case / f"{j}.npz", x=x, y=x.mean(axis=0))

    def test_case_leakage(self):
        (self.root / "val/case1").rename(self.root / "val/case0")
        with self.assertRaisesRegex(ValueError, "multiple splits"):
            split_data(self.root)

    def test_fit_and_reload(self):
        folder = self.root / "out"
        report = fit(self.root, folder, epochs=1, seed=7)
        self.assertEqual(report, json.loads((folder / "training.json").read_text()))
        checkpoint = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
        torch.manual_seed(7)
        model = CardiacCNN(checkpoint["architecture"])
        initial = model.layer1.conv_r.weight.detach().clone()
        model.load_state_dict(checkpoint["state_dict"])
        self.assertFalse(torch.equal(initial, model.layer1.conv_r.weight))
        x, y = split_data(self.root)[0]["test"][0]
        with torch.no_grad():
            error = model(x[None])[0] - y
            mse = (error.real.square() + error.imag.square()).mean().item()
        self.assertAlmostEqual(mse, report["test_mse"])

    def test_plateau_schedule(self):
        # First validation is the minimum, followed by exactly 20 ties.
        with patch("train.epoch_loss", return_value=1.0), patch("builtins.print"):
            report = fit(self.root, self.root / "plateau", epochs=25)
        history = report["history"]
        self.assertEqual(len(history), 21)
        self.assertEqual(report["best_epoch"], 1)
        self.assertEqual(history[10]["lr"], 1e-4)
        self.assertEqual(history[11]["lr"], 5e-5)


if __name__ == "__main__":
    unittest.main()

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from dovis_lm.profiles import PROFILES, Profile


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "requires CPU PyTorch")
class TorchTests(unittest.TestCase):
    def test_model_is_causal_and_has_the_expected_parameter_count(self):
        import torch
        from dovis_lm.model import Decoder

        profile = Profile(2, 16, 2, 24, vocabulary=32)
        decoder = Decoder(profile, context=6)
        self.assertEqual(sum(weight.numel() for weight in decoder.parameters()), profile.parameters)
        self.assertEqual(sum(weight.numel() for weight in Decoder(PROFILES["10m"]).parameters()), 10130688)
        tokens = torch.tensor([[1, 2, 3, 4]])
        alternate = torch.tensor([[1, 2, 8, 9]])
        output = decoder(tokens)
        self.assertEqual(output.shape, (1, 4, 32))
        torch.testing.assert_close(output[:, :2], decoder(alternate)[:, :2])
        with self.assertRaisesRegex(ValueError, "configured context"):
            decoder(torch.zeros((1, 7), dtype=torch.long))

    def test_tiny_synthetic_step_reports_updates_and_preserves_existing_output(self):
        from dovis_lm.benchmark import run

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "report.json"
            options = dict(output=output, device="cpu", allocated_gpu=False, context=4, batch=1,
                           accumulate=2, warmup=1, steps=2, precision="fp32", seed=17)
            report = run(Profile(1, 16, 2, 24, vocabulary=32), **options)
            self.assertEqual(report["status"], "completed")
            self.assertEqual(report["measured_tokens"], 16)
            self.assertEqual(report["optimizer_updates"], 2)
            self.assertGreater(report["tokens_per_second"], 0)
            self.assertEqual(json.loads(output.read_bytes()), report)
            with self.assertRaises(FileExistsError):
                run(Profile(1, 16, 2, 24, vocabulary=32), **options)
            self.assertEqual(json.loads(output.read_bytes()), report)

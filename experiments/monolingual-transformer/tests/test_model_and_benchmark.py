import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from dovis_lm.benchmark import PHASES, TrainingFailure, _phase, _record_update
from dovis_lm.profiles import PROFILES, Profile


class BenchmarkHealthTests(unittest.TestCase):
    def test_cuda_peaks_keep_all_phases_and_survive_failure(self):
        cuda = Mock()
        runtime = SimpleNamespace(device=SimpleNamespace(type="cuda"), torch=SimpleNamespace(cuda=cuda),
                                  synchronize=Mock())
        report = {"gpu_memory": dict.fromkeys((*PHASES, "whole_run"))}
        cuda.max_memory_allocated.side_effect = [115, 450, 200]
        cuda.max_memory_reserved.side_effect = [500, 470, 300]
        with _phase(runtime, report, "initialization"):
            pass
        with _phase(runtime, report, "warmup"):
            pass
        with self.assertRaises(TrainingFailure), _phase(runtime, report, "measurement"):
            raise TrainingFailure("test_error", "example")
        self.assertEqual(runtime.synchronize.call_count, 3)
        self.assertEqual(cuda.reset_peak_memory_stats.call_count, 3)
        self.assertEqual(report["gpu_memory"], {
            "initialization": {"peak_allocated_bytes": 115, "peak_reserved_bytes": 500},
            "warmup": {"peak_allocated_bytes": 450, "peak_reserved_bytes": 470},
            "measurement": {"peak_allocated_bytes": 200, "peak_reserved_bytes": 300},
            "whole_run": {"peak_allocated_bytes": 450, "peak_reserved_bytes": 500},
        })

    def test_recoverable_overflow_resets_on_update_and_unexplained_skips_fail(self):
        progress = {"optimizer_updates": 0, "fp16_overflow_skips": 0}
        streak = _record_update(progress, 0, False, 65536, 32768, overflow_limit=2)
        self.assertEqual(streak, 1)
        streak = _record_update(progress, streak, True, 32768, 32768, overflow_limit=2)
        self.assertEqual(streak, 0)
        self.assertEqual(progress, {"optimizer_updates": 1, "fp16_overflow_skips": 1})
        with self.assertRaises(TrainingFailure) as repeated:
            _record_update(progress, 1, False, 32768, 16384, overflow_limit=2)
        self.assertEqual(repeated.exception.details["reason"], "repeated_fp16_overflow")
        with self.assertRaises(TrainingFailure) as unexpected:
            _record_update(progress, 0, False, 32768, 32768, overflow_limit=2)
        self.assertEqual(unexpected.exception.details["reason"], "unexpected_optimizer_skip")
        self.assertEqual(progress["fp16_overflow_skips"], 2)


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
            self.assertEqual(report["measured_tokens_with_updates"], 16)
            self.assertIsNone(report["gpu_memory"])
            self.assertGreater(report["tokens_per_second"], 0)
            self.assertEqual(json.loads(output.read_bytes()), report)
            with self.assertRaises(FileExistsError):
                run(Profile(1, 16, 2, 24, vocabulary=32), **options)
            self.assertEqual(json.loads(output.read_bytes()), report)

    def test_bad_loss_stops_before_backward_and_publishes_failure(self):
        import torch
        from dovis_lm.benchmark import run

        for loss, reason in ((float("nan"), "nonfinite_loss"), (100.0, "loss_above_limit")):
            with self.subTest(reason=reason), tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "report.json"
                suspicious_loss = torch.tensor(loss, requires_grad=True)
                backward = Mock()
                suspicious_loss.register_hook(backward)
                with patch("torch.nn.functional.cross_entropy", return_value=suspicious_loss) as cross_entropy:
                    with self.assertRaises(TrainingFailure):
                        run(Profile(1, 16, 2, 24, vocabulary=32), output=output, device="cpu",
                            allocated_gpu=False, context=4, batch=1, accumulate=2, warmup=2,
                            steps=2, precision="fp32", seed=17)
                cross_entropy.assert_called_once()
                backward.assert_not_called()
                report = json.loads(output.read_bytes(), parse_constant=self.fail)
                self.assertEqual((report["status"], report["phase"]), ("failed", "warmup"))
                self.assertEqual(report["failure"]["reason"], reason)
                self.assertEqual(report["failure"]["micro_batch"], 1)
                self.assertEqual(report["training_progress"]["warmup"]["optimizer_updates"], 0)
                self.assertNotIn("measurement", report["training_progress"])

    def test_real_grad_scaler_backoff_then_successful_update(self):
        import torch

        weight = torch.nn.Parameter(torch.tensor(1.0))
        optimizer = torch.optim.AdamW([weight])
        scaler = torch.amp.GradScaler("cpu", init_scale=32.0)
        updates = Mock()
        optimizer.register_step_post_hook(updates)
        progress = {"optimizer_updates": 0, "fp16_overflow_skips": 0}
        streak = 0
        for overflow in (True, False):
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(weight.square()).backward()
            if overflow:
                weight.grad.fill_(float("inf"))
            before = scaler.get_scale()
            previous_updates = updates.call_count
            scaler.step(optimizer)
            scaler.update()
            streak = _record_update(progress, streak, updates.call_count > previous_updates,
                                    before, scaler.get_scale(), overflow_limit=8)
        self.assertEqual(progress, {"optimizer_updates": 1, "fp16_overflow_skips": 1})
        self.assertEqual(streak, 0)

import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from endpoint_batch.batch import Options, plan, run_batch
from endpoint_batch.config import Settings, load_env
from endpoint_batch.experiment import smoke
from test_client import ROOT


class FirstPilotTests(unittest.TestCase):
    def test_real_and_mock_protocols_match_the_prepared_single_unit_budget(self):
        preparation = json.loads((ROOT / "configs/pilot.ko-ja.preparation.json").read_text())
        with patch.dict(os.environ, {}, clear=True):
            load_env(ROOT / ".env.example")
            real = Settings.load(ROOT / "configs/pilot.ko-ja.example.json")
            mock = Settings.load(ROOT / "configs/pilot.ko-ja.mock.json")
            for name in ("experiment", "routes", "batch"):
                self.assertEqual(real.to_dict()[name], mock.to_dict()[name])
        options = Options.load(mock)
        planned = plan(mock)
        self.assertEqual(len(planned["tasks"]), 1)
        self.assertEqual(planned["tasks"][0]["languages"], ["ko", "ja"])
        self.assertEqual(planned["tasks"][0]["seed"], 7)
        self.assertEqual(options.repeats, 1)
        self.assertEqual(options.max_concurrency, 1)
        self.assertEqual(mock.experiment.request_upper_bound(), 36)
        self.assertEqual(mock.experiment.max_requests, mock.experiment.request_upper_bound())
        self.assertEqual(preparation["smoke_plus_all_attempts_request_upper_bound"],
                         4 + mock.experiment.request_upper_bound() * options.max_attempts)
        self.assertEqual(preparation["per_attempt_wall_timeout_seconds"], options.unit_timeout_seconds)
        self.assertFalse(preparation["actual_model_executed"])
        self.assertFalse(preparation["gpu_compatibility_verified"])
        self.assertTrue(all(v is None for v in preparation["unresolved"].values()))
        for filename, expected in preparation["config_sha256"].items():
            self.assertEqual(hashlib.sha256((ROOT / "configs" / filename).read_bytes()).hexdigest(), expected)

    @unittest.skipUnless(os.name == "posix", "POSIX pilot batch")
    def test_mock_smoke_and_single_pilot_complete_and_skip_without_extra_attempts(self):
        settings = Settings.load(ROOT / "configs/pilot.ko-ja.mock.json")
        with tempfile.TemporaryDirectory() as temp:
            smoke_path = smoke(settings, Path(temp) / "smoke")
            smoke_report = json.loads((smoke_path / "smoke.json").read_text())
            self.assertEqual(smoke_report["requests"], 4)
            self.assertFalse(smoke_report["gpu_compatibility_verified"])
            directory = Path(temp) / "pilot"
            result, interrupted = run_batch(settings, directory)
            self.assertFalse(interrupted)
            self.assertTrue(result["all_completed"])
            self.assertEqual(result["counts"]["completed"], 1)
            self.assertEqual(len(result["units"][0]["history"]), 1)
            summary_path = next(directory.rglob("summary.json"))
            before = summary_path.read_bytes()
            summary = json.loads(before)
            self.assertEqual(summary["transport"]["requests"], 36)
            self.assertEqual(summary["exchanges_completed"], 2)
            self.assertEqual(summary["context"]["repeat"], 0)
            self.assertEqual(summary["context"]["languages"], ["ko", "ja"])
            points = json.loads((summary_path.parent / "evaluations.json").read_text())
            self.assertEqual(len(points), 6)
            self.assertTrue(all(p["n"] == 4 for p in points))
            requests = [json.loads(line) for line in (summary_path.parent / "events.jsonl").read_text().splitlines()
                        if json.loads(line)["type"] == "model_request"]
            self.assertTrue(all(r["backend"] == "mock" for r in requests))
            again, _ = run_batch(settings, directory)
            self.assertTrue(again["all_completed"])
            self.assertEqual(summary_path.read_bytes(), before)
            self.assertEqual(len(again["units"][0]["history"]), 1)


if __name__ == "__main__":
    unittest.main()

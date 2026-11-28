import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from endpoint_batch.config import Settings, load_env
from endpoint_batch.preflight import doctor
from test_client import ROOT


class OperationsTests(unittest.TestCase):
    def test_all_documented_configurations_validate_without_contacting_a_server(self):
        with patch.dict(os.environ, {}, clear=True):
            load_env(ROOT / ".env.example")
            for name in ("mock.json", "batch.mock.json", "endpoint.example.json", "batch.endpoint.example.json",
                         "separate-evaluator.example.json"):
                with self.subTest(config=name):
                    settings = Settings.load(ROOT / "configs" / name)
                    self.assertLessEqual(settings.experiment.request_upper_bound(), settings.experiment.max_requests)
            self.assertTrue(Settings.load(ROOT / "configs/separate-evaluator.example.json").external_evaluator)

    @unittest.skipUnless(os.name == "posix", "POSIX file locking probe")
    def test_doctor_checks_the_filesystem_but_makes_no_gpu_or_network_claim(self):
        with tempfile.TemporaryDirectory() as temp:
            report = doctor(temp)
            self.assertEqual(report["same_host_process_lock_exclusion"], "passed")
            self.assertEqual(report["atomic_rename_and_fsync"], "passed")
            self.assertEqual(report["cross_host_file_locking"], "not_verified")
            self.assertFalse(report["gpu_compatibility_verified"])
            self.assertFalse(report["model_server_contacted"])
            self.assertEqual(list(Path(temp).iterdir()), [])

    @unittest.skipUnless(os.name == "posix", "POSIX batch CLI")
    def test_documented_cli_smoke_partial_resume_and_skip_completed(self):
        def run(*args):
            return subprocess.run([sys.executable, "-m", "endpoint_batch", *map(str, args)],
                                  cwd=ROOT, capture_output=True, text=True, timeout=30)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            smoke = run("smoke", "configs/mock.json", "--output", root / "smoke")
            self.assertEqual(smoke.returncode, 0, smoke.stderr)
            report = json.loads((Path(json.loads(smoke.stdout)["path"]) / "smoke.json").read_text())
            self.assertEqual(report["requests"], 4)
            partial = run("batch", "configs/batch.mock.json", "--directory", root / "batch", "--limit", "1")
            self.assertEqual(partial.returncode, 2, partial.stderr)
            self.assertEqual(json.loads(partial.stdout)["counts"]["completed"], 1)
            resumed = run("batch", "configs/batch.mock.json", "--directory", root / "batch")
            self.assertEqual(resumed.returncode, 0, resumed.stderr)
            self.assertEqual(json.loads(resumed.stdout)["counts"]["completed"], 6)
            again = run("batch", "configs/batch.mock.json", "--directory", root / "batch")
            self.assertEqual(again.returncode, 0, again.stderr)
            self.assertTrue(all(len(u["history"]) == 1 for u in json.loads(again.stdout)["units"]))
            status = run("status", "--directory", root / "batch")
            self.assertEqual(status.returncode, 0, status.stderr)
            self.assertTrue(json.loads(status.stdout)["all_completed"])


if __name__ == "__main__":
    unittest.main()

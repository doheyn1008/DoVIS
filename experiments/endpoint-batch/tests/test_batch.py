import copy
from dataclasses import replace
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import endpoint_batch
from endpoint_batch.batch import Options, plan, run_batch, status
from endpoint_batch.config import Settings
from endpoint_batch.coordination import FileLock

from test_client import ROOT, FixtureServer, http_settings, mock_settings


def batch_settings(repeats=2, **options):
    raw = mock_settings().to_dict()
    raw["experiment"].update(max_exchanges=1, eval_every=1)
    raw["batch"] = {"languages": ["ko", "ja"], "repeats": repeats,
                    "retry_delay_seconds": 0, **options}
    return Settings.from_dict(raw)


def cli(config, directory, *extra):
    return [sys.executable, "-m", "endpoint_batch", "batch", str(config), "--directory", str(directory), *extra]


def wait_until(predicate, seconds=10):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(.02)
    raise AssertionError("Timed out waiting for fixture state")


@unittest.skipUnless(os.name == "posix", "Batch coordination requires POSIX flock")
class BatchTests(unittest.TestCase):
    def test_setup_interruption_has_a_durable_attempt_and_resumes_without_collision(self):
        import endpoint_batch.batch as batch_module
        for boundary in ("mkdir", "spec_write"):
            with self.subTest(boundary=boundary), tempfile.TemporaryDirectory() as temp:
                settings = batch_settings(1)
                original_mkdir = Path.mkdir
                original_write = batch_module.atomic_json
                def make(path, *args, **kwargs):
                    if boundary == "mkdir" and path.name == "attempt-0001":
                        raise OSError("injected setup interruption")
                    return original_mkdir(path, *args, **kwargs)
                def write(path, value):
                    if boundary == "spec_write" and path.name == "spec.json":
                        raise OSError("injected setup interruption")
                    return original_write(path, value)
                with patch.object(Path, "mkdir", make), patch.object(batch_module, "atomic_json", write):
                    with self.assertRaisesRegex(OSError, "injected setup interruption"):
                        run_batch(settings, temp)
                partial = status(temp)["units"][0]
                self.assertEqual(partial["status"], "running")
                self.assertEqual(len(partial["history"]), 1)
                resumed, _ = run_batch(settings, temp)
                self.assertTrue(resumed["all_completed"])
                self.assertEqual([h["status"] for h in resumed["units"][0]["history"]], ["interrupted", "completed"])

    def test_unit_limit_resume_and_completed_results_are_unchanged(self):
        settings = batch_settings(2)
        with tempfile.TemporaryDirectory() as temp:
            first, _ = run_batch(settings, temp, limit=1)
            self.assertEqual(first["counts"]["completed"], 1)
            self.assertEqual(first["counts"]["pending"], 1)
            before = {str(p): p.read_bytes() for p in Path(temp).rglob("summary.json")}
            final, _ = run_batch(settings, temp)
            self.assertTrue(final["all_completed"])
            for path, content in before.items():
                self.assertEqual(Path(path).read_bytes(), content)
            again, _ = run_batch(settings, temp)
            self.assertTrue(again["all_completed"])
            self.assertTrue(all(len(u["history"]) == 1 for u in again["units"]))

    def test_timeout_attempts_are_bounded_and_never_become_completion(self):
        raw = batch_settings(1).to_dict()
        raw["endpoints"]["fixture"]["mock_error"] = "timeout"
        settings = Settings.from_dict(raw)
        with tempfile.TemporaryDirectory() as temp:
            result, _ = run_batch(settings, temp)
            unit = result["units"][0]
            self.assertEqual(unit["status"], "timed_out")
            self.assertEqual(len(unit["history"]), 2)
            self.assertFalse(result["all_completed"])
            self.assertEqual(len(list(Path(temp).rglob("summary.json"))), 2)
            again, _ = run_batch(settings, temp)
            self.assertEqual(len(again["units"][0]["history"]), 2)

    def test_permanent_failure_is_not_retried_and_wall_timeout_is_separate(self):
        raw = batch_settings(1).to_dict()
        raw["endpoints"]["fixture"]["mock_error"] = "invalid"
        with tempfile.TemporaryDirectory() as temp:
            result, _ = run_batch(Settings.from_dict(raw), temp)
            self.assertEqual(result["units"][0]["status"], "failed")
            self.assertEqual(len(result["units"][0]["history"]), 1)
        with tempfile.TemporaryDirectory() as temp:
            result, _ = run_batch(batch_settings(1, unit_timeout_seconds=.05, max_attempts=1), temp)
            entry = result["units"][0]["history"][0]
            self.assertEqual(entry["status"], "timed_out")
            self.assertEqual(entry["error_kind"], "timed_out")

    def test_completed_summary_tampering_and_config_changes_fail_closed(self):
        settings = batch_settings(1)
        with tempfile.TemporaryDirectory() as temp:
            run_batch(settings, temp)
            with self.assertRaisesRegex(ValueError, "configuration/source changed"):
                run_batch(batch_settings(1, max_concurrency=2), temp)
            summary = next(Path(temp).rglob("summary.json"))
            summary.write_bytes(summary.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "Completed result changed"):
                run_batch(settings, temp)

    def test_multiple_processes_share_one_plan_without_duplicate_attempts(self):
        settings = batch_settings(3, max_concurrency=2)
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp) / "batch"
            config = Path(temp) / "config.json"
            config.write_text(json.dumps(settings.to_dict()))
            processes = [subprocess.Popen(cli(config, directory), cwd=ROOT,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for _ in range(2)]
            try:
                outputs = [p.communicate(timeout=20) for p in processes]
                self.assertTrue(all(p.returncode in (0, 2) for p in processes), outputs)
            finally:
                for process in processes:
                    if process.poll() is None:
                        process.kill()
                        process.wait()
            final, _ = run_batch(settings, directory)
            self.assertTrue(final["all_completed"])
            self.assertEqual(len(final["units"]), 3)
            self.assertTrue(all(len(u["history"]) == 1 for u in final["units"]))
            self.assertEqual(len(list(directory.rglob("outcome.json"))), 3)

    def test_transient_service_failure_retries_as_a_new_preserved_attempt(self):
        fixture = FixtureServer()
        self.addCleanup(fixture.close)
        original = fixture.server.RequestHandlerClass.do_POST
        counter = [0]
        def handle(request):
            counter[0] += 1
            fixture.status = 503 if counter[0] == 1 else 200
            original(request)
        fixture.server.RequestHandlerClass.do_POST = handle
        raw = http_settings(fixture).to_dict()
        raw["experiment"].update(max_exchanges=1, eval_every=1)
        raw["batch"] = {"retry_delay_seconds": 0}
        with tempfile.TemporaryDirectory() as temp:
            result, _ = run_batch(Settings.from_dict(raw), temp)
            unit = result["units"][0]
            self.assertTrue(result["all_completed"])
            self.assertEqual([a["status"] for a in unit["history"]], ["failed", "completed"])
            self.assertEqual(unit["history"][0]["error_kind"], "http_503")
            self.assertEqual(len(fixture.requests), 1 + Settings.from_dict(raw).experiment.request_upper_bound())

    def test_parent_sigkill_keeps_global_slot_and_adopts_worker_success(self):
        fixture = FixtureServer()
        self.addCleanup(fixture.close)
        original = fixture.server.RequestHandlerClass.do_POST
        entered, release = threading.Event(), threading.Event()
        def handle(request):
            entered.set()
            release.wait(10)
            original(request)
        fixture.server.RequestHandlerClass.do_POST = handle
        fixture.server.handle_error = lambda *args: None
        raw = http_settings(fixture).to_dict()
        raw["experiment"].update(max_exchanges=1, eval_every=1)
        raw["batch"] = {"repeats": 2, "max_concurrency": 1, "retry_delay_seconds": 0}
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp) / "batch"
            config = Path(temp) / "config.json"
            config.write_text(json.dumps(raw))
            parent = subprocess.Popen(cli(config, directory, "--limit", "1"), cwd=ROOT,
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                self.assertTrue(entered.wait(10))
                parent.kill()
                parent.wait(timeout=5)
                blocked = subprocess.run(cli(config, directory, "--limit", "1"), cwd=ROOT,
                    capture_output=True, text=True, timeout=5)
                self.assertEqual(blocked.returncode, 2, blocked.stderr)
                self.assertEqual(json.loads(blocked.stdout)["counts"]["running"], 1)
                self.assertEqual(json.loads(blocked.stdout)["counts"]["pending"], 1)
            finally:
                release.set()
                if parent.poll() is None:
                    parent.kill()
                    parent.wait()
            wait_until(lambda: bool(list(directory.rglob("outcome.json"))))
            # Wait until the inherited kernel locks, not merely the result file,
            # are released; then adopt success without rerunning the first unit.
            first_unit = next((directory / "units").iterdir())
            def unlocked():
                with FileLock(first_unit / ".unit.lock") as lock:
                    return lock.held
            wait_until(unlocked)
            count = len(fixture.requests)
            adopted = subprocess.run(cli(config, directory, "--limit", "1"), cwd=ROOT,
                capture_output=True, text=True, timeout=10)
            self.assertEqual(adopted.returncode, 2, adopted.stderr)
            self.assertEqual(json.loads(adopted.stdout)["counts"]["completed"], 1)
            self.assertEqual(len(fixture.requests), count)
            final, _ = run_batch(Settings.from_dict(raw), directory)
            self.assertTrue(final["all_completed"])
            self.assertTrue(all(len(u["history"]) == 1 for u in final["units"]))

    def test_sigterm_preserves_complete_unit_and_resumes_only_interrupted_unit(self):
        fixture = FixtureServer()
        self.addCleanup(fixture.close)
        raw = http_settings(fixture).to_dict()
        raw["experiment"].update(max_exchanges=1, eval_every=1)
        raw["batch"] = {"repeats": 2, "retry_delay_seconds": 0}
        settings = Settings.from_dict(raw)
        original = fixture.server.RequestHandlerClass.do_POST
        entered, release = threading.Event(), threading.Event()
        count = [0]
        def handle(request):
            count[0] += 1
            if count[0] == settings.experiment.request_upper_bound() + 1:
                entered.set()
                release.wait(10)
            original(request)
        fixture.server.RequestHandlerClass.do_POST = handle
        fixture.server.handle_error = lambda *args: None
        with tempfile.TemporaryDirectory() as temp:
            config, directory = Path(temp) / "config.json", Path(temp) / "batch"
            config.write_text(json.dumps(raw))
            parent = subprocess.Popen(cli(config, directory), cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                self.assertTrue(entered.wait(10))
                completed_summary = next(p for p in directory.rglob("summary.json")
                                         if json.loads(p.read_text())["status"] == "completed")
                before = completed_summary.read_bytes()
                parent.terminate()
                out, err = parent.communicate(timeout=10)
                self.assertEqual(parent.returncode, 130, err)
                self.assertEqual(json.loads(out)["counts"]["completed"], 1)
                self.assertEqual(json.loads(out)["counts"]["interrupted"], 1)
            finally:
                release.set()
                if parent.poll() is None:
                    parent.kill()
                    parent.wait()
            final, _ = run_batch(settings, directory)
            self.assertTrue(final["all_completed"])
            self.assertEqual(completed_summary.read_bytes(), before)
            self.assertEqual(sorted(len(u["history"]) for u in final["units"]), [1, 2])

    def test_orphan_worker_keeps_its_own_wall_deadline(self):
        fixture = FixtureServer()
        self.addCleanup(fixture.close)
        original = fixture.server.RequestHandlerClass.do_POST
        entered, release = threading.Event(), threading.Event()
        def handle(request):
            entered.set()
            release.wait(10)
            original(request)
        fixture.server.RequestHandlerClass.do_POST = handle
        fixture.server.handle_error = lambda *args: None
        raw = http_settings(fixture).to_dict()
        raw["batch"] = {"unit_timeout_seconds": 3, "max_attempts": 1, "retry_delay_seconds": 0}
        with tempfile.TemporaryDirectory() as temp:
            config, directory = Path(temp) / "config.json", Path(temp) / "batch"
            config.write_text(json.dumps(raw))
            parent = subprocess.Popen(cli(config, directory), cwd=ROOT,
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                self.assertTrue(entered.wait(10))
                parent.kill()
                parent.wait(timeout=5)
                wait_until(lambda: bool(list(directory.rglob("outcome.json"))), seconds=8)
                unit_directory = next((directory / "units").iterdir())
                def unlocked():
                    with FileLock(unit_directory / ".unit.lock") as lock:
                        return lock.held
                wait_until(unlocked)
                final, _ = run_batch(Settings.from_dict(raw), directory)
                self.assertEqual(final["counts"]["timed_out"], 1)
                self.assertEqual(len(final["units"][0]["history"]), 1)
                self.assertEqual(final["units"][0]["history"][0]["error_kind"], "timeout")
            finally:
                release.set()
                if parent.poll() is None:
                    parent.kill()
                    parent.wait()


class PlanningTests(unittest.TestCase):
    def test_language_pair_repeat_ids_are_stable_and_unique(self):
        raw = batch_settings(2).to_dict()
        raw["batch"]["languages"] = ["ko", "ja", "en"]
        settings = Settings.from_dict(raw)
        first = plan(settings)
        self.assertEqual(first, plan(settings))
        self.assertEqual(len(first["tasks"]), 6)
        self.assertEqual(len({u["task_id"] for u in first["tasks"]}), 6)
        self.assertTrue(all(len(u["task_id"]) == 64 for u in first["tasks"]))
        self.assertEqual(Options.load(settings).max_concurrency, 1)
        for override in ({"max_concurrency": True}, {"max_attempts": 9}, {"seeds": [7, 7]}, {"languages": ["ko", "ko"]}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                Options.load(replace(settings, batch={**settings.batch, **override}))


if __name__ == "__main__":
    unittest.main()

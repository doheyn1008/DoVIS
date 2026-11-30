import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from contextlib import contextmanager, redirect_stderr
from io import StringIO
from unittest.mock import Mock, patch

from device_lab import LAB
from device_lab.backend import bind
from device_lab.runtime import Runtime, validate_device, write_report


def setUpModule():
    # CPU fixtures and CUDA integration share this unittest process. Install
    # the deterministic workspace before any fixture can initialize CUDA.
    if os.environ.get("DOVIS_TEST_CUDA") == "1":
        workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        setting = patch.dict(os.environ, {"CUBLAS_WORKSPACE_CONFIG": workspace})
        setting.start()
        unittest.addModuleCleanup(setting.stop)


class PolicyTests(unittest.TestCase):
    def test_explicit_cpu_default_and_allocation_local_cuda(self):
        self.assertEqual(Runtime().requested, "cpu")
        for value in ("cuda", "cuda:0", "cuda:1"):
            self.assertEqual(validate_device(value, True, {"CUDA_VISIBLE_DEVICES": "GPU-uuid"}), value)
        for value in ("auto", "mps", "cuda:-1", "cuda:0,1", "CPU", None):
            with self.assertRaises(ValueError):
                validate_device(value)

    def test_reject_cuda_before_any_torch_import(self):
        with patch("device_lab.runtime.importlib.import_module") as importing:
            for acknowledge, env in ((False, {"CUDA_VISIBLE_DEVICES": "0"}), (True, {}),
                                     (True, {"CUDA_VISIBLE_DEVICES": "-1"})):
                with patch.dict(os.environ, env, clear=True), self.assertRaises(ValueError):
                    Runtime("cuda", allocated_gpu=acknowledge)
            importing.assert_not_called()

    def test_private_binding_leaves_original_globals_unchanged(self):
        def original(*, scale=2):
            return len([1]) * scale
        replacement = bind(original, len=lambda _: 7)
        self.assertEqual(replacement(), 14)
        self.assertEqual(original(), 2)
        self.assertIs(original.__code__, replacement.__code__)

    def test_late_cuda_workspace_configuration_is_rejected(self):
        torch = Mock()
        torch.cuda.is_initialized.return_value = True
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}, clear=True), \
             patch("device_lab.runtime.importlib.import_module", return_value=torch):
            with self.assertRaisesRegex(ValueError, "fresh process"):
                Runtime("cuda", allocated_gpu=True).configure()
            self.assertNotIn("CUBLAS_WORKSPACE_CONFIG", os.environ)
            torch.cuda.is_available.assert_not_called()

    def test_all_42_frozen_sources_are_unchanged(self):
        manifest = LAB.parent / "h1-acquisition/configs/frozen-core-source-sha256.json"
        expected = json.loads(manifest.read_text())["files"]
        actual = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (LAB / "mutual_lab").glob("*.py")}
        self.assertEqual(len(actual), 42)
        self.assertEqual(actual, expected)

    def fake_runtime(self):
        runtime = Runtime()
        runtime.device = SimpleNamespace(type="cuda")
        runtime.torch = Mock()
        runtime.torch.cuda.max_memory_allocated.return_value = 123
        runtime.torch.cuda.max_memory_reserved.return_value = 456
        runtime.describe = Mock(return_value={"selected_device": "cuda:0"})
        return runtime

    def test_measurement_synchronizes_and_records_memory(self):
        runtime = self.fake_runtime()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            with runtime.measure(path):
                self.assertEqual(runtime.torch.cuda.synchronize.call_count, 1)
            report = json.loads(path.read_text())
        self.assertEqual(runtime.torch.cuda.synchronize.call_count, 2)
        runtime.torch.cuda.reset_peak_memory_stats.assert_called_once()
        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["peak_allocated_bytes"], 123)
        self.assertGreaterEqual(report["wall_seconds"], 0)

    def test_failed_and_cancelled_measurements_are_not_completed(self):
        for error, status in ((RuntimeError("injected"), "failed"), (KeyboardInterrupt(), "cancelled")):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "report.json"
                with self.assertRaises(type(error)), self.fake_runtime().measure(path):
                    raise error
                self.assertEqual(json.loads(path.read_text())["status"], status)

    def test_setup_synchronization_failure_is_saved(self):
        runtime = self.fake_runtime()
        runtime.torch.cuda.synchronize.side_effect = RuntimeError("injected sync failure")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            with self.assertRaisesRegex(RuntimeError, "sync failure"), runtime.measure(path):
                self.fail("Workload must not start")
            self.assertEqual(json.loads(path.read_text())["status"], "failed")

    def test_concurrent_report_writes_use_distinct_temporary_files(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier
        barrier, sources = Barrier(2), []
        replace = os.replace
        def synchronized_replace(source, destination):
            if str(source) not in sources:
                sources.append(str(source))
                barrier.wait(timeout=5)
            replace(source, destination)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            with patch("device_lab.runtime.os.replace", synchronized_replace), ThreadPoolExecutor(2) as pool:
                list(pool.map(lambda i: write_report(path, {"id": i, "value": "x" * 5000}), range(2)))
            self.assertEqual(len(set(sources)), 2)
            self.assertIn(json.loads(path.read_text())["id"], (0, 1))
            self.assertEqual(list(Path(tmp).iterdir()), [path])

    def test_report_replace_retries_transient_windows_conflicts(self):
        replace = os.replace
        for code in (5, 32, 33):
            conflict = PermissionError("temporary Windows file conflict")
            conflict.winerror = code
            with self.subTest(winerror=code), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "report.json"
                calls = []
                def transient(source, destination):
                    calls.append(str(source))
                    if len(calls) == 1:
                        raise conflict
                    replace(source, destination)
                with patch("device_lab.runtime.os.replace", transient), patch("device_lab.runtime.time.sleep"):
                    write_report(path, {"status": "completed"})
                self.assertEqual(json.loads(path.read_text())["status"], "completed")
                self.assertEqual(len(calls), 2)
                self.assertEqual(len(set(calls)), 1)
                self.assertEqual(list(Path(tmp).iterdir()), [path])

    def test_persistent_windows_replace_denial_keeps_previous_report_and_cleans_up(self):
        denied = PermissionError("persistent Windows access denial")
        denied.winerror = 5
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            write_report(path, {"status": "previous"})
            before = path.read_bytes()
            with patch("device_lab.runtime.os.replace", side_effect=denied) as replacing, \
                 patch("device_lab.runtime.time.sleep"), self.assertRaises(PermissionError):
                write_report(path, {"status": "new"})
            self.assertEqual(replacing.call_count, 5)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(list(Path(tmp).iterdir()), [path])

    def test_failed_report_replace_cleans_up_its_temporary_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch("device_lab.runtime.os.replace", side_effect=OSError("injected")), \
                 self.assertRaises(OSError):
                write_report(Path(tmp) / "report.json", {})
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_final_write_failure_preserves_interruption_but_fails_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            for interrupted in (True, False):
                with patch("device_lab.runtime.write_report", side_effect=[None, None, OSError("denied")]), \
                     redirect_stderr(StringIO()), self.assertRaises(KeyboardInterrupt if interrupted else OSError):
                    with self.fake_runtime().measure(Path(tmp) / "report.json"):
                        if interrupted:
                            raise KeyboardInterrupt()

    def test_nested_run_keeps_each_performance_report(self):
        from device_lab.backend import Backend
        backend = Backend.__new__(Backend)
        backend.runtime = self.fake_runtime()
        backend.runtime.device.type = "cpu"
        backend._stores = []
        config = SimpleNamespace(mode="neural")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def run(config, output, progress, *, resume_from):
                store = Path(output) / "run"
                store.mkdir()
                backend._stores.append(store)
                if Path(output).name == "outer":
                    backend.run(config, root / "inner")
                return store
            backend._run = run
            backend.run(config, root / "outer")
            for name in ("inner", "outer"):
                self.assertEqual(json.loads((root / name / "run/performance.json").read_text())["status"], "completed")

    def test_explicit_gpu_test_selection_rejects_missing_pillow(self):
        with patch("importlib.util.find_spec", side_effect=lambda m: None if m == "PIL" else object()), \
             self.assertRaisesRegex(RuntimeError, "Pillow"):
            CUDATests.setUpClass()


NEURAL = all(importlib.util.find_spec(m) for m in ("torch", "numpy", "PIL"))


@contextmanager
def cpu_reference_rng():
    """The old CPU constructor forks every CUDA RNG by default.

    Exclude unused GPU RNGs in reference-only calls so CPU parity tests cannot
    initialize an unallocated GPU on a host with a CUDA-enabled torch wheel.
    CPU RNG preservation, initialization and all numerical operations are intact.
    """
    import torch
    original = torch.random.fork_rng
    def cpu_only(*args, **kwargs):
        return original(*args, **{**kwargs, "devices": []})
    with patch.object(torch.random, "fork_rng", cpu_only):
        yield


@unittest.skipUnless(NEURAL, "optional real neural dependencies")
class CPUIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from dataclasses import replace
        from mutual_lab.config import AgentConfig, ExperimentConfig
        from mutual_lab.profiles import ModelProfile, NativeTrainingProfile, EvaluationProfile
        from device_lab.backend import Backend
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.backend = Backend(Runtime())
        cls.config = ExperimentConfig(schema_version=2, max_exchanges=2, eval_every=1, eval_items=4,
            stop_on_threshold=False, model_profile=ModelProfile("device-test", embedding_dim=8, hidden_dim=16,
                max_sequence_length=128), native_training_profile=NativeTrainingProfile(steps=2, batch_size=2),
            evaluation_profile=EvaluationProfile(pretest_items=4, final_items=4, native_items=4))
        for lang in ("ko", "ja"):
            cls.backend.train_native(cls.config, lang, cls.root / f"{lang}.pt",
                                     initialization_seed=7, native_training_seed=11)
        cls.config = replace(cls.config, agents=tuple(AgentConfig(name, lang, "neural",
            native_checkpoint=str(cls.root / f"{lang}.pt")) for name, lang in (("A", "ko"), ("B", "ja"))))

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_cpu_training_matches_original_weights_and_provenance(self):
        from mutual_lab.neural import train_native, load_checkpoint, digest
        with cpu_reference_rng():
            path = train_native(self.config, "ko", self.root / "original.pt",
                                initialization_seed=7, native_training_seed=11)
        original = load_checkpoint(path)
        device = load_checkpoint(self.root / "ko.pt")
        self.assertEqual(digest(original), digest({k: v for k, v in device.items() if k != "device_execution"}))
        self.assertEqual(device["device_execution"]["selected_device"], "cpu")

    def test_cpu_path_never_initializes_cuda(self):
        from device_lab.backend import Backend
        import torch
        with patch.object(torch.cuda, "init", side_effect=AssertionError("CUDA initialized")), \
             patch.object(torch.cuda, "get_rng_state", side_effect=AssertionError("CUDA RNG read")), \
             patch.object(torch.cuda, "device_count", side_effect=AssertionError("CUDA queried")):
            backend = Backend(Runtime())
            backend.Model(self.config.model_profile, 7)

    def test_same_observation_keeps_cpu_parity_and_producer_frozen(self):
        from mutual_lab.neural import NeuralAgent, digest
        from mutual_lab.agents import observe_persistent
        from mutual_lab.world import make_research_dataset, native_captions
        with cpu_reference_rng():
            original = NeuralAgent(self.config.agents[0], self.config)
        agent = self.backend.Agent(self.config.agents[0], self.config)
        scene = make_research_dataset(self.config).train[0]
        producer = digest(agent.model.producer.state_dict())
        for instance in (original, agent):
            observe_persistent(instance, scene, native_captions(scene, "ja")[0])
        self.assertEqual(original.state_digest(), agent.state_digest())
        self.assertEqual(producer, digest(agent.model.producer.state_dict()))
        agent.save(self.root / "learning.pt")
        with cpu_reference_rng():
            restored = NeuralAgent.restore(self.root / "learning.pt", self.config.agents[0], self.config)
        self.assertEqual(restored.state_digest(), agent.state_digest())

    def test_interruption_resume_matches_uninterrupted_protocol(self):
        from mutual_lab.runner import ExperimentFailed
        full = self.backend.run(self.config, self.root / "full")
        def stop(event):
            if event.get("exchange") == 1:
                raise KeyboardInterrupt()
        with self.assertRaises(ExperimentFailed):
            self.backend.run(self.config, self.root / "interrupted", progress=stop)
        interrupted = next((self.root / "interrupted").iterdir())
        self.assertEqual(json.loads((interrupted / "performance.json").read_text())["status"], "cancelled")
        self.assertEqual(json.loads((interrupted / "summary.json").read_text())["status"], "cancelled")
        resumed = self.backend.run(self.config, self.root / "resumed", resume_from=interrupted)
        a = json.loads((full / "learning_checkpoint.json").read_text())
        b = json.loads((resumed / "learning_checkpoint.json").read_text())
        self.assertEqual(a["state_sha256"], b["state_sha256"])
        self.assertEqual(a["points"], b["points"])
        self.assertEqual(json.loads((resumed / "performance.json").read_text())["status"], "completed")

    def test_changed_resume_device_requires_explicit_opt_in(self):
        from mutual_lab.storage import write_json
        with tempfile.TemporaryDirectory() as tmp:
            write_json(Path(tmp) / "device_execution.json", {"selected_device": "cuda:0"})
            with self.assertRaisesRegex(ValueError, "allow-device-change"):
                self.backend.run(self.config, self.root / "reject-resume", resume_from=tmp)

    def test_resume_uses_validated_payload_when_execution_sidecar_is_missing(self):
        from device_lab.backend import previous_device
        from mutual_lab.neural import save_checkpoint
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            references = {}
            payloads = []
            for config in self.config.agents:
                payload = self.backend.Agent(config, self.config).learning_state()
                payload["device_execution"] = {"selected_device": "cuda:0"}
                save_checkpoint(folder / f"{config.name}.pt", payload)
                references[config.name] = f"{config.name}.pt"
                payloads.append(payload)
            write_report(folder / "learning_checkpoint.json", {"agents": references})
            self.assertEqual(previous_device(folder, self.config.agents), "cuda:0")
            with self.assertRaisesRegex(ValueError, "allow-device-change"):
                self.backend.run(self.config, self.root / "reject-transferred", resume_from=folder)
            for config, payload in zip(self.config.agents, payloads):
                del payload["device_execution"]
                save_checkpoint(folder / references[config.name], payload)
            self.assertEqual(previous_device(folder, self.config.agents), "cpu")
            with (folder / "B.pt").open("ab") as stream:
                stream.write(b"corruption")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                previous_device(folder, self.config.agents)

    def test_benchmark_records_workload_and_throughput_without_checkpoint(self):
        from device_lab.benchmark import benchmark
        from mutual_lab.neural import digest
        path = self.root / "benchmark.json"
        measured = [False]
        update_phases = []
        original_loss = self.backend.Model.grounding_loss
        def observe_update(model, examples):
            update_phases.append(measured[0])
            return original_loss(model, examples)
        original_measure = self.backend.runtime.measure
        @contextmanager
        def measure(path):
            with original_measure(path) as report:
                measured[0] = True
                try:
                    yield report
                finally:
                    measured[0] = False
        def static_digest(value):
            self.assertFalse(measured[0], "Workload hashing must be outside training timing")
            return digest(value)
        with patch.object(self.backend.runtime, "measure", measure), \
             patch("mutual_lab.neural.digest", static_digest), \
             patch.object(self.backend.Model, "grounding_loss", observe_update):
            report = benchmark(self.backend, self.config, path, warmup=1, steps=2)
        self.assertEqual(update_phases, [False, True, True])
        self.assertEqual(report["status"], "completed")
        self.assertTrue(report["excluded_from_research"])
        self.assertGreater(report["examples_per_second"], 0)
        self.assertFalse(path.with_suffix(".pt").exists())

    def test_nonfinite_benchmark_loss_is_a_saved_failure(self):
        from device_lab.benchmark import benchmark
        path = self.root / "nonfinite-benchmark.json"
        def nonfinite(model, examples):
            return next(model.parameters()).sum() * float("nan")
        with patch.object(self.backend.Model, "grounding_loss", nonfinite), self.assertRaises(FloatingPointError):
            benchmark(self.backend, self.config, path, warmup=0, steps=1)
        report = json.loads(path.read_text())
        self.assertEqual(report["status"], "failed")
        self.assertNotIn("last_loss", report)

    def test_nonfinite_benchmark_gradients_fail_before_optimizer_update(self):
        import torch
        from device_lab.benchmark import benchmark
        from mutual_lab.neural import digest
        for value in (float("nan"), float("inf")):
            models, initial = [], []
            class BadGradientModel(self.backend.Model):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    self.understanding.embedding.weight.register_hook(lambda grad: torch.full_like(grad, value))
                    models.append(self)
                    initial.append(digest(self.state_dict()))
            with self.subTest(gradient=value), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "benchmark.json"
                with patch.object(self.backend, "Model", BadGradientModel), self.assertRaises(FloatingPointError):
                    benchmark(self.backend, self.config, path, warmup=0, steps=1)
                report = json.loads(path.read_text())
                self.assertEqual(report["status"], "failed")
                self.assertNotIn("last_loss", report)
                self.assertNotIn("steps_per_second", report)
                self.assertEqual(digest(models[0].state_dict()), initial[0])

    def test_warmup_failure_replaces_previous_success_without_throughput(self):
        import torch
        from device_lab.benchmark import benchmark
        from mutual_lab.neural import digest
        for value in (float("nan"), float("inf")):
            for previous_success in (False, True):
                models, initial = [], []
                class BadWarmupGradientModel(self.backend.Model):
                    def __init__(self, *args, **kwargs):
                        super().__init__(*args, **kwargs)
                        self.understanding.embedding.weight.register_hook(lambda grad: torch.full_like(grad, value))
                        models.append(self)
                        initial.append(digest(self.state_dict()))
                with self.subTest(gradient=value, previous_success=previous_success), tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "benchmark.json"
                    if previous_success:
                        write_report(path, {"status": "completed", "steps_per_second": 123,
                            "examples_per_second": 246, "last_loss": .5, "wall_seconds": 1, "stale": True})
                    with patch.object(self.backend, "Model", BadWarmupGradientModel), \
                         patch.object(self.backend.runtime, "measure") as timed, \
                         self.assertRaisesRegex(FloatingPointError, "gradient norm"):
                        benchmark(self.backend, self.config, path, steps=1)  # Default warmup=2.
                    timed.assert_not_called()
                    report = json.loads(path.read_text())
                    self.assertEqual(report["status"], "failed")
                    self.assertEqual(report["phase"], "warmup")
                    self.assertEqual(report["warmup_steps"], 2)
                    self.assertEqual(report["warmup_steps_completed"], 0)
                    self.assertIn("FloatingPointError", report["error"])
                    for field in ("steps_per_second", "examples_per_second", "last_loss", "wall_seconds", "stale"):
                        self.assertNotIn(field, report)
                    self.assertEqual(digest(models[0].state_dict()), initial[0])

    def test_warmup_interruption_is_recorded_without_starting_measurement(self):
        from device_lab.benchmark import benchmark
        path = self.root / "warmup-cancelled.json"
        write_report(path, {"status": "completed", "steps_per_second": 123})
        with patch.object(self.backend.Model, "grounding_loss", side_effect=KeyboardInterrupt), \
             patch.object(self.backend.runtime, "measure") as timed, self.assertRaises(KeyboardInterrupt):
            benchmark(self.backend, self.config, path, warmup=2, steps=1)
        timed.assert_not_called()
        report = json.loads(path.read_text())
        self.assertEqual(report["status"], "cancelled")
        self.assertEqual(report["phase"], "warmup")
        self.assertNotIn("steps_per_second", report)
        self.assertNotIn("examples_per_second", report)

    def test_doctor_rejects_nonfinite_or_missing_gradients(self):
        import torch
        from device_lab.__main__ import main
        original = torch.nn.GRU
        for kind in ("nan", "missing"):
            class BadGradientGRU(original):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    if kind == "nan":
                        self.weight_ih_l0.register_hook(lambda grad: torch.full_like(grad, float("nan")))
                    else:
                        self.weight_ih_l0.requires_grad_(False)
            path = self.root / f"doctor-{kind}.json"
            with patch.object(torch.nn, "GRU", BadGradientGRU), redirect_stderr(StringIO()):
                self.assertEqual(main(["doctor", "--output", str(path)]), 1)
            report = json.loads(path.read_text())
            self.assertFalse(report["gru_forward_backward_finite"])
            self.assertEqual(report["status"], "failed")

    def test_canonical_core_classes_and_functions_are_not_patched(self):
        from mutual_lab import neural, research
        self.assertIs(research.NeuralAgent, neural.NeuralAgent)
        self.assertIs(neural.train_native.__globals__["NativeModel"], neural.NativeModel)
        self.assertIsNot(self.backend.Model, neural.NativeModel)


@unittest.skipUnless(os.environ.get("DOVIS_TEST_CUDA") == "1",
                     "GPU tests require opt-in inside an SCSC GPU allocation")
class CUDATests(unittest.TestCase):
    """CPU fixtures plus actual device transfers; no CPU/CUDA numerical equality claim."""
    @classmethod
    def setUpClass(cls):
        missing = ["Pillow" if m == "PIL" else m for m in ("torch", "numpy", "PIL")
                   if importlib.util.find_spec(m) is None]
        if missing:
            raise RuntimeError("DOVIS_TEST_CUDA=1 requires: " + ", ".join(missing))
        CPUIntegrationTests.setUpClass.__func__(cls)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_gpu_training_and_optimizer_roundtrip_to_cpu(self):
        from device_lab.backend import Backend
        from device_lab.benchmark import benchmark
        from mutual_lab.neural import NeuralAgent, load_checkpoint, digest
        from mutual_lab.agents import observe_persistent
        from mutual_lab.world import make_research_dataset, native_captions
        cuda = Backend(Runtime("cuda", allocated_gpu=True))
        path = cuda.train_native(self.config, "ko", self.root / "gpu-native.pt",
                                initialization_seed=7, native_training_seed=11)
        self.assertEqual(load_checkpoint(path)["device_execution"]["selected_device"], "cuda:0")
        agent = cuda.Agent(self.config.agents[0], self.config)
        scene = make_research_dataset(self.config).train[0]
        text = native_captions(scene, "ja")[0]
        observe_persistent(agent, scene, text)
        self.assertTrue(all(p.device.type == "cuda" for p in agent.model.parameters()))
        for state in agent.optimizer.state.values():
            self.assertEqual(state["exp_avg"].device.type, "cuda")
        saved = agent.save(self.root / "gpu-acquisition.pt")
        cpu = NeuralAgent.restore(saved, self.config.agents[0], self.config)
        self.assertEqual(cpu.state_digest(), agent.state_digest())
        observe_persistent(cpu, scene, text)  # Optimizer state really is usable on CPU.
        cpu.save(self.root / "cpu-again.pt")
        again = cuda.Agent.restore(self.root / "cpu-again.pt", self.config.agents[0], self.config)
        self.assertEqual(again.state_digest(), cpu.state_digest())
        observe_persistent(again, scene, text)
        agent.model.to("cpu")
        self.assertEqual(agent.model.tokenizer.batch([text])[0].device.type, "cpu")
        report = benchmark(cuda, self.config, self.root / "gpu-bench.json", warmup=1, steps=2)
        self.assertGreater(report["peak_allocated_bytes"], 0)

"""Bind device dependencies without changing frozen source or module globals.

Only constructors, pixel/tensor placement and checkpoint serialization differ.
The training loop, replay, screening, captions, controls, scoring and restart
protocol execute the original function code in private dependency dictionaries.
"""
import copy
from functools import wraps
import hashlib
import io
import math
import json
from pathlib import Path
import sys
from types import FunctionType
import uuid


def bind(function, **dependencies):
    """Dependency injection for frozen functions; never patch canonical modules."""
    rebound = FunctionType(function.__code__, {**function.__globals__, **dependencies},
                           function.__name__, function.__defaults__, function.__closure__)
    rebound.__kwdefaults__ = function.__kwdefaults__
    return wraps(function)(rebound)


def cpu_tree(value, torch):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        result = copy.copy(value)  # Preserve OrderedDict state_dict metadata.
        for key, item in value.items():
            result[key] = cpu_tree(item, torch)
        return result
    if isinstance(value, list):
        return [cpu_tree(item, torch) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(item, torch) for item in value)
    return value


def previous_device(folder, agents):
    folder = Path(folder).resolve()
    sidecar = folder / "device_execution.json"
    if sidecar.exists():
        return json.loads(sidecar.read_text())["selected_device"]
    from mutual_lab.neural import load_checkpoint
    checkpoint = json.loads((folder / "learning_checkpoint.json").read_text())
    devices = set()
    for agent in agents:
        path = (folder / checkpoint["agents"][agent.name]).resolve()
        if not path.is_relative_to(folder):
            raise ValueError("Acquisition checkpoint must be inside the resumed run")
        state = load_checkpoint(path, expected_kind="acquisition")
        execution = state.get("device_execution")
        # Payloads predating this adapter were created by the CPU-only core.
        devices.add(execution["selected_device"] if execution is not None else "cpu")
    if len(devices) != 1:
        raise ValueError("Acquisition checkpoints disagree on previous execution device")
    return devices.pop()


class Backend:
    def __init__(self, runtime):
        runtime.configure()
        from mutual_lab import neural, research
        from mutual_lab.storage import RunStore, write_json
        torch = runtime.torch
        self.runtime = runtime
        execution = runtime.describe()

        class DeviceTokenizer(neural.Tokenizer):
            device = torch.device("cpu")

            def batch(self, texts):
                with torch.device("cpu"):
                    ids, lengths = super().batch(texts)
                # pack_padded_sequence lengths remain a host-side Python list.
                return ids.to(self.device), lengths

        class DeviceModel(neural.NativeModel):
            def __init__(self, profile, seed):
                # Same CPU initialization as the original; fork_rng(devices=[])
                # avoids initializing every visible GPU, including in CPU mode.
                torch.nn.Module.__init__(self)
                self.tokenizer = DeviceTokenizer(profile)
                with torch.device("cpu"), torch.random.fork_rng(devices=[]):
                    torch.random.default_generator.manual_seed(seed)
                    self.understanding = neural.Understanding(profile, self.tokenizer.vocab_size)
                    self.producer = neural.Producer(profile, self.tokenizer.vocab_size)
                    projection = torch.randn(16 * 12 * 3, profile.hidden_dim) / math.sqrt(16 * 12 * 3)
                self.register_buffer("visual_projection", projection)
                self.visual_cache = {}
                self.to(runtime.device)

            def _apply(self, function, recurse=True):
                self.visual_cache.clear()
                result = super()._apply(function, recurse=recurse)
                self.tokenizer.device = self.visual_projection.device
                return result

            def visual(self, pngs):
                vectors = []
                for png in pngs:
                    key = hashlib.sha256(png).digest()
                    if key not in self.visual_cache:
                        with neural.Image.open(io.BytesIO(png)) as image:
                            pixels = neural.np.asarray(image.convert("RGB").resize((16, 12),
                                neural.Image.Resampling.BILINEAR), dtype=neural.np.float32).copy()
                        pixels = (pixels - neural.np.array([247, 249, 252], dtype=neural.np.float32)) / 255
                        pixels = torch.from_numpy(pixels.reshape(-1)).to(self.visual_projection.device)
                        self.visual_cache[key] = neural.F.normalize(pixels @ self.visual_projection, dim=0)
                    vectors.append(self.visual_cache[key])
                return torch.stack(vectors)

            def grounding_loss(self, examples):
                with torch.device(self.visual_projection.device):
                    return super().grounding_loss(examples)

            def generate_with_trace(self, png):
                with torch.device(self.visual_projection.device):
                    return super().generate_with_trace(png)

        def save(path, payload):
            # Original format, manifest, integrity/provenance checks and digests.
            return neural.save_checkpoint(path, {**cpu_tree(payload, torch), "device_execution": execution})

        class DeviceAgent(neural.NeuralAgent):
            _initialize = bind(neural.NeuralAgent._initialize, NativeModel=DeviceModel,
                               configure_cpu=runtime.configure)

            def save(self, path):
                return save(path, self.learning_state())

        self.Model, self.Agent = DeviceModel, DeviceAgent
        self._train = bind(neural.train_native, NativeModel=DeviceModel,
                           configure_cpu=runtime.configure, save_checkpoint=save)
        self._stores = []

        class DeviceStore(RunStore):
            def __init__(store, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self._stores.append(store.path)
                write_json(store.path / "device_execution.json", execution)

        self._run = bind(research.run_neural_experiment, NeuralAgent=DeviceAgent, RunStore=DeviceStore)

    def train_native(self, config, language, path, **options):
        with self.runtime.measure(Path(path).with_suffix(".performance.json")):
            return self._train(config, language, path, **options)

    def run(self, config, output, *, resume_from=None, allow_device_change=False, progress=None):
        if config.mode != "neural":
            raise ValueError("Device adapter supports only the scratch GRU neural protocol")
        if resume_from:
            old_device = previous_device(resume_from, config.agents)
            if old_device != str(self.runtime.device) and not allow_device_change:
                raise ValueError("Resume changes device; use --allow-device-change and analyze as a changed execution segment")
        report_path = Path(output) / ("execution-" + uuid.uuid4().hex + ".json")
        report = None
        before = len(self._stores)
        try:
            with self.runtime.measure(report_path) as report:
                return self._run(config, output, progress, resume_from=resume_from)
        finally:
            # Also retain measurements with partial failed/cancelled runs.
            if report is not None and len(self._stores) > before:
                from .runtime import write_final_report
                report["resume_from"] = str(resume_from) if resume_from else None
                report["allow_device_change"] = allow_device_change
                if write_final_report(self._stores[before] / "performance.json", report):
                    try:
                        report_path.unlink(missing_ok=True)
                    except OSError as error:
                        print(f"Could not remove redundant performance report {report_path}: {error}", file=sys.stderr)

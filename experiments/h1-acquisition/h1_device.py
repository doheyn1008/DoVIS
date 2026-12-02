"""Run H1's existing trainable branches on one explicitly allocated device."""
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
import sys


DEVICE_LAB = Path(__file__).resolve().parents[1] / "neural-device"
if str(DEVICE_LAB) not in sys.path:
    sys.path.insert(0, str(DEVICE_LAB))

from device_lab.backend import cpu_tree
from device_lab.runtime import Runtime, write_final_report


def runtime_for(device="cpu", *, allocated_gpu=False):
    runtime = Runtime(device, allocated_gpu=allocated_gpu)
    runtime.configure()
    if runtime.device.type == "cuda" and runtime.torch.cuda.device_count() != 1:
        raise ValueError("Give each H1 worker a separate, single-GPU allocation")
    return runtime


def place_h1(model, runtime):
    """Keep the fixed PNG extractors on CPU and send their outputs to the GRUs."""
    torch, device = runtime.torch, runtime.device
    if device.type == "cpu":
        return model

    model.understanding.to(device)
    model.producer.to(device)

    def run_on_device(method):
        @wraps(method)
        def call(*args, **kwargs):
            with torch.device(device):
                return method(*args, **kwargs)
        return call

    def frozen_features(method):
        @wraps(method)
        def call(*args, **kwargs):
            with torch.device("cpu"):
                result = method(*args, **kwargs)
            return result.to(device)
        return call

    # The fixed CNN accepts NumPy-backed CPU tensors. Leave it and its caches
    # on CPU. Object moments consume already transferred descriptors.
    for name in ("visual", "visual_grid", "understanding_objects"):
        setattr(model, name, frozen_features(getattr(model, name)))
    cpu_batch = model.tokenizer.batch

    @wraps(cpu_batch)
    def token_batch(texts):
        with torch.device("cpu"):
            ids, lengths = cpu_batch(texts)
        return ids.to(device), lengths

    model.tokenizer.batch = token_batch
    for name in ("grounding_loss", "production_loss", "generate_with_trace"):
        setattr(model, name, run_on_device(getattr(model, name)))
    return model


@contextmanager
def isolate_rng(torch, device):
    devices = [device.index] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        yield


def execution_identity(runtime):
    report = runtime.describe()
    return {key: report.get(key) for key in (
        "platform", "python", "torch", "torch_cuda_runtime", "gpu_name",
        "compute_capability", "cudnn", "cublas_workspace_config",
        "selected_device", "precision", "cpu_threads", "deterministic_algorithms")}

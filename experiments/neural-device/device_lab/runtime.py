"""Explicit single-device execution, allocation acknowledgement and measurements."""
from contextlib import contextmanager
import hashlib
import importlib
import json
import os
from pathlib import Path
import platform
import re
import sys
import tempfile
import time


def validate_device(value, allocated_gpu=False, environ=None):
    """Check policy before importing torch or calling any CUDA API.

    The acknowledgement is not proof of an allocation. The SCSC wrapper remains
    the authority; its CUDA_VISIBLE_DEVICES must never be assigned by this code.
    """
    environ = os.environ if environ is None else environ
    if not isinstance(value, str) or not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", value):
        raise ValueError("device must be cpu, cuda or cuda:N (allocation-local index)")
    if value != "cpu":
        if not allocated_gpu:
            raise ValueError("CUDA requires --allocated-gpu inside gpu-run/gpu-shell/gpu-submit")
        visible = environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if not visible or visible in {"-1", "NoDevFiles", "none", "void"}:
            raise ValueError("CUDA_VISIBLE_DEVICES must be supplied by the GPU allocation wrapper")
    return value


def write_report(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                prefix="." + path.name + ".", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        for attempt in range(5):
            try:
                os.replace(temporary, path)
                break
            except PermissionError as error:
                # Concurrent Windows replacements can briefly lock the target.
                # Keep the same complete temporary file; permanent denial fails.
                if getattr(error, "winerror", None) not in {5, 32, 33} or attempt == 4:
                    raise
                time.sleep(.01 * 2**attempt)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_final_report(path, value):
    """Preserve an active interruption/error if final report output fails."""
    active = sys.exception()
    try:
        write_report(path, value)
        return True
    except Exception as error:
        if active is None:
            raise
        message = f"Could not save performance report {path}: {type(error).__name__}: {error}"
        active.add_note(message)
        print(message, file=sys.stderr)
        return False


class Runtime:
    def __init__(self, device="cpu", *, allocated_gpu=False):
        self.requested = validate_device(device, allocated_gpu)
        self.allocated_gpu = allocated_gpu
        self.configured = False

    def configure(self):
        if self.configured:
            return
        validate_device(self.requested, self.allocated_gpu)
        # Must precede CUDA initialization. Do not silently weaken determinism.
        workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        if self.requested != "cpu":
            if workspace is not None and workspace not in {":4096:8", ":16:8"}:
                raise ValueError("Use deterministic CUBLAS_WORKSPACE_CONFIG=:4096:8 or :16:8")
        try:
            self.torch = importlib.import_module("torch")
        except ImportError as exc:
            raise ImportError("Install the neural dependencies; see experiments/neural-device/README.md") from exc
        torch = self.torch
        if self.requested != "cpu":
            if torch.cuda.is_initialized() and workspace is None:
                raise ValueError("CUDA was initialized before CUBLAS_WORKSPACE_CONFIG; start a fresh process")
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.set_num_threads(1)  # Matches frozen configure_cpu(), including GPU host work.
        torch.use_deterministic_algorithms(True)
        if torch.get_default_dtype() != torch.float32:
            raise ValueError("The frozen protocol requires the default float32 dtype")
        if self.requested == "cpu":
            self.device = torch.device("cpu")
        else:
            if not torch.cuda.is_available():
                raise ValueError("Requested CUDA is unavailable; no CPU fallback was performed")
            index = int(self.requested.split(":")[1]) if ":" in self.requested else 0
            if index >= torch.cuda.device_count():
                raise ValueError("CUDA index is outside the allocation's visible devices")
            self.device = torch.device("cuda", index)
            torch.cuda.set_device(self.device)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.set_float32_matmul_precision("highest")
        self.configured = True

    def describe(self):
        self.configure()
        from mutual_lab.storage import revision
        torch = self.torch
        sources = [*Path(__file__).parent.glob("*.py"),
                   *Path(__file__).parents[2].joinpath("mutual-understanding/mutual_lab").glob("*.py")]
        result = {"adapter": "scratch-gru-device-v1", "requested_device": self.requested,
                  "selected_device": str(self.device), "python": sys.version,
                  "platform": platform.platform(), "torch": str(torch.__version__),
                  "torch_cuda_runtime": torch.version.cuda,
                  "precision": "float32; no AMP/TF32", "cpu_threads": torch.get_num_threads(),
                  "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                  "revision": revision(),
                  "source_sha256": {str(p.relative_to(Path(__file__).parents[3])):
                      hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                  "reproducibility": "Seeds are recorded by the protocol; results may differ across devices, releases and platforms."}
        if self.device.type == "cuda":
            properties = torch.cuda.get_device_properties(self.device)
            result.update({"gpu_name": properties.name,
                "compute_capability": list(torch.cuda.get_device_capability(self.device)),
                "total_memory_bytes": properties.total_memory,
                "torch_compiled_architectures": torch.cuda.get_arch_list(),
                "cudnn": torch.backends.cudnn.version(),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "allocation_job_id": os.environ.get("SLURM_JOB_ID"),
                "allocation_acknowledged": self.allocated_gpu,
                "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")})
        return result

    def synchronize(self):
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)

    @contextmanager
    def measure(self, path):
        report = {"status": "starting", "execution": self.describe()}
        write_report(path, report)
        start, cpu_start = time.perf_counter(), time.process_time()
        try:
            self.synchronize()
            if self.device.type == "cuda":
                self.torch.cuda.reset_peak_memory_stats(self.device)
            report["status"] = "running"
            write_report(path, report)
            start, cpu_start = time.perf_counter(), time.process_time()
            yield report
            self.synchronize()  # CUDA launches are asynchronous.
            report["status"] = "completed"
        except BaseException as exc:
            cancelled = isinstance(exc, KeyboardInterrupt) or isinstance(exc.__cause__, KeyboardInterrupt)
            report.update(status="cancelled" if cancelled else "failed",
                          error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            report["wall_seconds"] = time.perf_counter() - start
            report["cpu_seconds"] = time.process_time() - cpu_start
            if self.device.type == "cuda":
                try:
                    report["peak_allocated_bytes"] = self.torch.cuda.max_memory_allocated(self.device)
                    report["peak_reserved_bytes"] = self.torch.cuda.max_memory_reserved(self.device)
                except RuntimeError as exc:
                    report["memory_measurement_error"] = str(exc)
            write_final_report(path, report)

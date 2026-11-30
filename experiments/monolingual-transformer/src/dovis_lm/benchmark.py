"""Measure scratch Transformer training steps on synthetic token IDs."""

from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import sys
import time


PHASES = ("initialization", "warmup", "measurement")


class TrainingFailure(RuntimeError):
    def __init__(self, reason, message, **details):
        super().__init__(message)
        self.details = {"reason": reason, **details}


@contextmanager
def _phase(runtime, report, name):
    report["phase"] = name
    target = runtime.device
    if target.type != "cuda":
        yield
        return

    cuda = runtime.torch.cuda
    runtime.synchronize()
    cuda.reset_peak_memory_stats(target)
    try:
        yield
    finally:
        active_error = sys.exception()
        try:
            peak = {
                "peak_allocated_bytes": cuda.max_memory_allocated(target),
                "peak_reserved_bytes": cuda.max_memory_reserved(target),
            }
        except Exception as error:
            if active_error is None:
                raise
            report["gpu_memory_error"] = f"{type(error).__name__}: {error}"
        else:
            memory = report["gpu_memory"]
            memory[name] = peak
            whole = memory["whole_run"] or peak
            memory["whole_run"] = {key: max(value, whole[key]) for key, value in peak.items()}


def _record_update(progress, streak, applied, previous_scale=None, scale=None, *, overflow_limit):
    if applied:
        progress["optimizer_updates"] += 1
        return 0
    if previous_scale is None or scale is None or not 0 < scale < previous_scale:
        raise TrainingFailure("unexpected_optimizer_skip",
                              "Optimizer skipped without a valid GradScaler backoff")
    progress["fp16_overflow_skips"] += 1
    streak += 1
    if streak >= overflow_limit:
        raise TrainingFailure("repeated_fp16_overflow", "GradScaler repeatedly skipped optimizer updates",
                              consecutive_skips=streak, loss_scale=scale)
    return streak


def _check_loss(loss, limit, step, micro_batch):
    location = {"step": step, "micro_batch": micro_batch}
    if not math.isfinite(loss):
        raise TrainingFailure("nonfinite_loss", "Loss was nonfinite before backward", **location)
    if loss > limit:
        raise TrainingFailure("loss_above_limit", "Loss exceeded the divergence guard",
                              loss=loss, **location)


def run(profile, *, output, device, allocated_gpu, context, batch, accumulate,
        warmup, steps, precision, seed):
    if (min(context, batch, accumulate, steps) < 1 or warmup < 0
            or not 0 <= seed <= 2**63 - 2):
        raise ValueError("Invalid benchmark size, step count or seed")
    if precision not in {"fp32", "fp16"} or (precision == "fp16" and device == "cpu"):
        raise ValueError("FP16 benchmarking requires an explicitly allocated CUDA device")

    sibling = Path(__file__).resolve().parents[3] / "neural-device"
    if str(sibling) not in sys.path:
        sys.path.insert(0, str(sibling))
    from device_lab.runtime import Runtime, write_final_report

    runtime = Runtime(device, allocated_gpu=allocated_gpu)
    loss_limit = max(10.0, 4 * math.log(profile.vocabulary))
    overflow_limit = 8
    report = {
        "kind": "synthetic_training_benchmark", "status": "starting", "phase": "initialization",
        "excluded_from_research": True, "precision": precision,
        "requested_device": device, "seed": seed, "layers": profile.layers,
        "hidden": profile.hidden, "heads": profile.heads, "mlp": profile.mlp,
        "vocabulary": profile.vocabulary, "parameters": profile.parameters,
        "context": context, "micro_batch": batch, "gradient_accumulation": accumulate,
        "warmup_steps": warmup, "measured_steps_requested": steps,
        "scope": "Synthetic training and health checks; measurement excludes warmup, data I/O and evaluation.",
        "health_limits": {"loss_ceiling": loss_limit, "consecutive_fp16_overflows": overflow_limit},
        "gpu_memory": None, "training_progress": {},
        "sources_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__), Path(__file__).with_name("model.py"),
                         Path(__file__).with_name("profiles.py"), sibling / "device_lab/runtime.py")
        },
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)

    try:
        runtime.configure()
        torch = runtime.torch
        target = runtime.device
        fp16 = precision == "fp16"
        if fp16 and target.type != "cuda":
            raise ValueError("FP16 benchmarking requires an explicitly allocated CUDA device")
        if target.type == "cuda":
            report["gpu_memory"] = dict.fromkeys((*PHASES, "whole_run"))

        with _phase(runtime, report, "initialization"):
            from .model import Decoder
            from torch.nn import functional as F

            report.update(status="running", device=str(target), torch=str(torch.__version__),
                          python=sys.version, torch_cuda=torch.version.cuda,
                          deterministic_algorithms=torch.are_deterministic_algorithms_enabled())
            if target.type == "cuda":
                report.update(gpu_name=torch.cuda.get_device_name(target),
                              compute_capability=list(torch.cuda.get_device_capability(target)),
                              gpu_total_bytes=torch.cuda.get_device_properties(target).total_memory)
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed)
                model = Decoder(profile, context).to(target)
            optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, foreach=False, fused=False)
            scaler = torch.amp.GradScaler("cuda", enabled=fp16)
            generator = torch.Generator(device=target).manual_seed(seed + 1)
            applied = 0

            def count_step(_optimizer, _args, _kwargs):
                nonlocal applied
                applied += 1

            optimizer.register_step_post_hook(count_step)
            runtime.synchronize()

        streak = 0

        def run_steps(name, count):
            nonlocal streak
            progress = {"attempted_steps": 0, "optimizer_updates": 0, "fp16_overflow_skips": 0,
                        "micro_batches_started": 0, "completed_micro_batches": 0}
            report["training_progress"][name] = progress
            loss_sum = 0.0
            for step in range(1, count + 1):
                progress["attempted_steps"] += 1
                optimizer.zero_grad(set_to_none=True)
                for micro_batch in range(1, accumulate + 1):
                    progress["micro_batches_started"] += 1
                    tokens = torch.randint(profile.vocabulary, (batch, context + 1),
                                           generator=generator, device=target)
                    with torch.autocast(device_type=target.type, dtype=torch.float16, enabled=fp16):
                        logits = model(tokens[:, :-1])
                        loss = F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten())
                    value = float(loss.detach())
                    _check_loss(value, loss_limit, step, micro_batch)
                    scaler.scale(loss / accumulate).backward()
                    loss_sum += value
                    progress["completed_micro_batches"] += 1
                    progress["last_finite_loss"] = value

                if not fp16:
                    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
                    norm = torch.nn.utils.get_total_norm(gradients, foreach=False)
                    if not bool(torch.isfinite(norm)):
                        raise TrainingFailure("nonfinite_gradient_norm", "FP32 gradient norm became nonfinite",
                                              step=step)

                before = applied
                scale_before = scaler.get_scale() if fp16 else None
                scaler.step(optimizer)
                scaler.update()
                scale_after = scaler.get_scale() if fp16 else None
                try:
                    streak = _record_update(progress, streak, applied > before, scale_before, scale_after,
                                            overflow_limit=overflow_limit)
                except TrainingFailure as error:
                    error.details["step"] = step
                    raise
            return loss_sum

        def check_parameters():
            if not all(bool(torch.isfinite(parameter.detach()).all()) for parameter in model.parameters()):
                raise TrainingFailure("nonfinite_parameters", "Model parameters became nonfinite")

        with _phase(runtime, report, "warmup"):
            run_steps("warmup", warmup)
            check_parameters()
            runtime.synchronize()

        with _phase(runtime, report, "measurement"):
            started = time.perf_counter()
            measured_loss_sum = run_steps("measurement", steps)
            check_parameters()
            runtime.synchronize()
            elapsed = time.perf_counter() - started
            measured = report["training_progress"]["measurement"]
            measured_updates = measured["optimizer_updates"]
            if not measured_updates:
                raise TrainingFailure("no_measured_updates", "Measurement produced no optimizer updates")
            if not math.isfinite(elapsed) or elapsed <= 0:
                raise RuntimeError("Invalid measured duration")
            tokens = measured["completed_micro_batches"] * batch * context
            applied_tokens = measured_updates * accumulate * batch * context
            report.update(status="completed",
                          warmup_optimizer_updates=report["training_progress"]["warmup"]["optimizer_updates"],
                          optimizer_updates=measured_updates, measured_tokens=tokens,
                          measured_tokens_with_updates=applied_tokens,
                          wall_seconds=elapsed, finite_losses=True, finite_parameters=True,
                          tokens_per_second=tokens / elapsed, tokens_with_updates_per_second=applied_tokens / elapsed,
                          mean_measured_loss=measured_loss_sum / measured["completed_micro_batches"])

        if report["gpu_memory"] is not None:
            report.update(report["gpu_memory"]["measurement"])
        return report
    except BaseException as error:
        report.update(status="cancelled" if isinstance(error, KeyboardInterrupt) else "failed",
                      error=f"{type(error).__name__}: {error}")
        if isinstance(error, TrainingFailure):
            report["failure"] = error.details
        raise
    finally:
        write_final_report(output, report)

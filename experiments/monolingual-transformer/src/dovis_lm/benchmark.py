"""Measure scratch Transformer training steps on synthetic token IDs."""

import hashlib
import json
import math
from pathlib import Path
import sys
import time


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
    report = {
        "kind": "synthetic_training_benchmark", "status": "starting",
        "excluded_from_research": True, "precision": precision,
        "requested_device": device, "seed": seed, "layers": profile.layers,
        "hidden": profile.hidden, "heads": profile.heads, "mlp": profile.mlp,
        "vocabulary": profile.vocabulary, "parameters": profile.parameters,
        "context": context, "micro_batch": batch, "gradient_accumulation": accumulate,
        "warmup_steps": warmup, "measured_steps_requested": steps,
        "scope": "Synthetic sampling, forward, backward and optimizer; excludes warmup, data I/O and evaluation.",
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
        from .model import Decoder
        from torch.nn import functional as F

        torch = runtime.torch
        target = runtime.device
        cuda = target.type == "cuda"
        fp16 = precision == "fp16"
        report.update(status="running", device=str(target), torch=str(torch.__version__),
                      torch_cuda=torch.version.cuda,
                      deterministic_algorithms=torch.are_deterministic_algorithms_enabled())
        if cuda:
            report.update(gpu_name=torch.cuda.get_device_name(target),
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

        def step():
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for _ in range(accumulate):
                tokens = torch.randint(profile.vocabulary, (batch, context + 1), generator=generator, device=target)
                with torch.autocast(device_type=target.type, dtype=torch.float16, enabled=fp16):
                    logits = model(tokens[:, :-1])
                    loss = F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten())
                scaler.scale(loss / accumulate).backward()
                losses.append(loss.detach())
            scaler.step(optimizer)
            scaler.update()
            return torch.stack(losses)

        warmup_losses = [step() for _ in range(warmup)]
        runtime.synchronize()
        if cuda:
            torch.cuda.reset_peak_memory_stats(target)
        before = applied
        started = time.perf_counter()
        measured_losses = [step() for _ in range(steps)]
        runtime.synchronize()
        elapsed = time.perf_counter() - started

        measured_updates = applied - before
        finite = bool(torch.isfinite(torch.cat(warmup_losses + measured_losses)).all())
        finite_parameters = all(bool(torch.isfinite(parameter.detach()).all()) for parameter in model.parameters())
        stable = finite and finite_parameters and measured_updates == steps and math.isfinite(elapsed) and elapsed > 0
        tokens = steps * batch * context * accumulate
        report.update(status="completed" if stable else "invalid",
                      warmup_optimizer_updates=before, optimizer_updates=measured_updates,
                      measured_tokens=tokens, wall_seconds=elapsed, finite_losses=finite,
                      finite_parameters=finite_parameters,
                      tokens_per_second=tokens / elapsed if stable else None,
                      mean_measured_loss=float(torch.cat(measured_losses).mean()) if finite else None)
        if cuda:
            report.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(target),
                          peak_reserved_bytes=torch.cuda.max_memory_reserved(target))
        return report
    except BaseException as error:
        report.update(status="cancelled" if isinstance(error, KeyboardInterrupt) else "failed",
                      error=f"{type(error).__name__}: {error}")
        raise
    finally:
        write_final_report(output, report)

"""Disposable training-only workload; never reports language ability."""
import random
import math


def benchmark(backend, config, path, *, language="ko", warmup=2, steps=10,
              initialization_seed=7, training_seed=11):
    if type(warmup) is not int or not 0 <= warmup <= 1000:
        raise ValueError("warmup must be an integer in [0, 1000]")
    if type(steps) is not int or not 1 <= steps <= 10000:
        raise ValueError("steps must be an integer in [1, 10000]")
    config.validate()
    from mutual_lab.neural import digest, native_examples
    from mutual_lab.world import make_research_dataset
    from .runtime import write_final_report, write_report
    torch = backend.runtime.torch
    model = backend.Model(config.model_profile, initialization_seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.native_training_profile.learning_rate)
    examples = native_examples(model, make_research_dataset(config).train, language)
    rng = random.Random(training_seed)
    size = config.native_training_profile.batch_size
    batches = [rng.choices(examples, k=size) for _ in range(warmup + steps)]

    def update(batch):
        optimizer.zero_grad(set_to_none=True)
        loss = model.grounding_loss(batch) + model.production_loss(batch)
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        if not bool(torch.isfinite(gradient_norm)):
            raise FloatingPointError("Benchmark gradient norm is nonfinite")
        optimizer.step()
        value = float(loss.detach())  # Matches native training's scalar transfer.
        if not math.isfinite(value):
            raise FloatingPointError("Benchmark loss is nonfinite")
        return value

    fields = {"kind": "development_training_benchmark", "excluded_from_research": True,
        "scope": "synchronized wall time for native training steps, including Python and pixel cache misses; not kernel-only time",
        "warmup_steps": warmup, "measured_steps": steps, "batch_size": size,
        "initialization_seed": initialization_seed, "training_seed": training_seed,
        "language": language, "config": config.to_dict(),
        "workload_sha256": digest(batches), "parameter_count": sum(p.numel() for p in model.parameters())}
    warmup_report = {**fields, "status": "running", "phase": "warmup",
                     "execution": backend.runtime.describe(), "warmup_steps_completed": 0}
    # Invalidate any previous completed result before attempting warmup. Its
    # failures must not leave stale throughput, and warmup is never timed below.
    write_report(path, warmup_report)
    try:
        for batch in batches[:warmup]:
            update(batch)
            warmup_report["warmup_steps_completed"] += 1
    except BaseException as exc:
        cancelled = isinstance(exc, KeyboardInterrupt) or isinstance(exc.__cause__, KeyboardInterrupt)
        warmup_report.update(status="cancelled" if cancelled else "failed",
                             error=f"{type(exc).__name__}: {exc}")
        write_final_report(path, warmup_report)
        raise
    # Preprocessing/cold start and warmup are deliberately outside measurement.
    with backend.runtime.measure(path) as report:
        report.update(fields)
        for batch in batches[warmup:]:
            report["last_loss"] = update(batch)
    report["steps_per_second"] = steps / report["wall_seconds"]
    report["examples_per_second"] = steps * size / report["wall_seconds"]
    write_report(path, report)
    return report

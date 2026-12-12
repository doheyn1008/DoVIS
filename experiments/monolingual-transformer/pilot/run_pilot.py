"""Run the bounded 10M development pilot on prepared Korean tokens."""

from array import array
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

from prepare_pilot import ACCUMULATE, CONTEXT, MAX_STEPS, VOCABULARY


SEED = 17
LEARNING_RATE = 3e-4


def load_tokens(prepared, receipt):
    if (receipt.get("schema_version") != 1 or receipt.get("development_only") is not True
            or receipt.get("profile") != "10m" or receipt.get("language") != "ko"
            or receipt.get("vocabulary") != VOCABULARY or receipt.get("context") != CONTEXT
            or receipt.get("accumulate") != ACCUMULATE):
        raise ValueError("Unexpected pilot receipt")
    expected_files = {"train": "train.u16", "dev": "dev.u16"}
    result = {}
    for name, filename in expected_files.items():
        entry = receipt["splits"][name]
        path = prepared / filename
        if entry["file"] != filename or path.stat().st_size > 32 * 1024 * 1024:
            raise ValueError(f"Unexpected {name} token file")
        raw = path.read_bytes()
        if len(raw) != 2 * entry["tokens"] or hashlib.sha256(raw).hexdigest() != entry["sha256"]:
            raise ValueError(f"Token file does not match {name} receipt")
        tokens = array("H")
        tokens.frombytes(raw)
        if sys.byteorder != "little":
            tokens.byteswap()
        if len(tokens) < CONTEXT + 1 or max(tokens) >= VOCABULARY:
            raise ValueError(f"Invalid tokens in {name}")
        result[name] = tokens
    tokenizer = (prepared / "tokenizer.model").read_bytes()
    if hashlib.sha256(tokenizer).hexdigest() != receipt["tokenizer_sha256"]:
        raise ValueError("Tokenizer SHA256 differs from receipt")
    return result


def run(prepared, output, *, steps, device, allocated_gpu, schedule_path=None, schedule_sha256=None):
    if (schedule_path is None) != (schedule_sha256 is None):
        raise ValueError("A comparison requires both the schedule and its approved SHA256")
    raw_receipt = (prepared / "pilot-receipt.json").read_bytes()
    receipt = json.loads(raw_receipt)
    splits = load_tokens(prepared, receipt)
    width = CONTEXT + 1
    windows = len(splits["train"]) // width
    if not 1 <= steps <= min(MAX_STEPS, receipt["max_steps"], windows // ACCUMULATE):
        raise ValueError("Steps exceed the one-pass development budget in the input receipt")

    from device_lab.runtime import Runtime, write_final_report
    from dovis_lm.profiles import PROFILES

    runtime = Runtime(device, allocated_gpu=allocated_gpu)
    receipt_sha = hashlib.sha256(raw_receipt).hexdigest()
    schedule_sha = None
    if schedule_path is None:
        selected = [index * width for index in random.Random(SEED).sample(range(windows), steps * ACCUMULATE)]
        dev_offsets = [index * width for index in range(min(64, len(splits["dev"]) // width))]
        milestones = set(range(32, steps + 1, 32)) | {steps}
    else:
        from comparison_schedule import load_schedule

        schedule, schedule_sha = load_schedule(
            schedule_path, receipt_sha, len(splits["train"]), len(splits["dev"]), expected_sha256=schedule_sha256
        )
        milestones = set(schedule["checkpoints"])
        if steps != max(milestones):
            raise ValueError("The comparison requires its single 128-step run")
        selected = [row[0] for row in schedule["train"]]
        dev_offsets = [row[0] for row in schedule["dev"]]
    output.mkdir(parents=True, exist_ok=False)
    report_path = output / "report.json"
    report = {
        "status": "starting", "kind": "10m_korean_corpus_development_pilot", "development_only": True,
        "seed": SEED, "requested_device": device, "precision": "fp32", "context": CONTEXT,
        "micro_batch": 1, "accumulate": ACCUMULATE, "step_limit": steps, "steps_completed": 0,
        "learning_rate": LEARNING_RATE, "gradient_clip": 1.0, "metrics": [],
        "receipt_sha256": receipt_sha,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    if schedule_sha is not None:
        report.update(schedule_sha256=schedule_sha, evaluation_steps=[0, *sorted(milestones)])
    write_final_report(report_path, report)
    try:
        runtime.configure()
        from dovis_lm.model import Decoder
        from torch.nn import functional as F

        torch = runtime.torch
        target = runtime.device
        report.update(status="running", device=str(target), torch=str(torch.__version__),
                      torch_cuda=torch.version.cuda)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(SEED)
            model = Decoder(PROFILES["10m"], CONTEXT).to(target)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, foreach=False, fused=False)

        def window_loss(tokens, start):
            sequence = torch.tensor(tokens[start:start + width],
                                    dtype=torch.long, device=target).unsqueeze(0)
            return F.cross_entropy(model(sequence[:, :-1]).flatten(0, 1), sequence[:, 1:].flatten())

        def dev_loss():
            model.eval()
            try:
                with torch.inference_mode():
                    losses = [float(window_loss(splits["dev"], start)) for start in dev_offsets]
            finally:
                model.train()
            if not all(math.isfinite(value) for value in losses):
                raise RuntimeError("Nonfinite development loss")
            return sum(losses) / len(dev_offsets), len(dev_offsets) * CONTEXT

        baseline, dev_tokens = dev_loss()
        report.update(dev_tokens=dev_tokens, metrics=[{"step": 0, "dev_loss": baseline}])
        interval_total = interval_steps = 0
        training_seconds = 0.0
        for step in range(1, steps + 1):
            began = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            for window in selected[(step - 1) * ACCUMULATE:step * ACCUMULATE]:
                loss = window_loss(splits["train"], window)
                value = float(loss.detach())
                if not math.isfinite(value) or value > max(10.0, 4 * math.log(VOCABULARY)):
                    raise RuntimeError(f"Invalid training loss at step {step}")
                (loss / ACCUMULATE).backward()
                interval_total += value
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True, foreach=False)
            optimizer.step()
            runtime.synchronize()
            training_seconds += time.perf_counter() - began
            report["steps_completed"] = step
            interval_steps += 1
            if step in milestones:
                heldout, _ = dev_loss()
                report["metrics"].append({"step": step, "train_loss": interval_total / (interval_steps * ACCUMULATE),
                                          "dev_loss": heldout})
                interval_total = interval_steps = 0
                write_final_report(report_path, report)

        checkpoint = output / "development-checkpoint.pt"
        pending = checkpoint.with_suffix(".tmp")
        try:
            torch.save({"format": "10m-korean-development-v1", "receipt_sha256": report["receipt_sha256"],
                        "seed": SEED, "steps": steps, "model": model.state_dict(),
                        "optimizer": optimizer.state_dict()}, pending)
            pending.rename(checkpoint)
        finally:
            pending.unlink(missing_ok=True)
        tokens = steps * ACCUMULATE * CONTEXT
        with checkpoint.open("rb") as stream:
            checkpoint_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        report.update(status="completed", elapsed_training_seconds=training_seconds, train_tokens=tokens,
                      train_tokens_per_second=tokens / training_seconds, checkpoint_sha256=checkpoint_hash)
        return report
    except BaseException as error:
        report.update(status="cancelled" if isinstance(error, KeyboardInterrupt) else "failed",
                      error=f"{type(error).__name__}: {error}")
        raise
    finally:
        write_final_report(report_path, report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prepared", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--steps", type=int, required=True)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--allocated-gpu", action="store_true")
    cli.add_argument("--schedule", type=Path, help="Frozen 128-step training order and held-out panel")
    cli.add_argument("--schedule-sha256", help="Digest obtained when approving the comparison schedule")
    opts = cli.parse_args()
    print(json.dumps(run(opts.prepared, opts.output, steps=opts.steps, device=opts.device,
                         allocated_gpu=opts.allocated_gpu, schedule_path=opts.schedule,
                         schedule_sha256=opts.schedule_sha256), indent=2))

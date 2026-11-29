"""No UI, model server, scheduler or SSH connection is started by this CLI."""
import argparse
from pathlib import Path
import sys

from .runtime import Runtime, validate_device


def parser():
    root = argparse.ArgumentParser(description="Single-device adapter for DoVIS's frozen scratch GRU")
    commands = root.add_subparsers(dest="command", required=True)
    for name in ("doctor", "benchmark", "train-native", "run", "resume"):
        command = commands.add_parser(name)
        command.add_argument("--device", default="cpu", help="cpu (default), cuda or cuda:N; allocation-local index")
        command.add_argument("--allocated-gpu", action="store_true",
                             help="Acknowledge running inside gpu-run/gpu-shell/gpu-submit; required for CUDA")
        if name == "doctor":
            command.add_argument("--output", default="runs/device-doctor.json")
        elif name == "resume":
            command.add_argument("run_path")
            command.add_argument("--output", default="runs")
            command.add_argument("--allow-device-change", action="store_true")
        else:
            command.add_argument("config")
            command.add_argument("--output", required=True)
        if name in {"benchmark", "train-native"}:
            command.add_argument("--language", default="ko", choices=("en", "ko", "ja", "es"))
            command.add_argument("--initialization-seed", type=int, default=7)
            command.add_argument("--native-training-seed", type=int, default=11)
        if name == "benchmark":
            command.add_argument("--warmup", type=int, default=2)
            command.add_argument("--steps", type=int, default=10)
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        validate_device(args.device, args.allocated_gpu)
        runtime = Runtime(args.device, allocated_gpu=args.allocated_gpu)
        if args.command == "doctor":
            with runtime.measure(args.output) as report:
                # Exercise GRU forward/backward, not just is_available()/a matmul.
                # CPU RNG isolation must not initialize unrelated CUDA devices.
                torch = runtime.torch
                with torch.device("cpu"), torch.random.fork_rng(devices=[]):
                    torch.random.default_generator.manual_seed(7)
                    gru = torch.nn.GRU(8, 16, batch_first=True)
                gru.to(runtime.device)
                inputs = torch.ones(2, 4, 8, device=runtime.device)
                loss = gru(inputs)[0].square().mean()
                loss.backward()
                report["gru_forward_backward_finite"] = bool(torch.isfinite(loss)) and all(
                    p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in gru.parameters())
                if not report["gru_forward_backward_finite"]:
                    raise RuntimeError("GRU smoke loss/gradients are nonfinite or gradients are missing")
            print(f"Saved: {args.output}")
            return 0
        from mutual_lab.config import ExperimentConfig
        from .backend import Backend
        from mutual_lab.cli import progress
        backend = Backend(runtime)
        config = ExperimentConfig.load(Path(args.run_path) / "config.json" if args.command == "resume" else args.config)
        if args.command == "benchmark":
            from .benchmark import benchmark
            benchmark(backend, config, args.output, language=args.language, warmup=args.warmup,
                      steps=args.steps, initialization_seed=args.initialization_seed,
                      training_seed=args.native_training_seed)
            path = args.output
        elif args.command == "train-native":
            path = backend.train_native(config, args.language, args.output,
                initialization_seed=args.initialization_seed, native_training_seed=args.native_training_seed,
                model_replica_id=config.model_replica_id if config.model_replica_id != "unassigned" else "r0",
                progress=progress)
        else:
            path = backend.run(config, args.output, resume_from=args.run_path if args.command == "resume" else None,
                allow_device_change=getattr(args, "allow_device_change", False), progress=progress)
        print(f"Saved: {path}")
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 130 if isinstance(exc, KeyboardInterrupt) or isinstance(exc.__cause__, KeyboardInterrupt) else 1


if __name__ == "__main__":
    raise SystemExit(main())

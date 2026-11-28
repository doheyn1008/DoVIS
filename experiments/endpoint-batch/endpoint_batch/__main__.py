import argparse
import json
from pathlib import Path
import sys

from .config import Settings, load_env
from .experiment import RunFailure, run_experiment, smoke


def main(argv=None):
    parser = argparse.ArgumentParser(description="CLI client for existing API/local endpoint experiments")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("validate", "run", "smoke"):
        command = commands.add_parser(name)
        command.add_argument("config")
        command.add_argument("--env-file")
        if name != "validate":
            command.add_argument("--output", default="runs/" + name)
    for name in ("plan", "batch"):
        command = commands.add_parser(name)
        command.add_argument("config")
        command.add_argument("--env-file")
        if name == "batch":
            command.add_argument("--directory", required=True)
            command.add_argument("--limit", type=int)
    status_command = commands.add_parser("status")
    status_command.add_argument("--directory", required=True)
    doctor_command = commands.add_parser("doctor")
    doctor_command.add_argument("--directory", required=True, help="Test the intended result filesystem")
    args = parser.parse_args(argv)
    try:
        if args.command == "doctor":
            from .preflight import doctor
            print(json.dumps(doctor(args.directory), indent=2))
            return 0
        if args.command == "status":
            from .batch import status
            print(json.dumps(status(args.directory), indent=2))
            return 0
        if args.env_file:
            load_env(args.env_file)
        settings = Settings.load(args.config)
        if args.command in {"plan", "batch"}:
            from .batch import plan, run_batch
            if args.command == "plan":
                print(json.dumps(plan(settings), indent=2))
                return 0
            result, interrupted = run_batch(settings, args.directory, args.limit)
            print(json.dumps(result, indent=2))
            return 130 if interrupted else 0 if result["all_completed"] else 1 if any(
                result["counts"][k] for k in ("failed", "timed_out", "interrupted")) else 2
        if args.command == "validate":
            if settings.batch:
                from .batch import Options
                Options.load(settings)
            print(json.dumps({"mode": "endpoint", "request_upper_bound": settings.experiment.request_upper_bound(),
                "request_limit": settings.experiment.max_requests, "routes": settings.routes,
                "external_evaluator": settings.external_evaluator,
                "gpu_verified": False}, indent=2))
            return 0 if settings.experiment.request_upper_bound() <= settings.experiment.max_requests else 1
        path = (smoke if args.command == "smoke" else run_experiment)(settings, args.output)
        print(json.dumps({"status": "completed", "path": str(path)}))
        return 0
    except RunFailure as exc:
        print(json.dumps({"status": "failed", "kind": exc.kind, "path": str(exc.run_path), "error": str(exc)}), file=sys.stderr)
        return 1
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())

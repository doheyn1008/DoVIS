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
    args = parser.parse_args(argv)
    try:
        if args.env_file:
            load_env(args.env_file)
        settings = Settings.load(args.config)
        if args.command == "validate":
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

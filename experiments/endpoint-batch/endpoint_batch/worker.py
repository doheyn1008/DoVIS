"""One isolated attempt. Inherited slot/unit descriptors stay open until exit."""
import signal
import sys
from pathlib import Path

from .batch import Options, read_json
from .client import EndpointFailure
from .config import Settings
from .coordination import atomic_json
from .experiment import RunFailure, run_experiment


def execute(directory):
    directory = Path(directory).resolve()
    spec = read_json(directory / "spec.json")
    context = spec["context"]
    identity = {k: context[k] for k in ("task_id", "attempt")}
    def interrupt(signum, frame):
        raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    def timed_out(signum, frame):
        raise EndpointFailure("timeout", "Attempt wall time limit reached", True)
    signal.signal(signal.SIGALRM, timed_out)
    try:
        settings = Settings.from_dict(spec["settings"])
        signal.setitimer(signal.ITIMER_REAL, Options.load(settings).unit_timeout_seconds)
        path = run_experiment(settings, directory / "runs", context)
        result = {**identity, "status": "completed", "retryable": False, "run_path": str(path.relative_to(directory))}
        code = 0
    except RunFailure as exc:
        status = "timed_out" if exc.kind == "timeout" else "interrupted" if exc.kind == "interrupted" else "failed"
        result = {**identity, "status": status, "retryable": exc.retryable, "error_kind": exc.kind,
                  "error": str(exc), "run_path": str(exc.run_path.relative_to(directory))}
        code = 130 if status == "interrupted" else 1
    except EndpointFailure as exc:
        result = {**identity, "status": "timed_out" if exc.kind == "timeout" else "failed",
                  "retryable": exc.retryable, "error_kind": exc.kind, "error": str(exc)}
        code = 1
    except (Exception, KeyboardInterrupt) as exc:
        interrupted = isinstance(exc, KeyboardInterrupt)
        result = {**identity, "status": "interrupted" if interrupted else "failed", "retryable": interrupted,
                  "error_kind": "interrupted" if interrupted else type(exc).__name__, "error": str(exc)}
        code = 130 if interrupted else 1
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    atomic_json(directory / "outcome.json", result)
    return code


if __name__ == "__main__":
    raise SystemExit(execute(sys.argv[1]))

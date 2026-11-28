"""Unit-boundary resume, bounded retries and process-safe shared concurrency slots."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time

from mutual_lab.languages import LANGUAGES
from mutual_lab.storage import now, revision

from .config import require
from .coordination import FileLock, atomic_json
from .experiment import provenance


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Options:
    languages: tuple[str, ...]
    repeats: int = 1
    seeds: tuple[int, ...] = ()
    max_concurrency: int = 1
    max_attempts: int = 2
    unit_timeout_seconds: float = 3600
    retry_delay_seconds: float = 1

    @classmethod
    def load(cls, settings):
        raw = dict(settings.batch)
        raw.setdefault("languages", [a.language for a in settings.experiment.agents])
        try:
            raw["languages"] = tuple(raw["languages"])
            if "seeds" in raw:
                raw["seeds"] = tuple(raw["seeds"])
            options = cls(**raw)
        except (TypeError, KeyError):
            raise ValueError("Invalid batch settings") from None
        require(len(options.languages) >= 2 and all(isinstance(l, str) and l in LANGUAGES for l in options.languages)
                and len(set(options.languages)) == len(options.languages), "Need unique supported batch languages")
        for name, lower, upper in (("repeats", 1, 1000), ("max_concurrency", 1, 16), ("max_attempts", 1, 5)):
            number = getattr(options, name)
            require(type(number) is int and lower <= number <= upper, "Invalid " + name)
        seeds = options.seeds or tuple((settings.experiment.seed + 104729 * r) % 2**32 for r in range(options.repeats))
        require(len(seeds) == options.repeats and all(type(s) is int and 0 <= s < 2**32 for s in seeds)
                and len(set(seeds)) == len(seeds), "Need one unique seed per repeat")
        for name, low, high in (("unit_timeout_seconds", .05, 604800), ("retry_delay_seconds", 0, 600)):
            number = getattr(options, name)
            require(type(number) in {int, float} and math.isfinite(number) and low <= number <= high, "Invalid " + name)
        return cls(**{**asdict(options), "seeds": seeds})


def plan(settings):
    options = Options.load(settings)
    identity = json.loads(json.dumps({"schema_version": 1, "settings": settings.to_dict(),
                "effective_batch_options": asdict(options), "provenance": provenance()}, allow_nan=False))
    experiment_id = digest(identity)
    tasks = []
    for repeat, pair in itertools.product(range(options.repeats), itertools.combinations(options.languages, 2)):
        unit = {"experiment_id": experiment_id, "languages": list(pair), "repeat": repeat, "seed": options.seeds[repeat]}
        unit["task_id"] = digest(unit)
        tasks.append(unit)
    return {"schema_version": 1, "experiment_id": experiment_id, "identity": identity, "tasks": tasks,
            "planned_requests_per_unit_upper_bound": settings.experiment.request_upper_bound(),
            "repeat_meaning": "Repeated fixed-weight context experiences, not independent monolingual model training"}


def initialize(settings, directory):
    expected = plan(settings)
    directory = Path(directory).resolve()
    # Fail before creating a batch on systems without the needed lock primitive.
    FileLock(directory / ".plan.lock")
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(directory / ".plan.lock", blocking=True):
        path = directory / "batch.json"
        if path.exists():
            require(read_json(path) == expected, "Batch configuration/source changed; use a new directory, do not mix results")
        else:
            atomic_json(path, expected)
            atomic_json(directory / "created.json", {"created_at": now(), "revision": revision(), "host": socket.gethostname()})
        (directory / "slots").mkdir(exist_ok=True)
        (directory / "units").mkdir(exist_ok=True)
    return directory, expected


def state_for(directory, task):
    path = directory / "units" / task["task_id"] / "state.json"
    if not path.exists():
        return {**task, "status": "pending", "history": []}
    state = read_json(path)
    require(all(state.get(k) == v for k, v in task.items()), "Unit identity mismatch")
    require(isinstance(state.get("history"), list), "Invalid unit history")
    require(state.get("status") in {"pending", "running", "completed", "failed", "timed_out", "interrupted"},
            "Invalid unit status")
    require(all(isinstance(e, dict) and e.get("attempt") == i and e.get("directory") == f"attempt-{i:04d}"
                for i, e in enumerate(state["history"], 1)), "Invalid attempt history")
    require(state["status"] == "pending" or state["history"], "Missing attempt history")
    return state


def save_state(unit_directory, state):
    state["updated_at"] = now()
    atomic_json(unit_directory / "state.json", state)


def checked_result(attempt_directory, task, number):
    result = read_json(attempt_directory / "outcome.json")
    require(result.get("task_id") == task["task_id"] and result.get("attempt") == number, "Outcome identity mismatch")
    require(result.get("status") in {"completed", "failed", "timed_out", "interrupted"}
            and type(result.get("retryable")) is bool, "Invalid outcome status")
    if result["status"] == "completed":
        run = (attempt_directory / result["run_path"]).resolve()
        require(run.is_relative_to(attempt_directory.resolve()), "Run path leaves attempt directory")
        summary_path = run / "summary.json"
        summary = read_json(summary_path)
        require(summary["status"] == "completed" and summary.get("context", {}).get("task_id") == task["task_id"]
                and summary["context"].get("attempt") == number, "Incomplete or mismatched experiment outcome")
        result["summary_sha256"] = hashlib.sha256(summary_path.read_bytes()).hexdigest()
    return result


def finish_attempt(unit_directory, state, result):
    entry = state["history"][-1]
    entry.update(result, finished_at=now())
    state.update(status=result["status"], retryable=result.get("retryable", False))
    save_state(unit_directory, state)


def verify_completed(unit_directory, task, state):
    entry = state["history"][-1]
    result = checked_result(unit_directory / entry["directory"], task, entry["attempt"])
    require(result["status"] == "completed" and result["summary_sha256"] == entry["summary_sha256"],
            "Completed result changed or is incomplete; refusing to silently skip it")


def supervise(settings, directory, task, state, slot, lock, options, stop):
    unit_directory = directory / "units" / task["task_id"]
    if state["status"] == "completed":
        verify_completed(unit_directory, task, state)
        return
    if state["status"] == "running":
        entry = state["history"][-1]
        attempt_directory = unit_directory / entry["directory"]
        # Holding the unit lock proves no cooperating parent OR inherited child
        # still owns this attempt. Adopt durable success after a parent crash.
        result = (checked_result(attempt_directory, task, entry["attempt"]) if (attempt_directory / "outcome.json").exists()
                  else {"status": "interrupted", "retryable": True, "error_kind": "owner_exited"})
        finish_attempt(unit_directory, state, result)
    while state["status"] != "completed" and len(state["history"]) < options.max_attempts:
        if state["status"] != "pending" and not state.get("retryable", False):
            break
        if stop.is_set():
            break
        if state["history"] and stop.wait(options.retry_delay_seconds):
            break
        number = len(state["history"]) + 1
        attempt_directory = unit_directory / f"attempt-{number:04d}"
        context = {**task, "attempt": number}
        unit_settings = settings.for_pair(task["languages"], task["seed"])
        specification = {"settings": unit_settings.to_dict(), "context": context}
        entry = {"attempt": number, "directory": attempt_directory.name, "status": "running", "started_at": now(),
                 "owner_pid": os.getpid(), "host": socket.gethostname()}
        state["history"].append(entry)
        state["status"] = "running"
        # Persist ownership before creating the directory: a crash in setup must
        # not leave an unrecorded attempt that blocks every later mkdir.
        save_state(unit_directory, state)
        attempt_directory.mkdir(exist_ok=False)
        atomic_json(attempt_directory / "spec.json", specification)
        started = time.monotonic()
        with (attempt_directory / "stdout.log").open("w") as stdout, (attempt_directory / "stderr.log").open("w") as stderr:
            child = subprocess.Popen([sys.executable, "-m", "endpoint_batch.worker", str(attempt_directory)],
                cwd=Path(__file__).resolve().parents[1], stdout=stdout, stderr=stderr,
                start_new_session=True, pass_fds=(slot.fd, lock.fd))
            entry["worker_pid"] = child.pid
            save_state(unit_directory, state)
            stopped = None
            try:
                while child.poll() is None:
                    if stop.is_set() or time.monotonic() - started >= options.unit_timeout_seconds:
                        stopped = "interrupted" if stop.is_set() else "timed_out"
                        child.terminate()
                        try:
                            child.wait(timeout=2)
                        except subprocess.TimeoutExpired:
                            child.kill()
                        break
                    time.sleep(.05)
            finally:
                child.wait()
        if stopped:
            result = {"status": stopped, "retryable": True, "error_kind": stopped, "exit_code": child.returncode}
        elif (attempt_directory / "outcome.json").exists():
            result = checked_result(attempt_directory, task, number)
            if result["status"] == "completed":
                require(child.returncode == 0, "Worker exited unsuccessfully despite completed outcome")
            result["exit_code"] = child.returncode
        else:
            result = {"status": "interrupted", "retryable": True, "error_kind": "missing_outcome", "exit_code": child.returncode}
        result["elapsed_seconds"] = time.monotonic() - started
        finish_attempt(unit_directory, state, result)
        if stopped == "interrupted":
            break


def run_batch(settings, directory, limit=None):
    require(limit is None or (type(limit) is int and limit >= 1), "limit must be positive")
    directory, descriptor = initialize(settings, directory)
    options = Options.load(settings)
    stop, count_lock = threading.Event(), threading.Lock()
    taken = 0
    previous = {}
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = signal.signal(sig, lambda signum, frame: stop.set())

    def drive():
        nonlocal taken
        while not stop.is_set():
            progressed = False
            for index in range(options.max_concurrency):
                with FileLock(directory / "slots" / f"{index}.lock") as slot:
                    if not slot.held:
                        continue
                    for task in descriptor["tasks"]:
                        unit_directory = directory / "units" / task["task_id"]
                        unit_directory.mkdir(exist_ok=True)
                        with FileLock(unit_directory / ".unit.lock") as lock:
                            if not lock.held:
                                continue
                            state = state_for(directory, task)
                            if state["status"] == "completed":
                                verify_completed(unit_directory, task, state)
                                continue
                            if (state["status"] != "running" and state["status"] != "pending"
                                    and (not state.get("retryable") or len(state["history"]) >= options.max_attempts)):
                                continue
                            with count_lock:
                                if limit is not None and taken >= limit:
                                    return
                                taken += 1
                            supervise(settings, directory, task, state, slot, lock, options, stop)
                            progressed = True
                            break
                    if progressed:
                        break
            if not progressed:
                return

    try:
        with ThreadPoolExecutor(max_workers=options.max_concurrency) as pool:
            futures = [pool.submit(drive) for _ in range(options.max_concurrency)]
            for future in futures:
                try:
                    future.result()
                except BaseException:
                    stop.set()
                    raise
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    return status(directory), stop.is_set()


def status(directory):
    directory = Path(directory).resolve()
    descriptor = read_json(directory / "batch.json")
    units = [state_for(directory, task) for task in descriptor["tasks"]]
    counts = {name: sum(u["status"] == name for u in units)
              for name in ("pending", "running", "completed", "failed", "timed_out", "interrupted")}
    return {"experiment_id": descriptor["experiment_id"], "directory": str(directory), "counts": counts,
            "units": units, "all_completed": counts["completed"] == len(units)}

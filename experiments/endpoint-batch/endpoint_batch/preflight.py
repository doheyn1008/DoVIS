"""Check client/filesystem requirements without contacting a model or GPU."""
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

from .config import require
from .coordination import FileLock, atomic_json


def doctor(directory):
    directory = Path(directory).resolve()
    FileLock(directory / ".probe")  # Capability check before creating output.
    directory.mkdir(parents=True, exist_ok=True)
    probe = """import fcntl,os,sys
fd=os.open(sys.argv[1],os.O_RDWR)
busy=False
try:
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        busy=True
finally:
    os.close(fd)
sys.exit(0 if busy == (sys.argv[2] == 'busy') else 1)
"""
    with tempfile.TemporaryDirectory(prefix="endpoint-doctor-", dir=directory) as temp:
        temporary = Path(temp)
        atomic_json(temporary / "probe.json", {"atomic_write": True})
        path = temporary / "ownership.lock"
        with FileLock(path) as lock:
            require(lock.held, "Could not acquire the test lock")
            try:
                blocked = subprocess.run([sys.executable, "-c", probe, str(path), "busy"],
                                         capture_output=True, timeout=10)
            except subprocess.SubprocessError:
                raise ValueError("Cross-process lock probe could not finish") from None
            require(blocked.returncode == 0, "Cross-process lock exclusion test failed")
        try:
            released = subprocess.run([sys.executable, "-c", probe, str(path), "free"],
                                      capture_output=True, timeout=10)
        except subprocess.SubprocessError:
            raise ValueError("Lock release probe could not finish") from None
        require(released.returncode == 0, "Lock release test failed")
    return {"python": platform.python_version(), "platform": platform.system(), "directory": str(directory),
        "atomic_rename_and_fsync": "passed", "same_host_process_lock_exclusion": "passed",
        "lock_release": "passed", "cross_host_file_locking": "not_verified",
        "model_server_contacted": False, "gpu_compatibility_verified": False}

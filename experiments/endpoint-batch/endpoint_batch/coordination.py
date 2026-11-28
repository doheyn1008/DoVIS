"""POSIX advisory locks with inherited ownership, and durable atomic JSON."""
import json
import os
from pathlib import Path
import uuid


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False, indent=2) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        temporary.unlink(missing_ok=True)


class FileLock:
    """Never unlink lock files. Closing, not LOCK_UN, preserves inherited locks."""
    def __init__(self, path, blocking=False):
        try:
            import fcntl
        except ImportError:
            raise ValueError("Batch execution requires POSIX flock support; standalone clients remain available") from None
        self.path, self.blocking, self.fcntl, self.fd = Path(path), blocking, fcntl, None

    def __enter__(self):
        self.fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            self.fcntl.flock(self.fd, self.fcntl.LOCK_EX | (0 if self.blocking else self.fcntl.LOCK_NB))
        except BlockingIOError:
            os.close(self.fd)
            self.fd = None
        except BaseException:
            os.close(self.fd)
            self.fd = None
            raise
        return self

    def __exit__(self, *args):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    @property
    def held(self):
        return self.fd is not None

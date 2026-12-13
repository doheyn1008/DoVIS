"""Shared formats for locked inputs, JSONL files and independent outputs."""

from contextlib import contextmanager
import gzip
import hashlib
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile, TemporaryDirectory
import unicodedata
from urllib.parse import urlsplit


LANGUAGES = ("ko", "ja", "en", "es")
SHA256 = re.compile(r"[0-9a-f]{64}")
MAX_ROW_BYTES = 256 * 1024


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require_sha(value, label):
    if not isinstance(value, str) or not SHA256.fullmatch(value):
        raise ValueError(f"{label} must be a lowercase SHA256")
    return value


def verify(path, expected):
    if file_sha(path) != require_sha(expected, str(path)):
        raise ValueError(f"SHA256 mismatch: {path}")


def child(root, relative):
    if not isinstance(relative, str) or not relative:
        raise ValueError("Expected a relative input path")
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unconfined path: {relative}")
    resolved = (root / relative).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"Unconfined path: {relative}")
    return resolved


@contextmanager
def locked_stream(path, expected):
    """Hash the same file descriptor before and after a successful read."""
    expected = require_sha(expected, str(path))
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA256 mismatch: {path}")
        stream.seek(0)
        yield stream
        stream.seek(0)
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Input changed while reading: {path}")


def jsonl(stream, label):
    count = 0
    while line := stream.readline(MAX_ROW_BYTES + 1):
        count += 1
        if len(line) > MAX_ROW_BYTES:
            raise ValueError(f"Oversized row {label}:{count}")
        try:
            yield json.loads(line.decode("utf-8", errors="strict"))
        except (UnicodeError, ValueError) as error:
            raise ValueError(f"Invalid JSONL {label}:{count}") from error


def locked_jsonl(path, expected):
    with locked_stream(path, expected) as stream:
        if path.suffix == ".gz":
            with gzip.GzipFile(fileobj=stream) as decoded:
                yield from jsonl(decoded, str(path))
        else:
            yield from jsonl(stream, str(path))


def line_json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def write_json(path, value):
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        pending = Path(stream.name)
        try:
            stream.write(json_bytes(value))
        except BaseException:
            stream.close()
            pending.unlink(missing_ok=True)
            raise
    try:
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


@contextmanager
def fresh_dir(path):
    path = path.absolute()
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".study-", dir=path.parent) as tmp:
        stage = Path(tmp) / "data"
        stage.mkdir()
        yield stage
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
        stage.rename(path)


def text_field(row, key):
    value = row.get(key) if isinstance(row, dict) else None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing or invalid {key}")
    return value


def source_host(url):
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname or parts.username or parts.password or parts.port not in (None, 443):
        raise ValueError("Expected an HTTPS source or license reference without embedded credentials")
    return parts.hostname


def normalized(text):
    return unicodedata.normalize("NFC", "\n".join(" ".join(line.split()) for line in text.splitlines())).strip()


def lexical(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())

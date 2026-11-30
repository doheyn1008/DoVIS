"""Validate a locally reviewed corpus manifest without downloading any data."""

import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unicodedata

from .language_content import ContentCheck


LANGUAGES = {"ko", "ja", "en", "es"}
SPLITS = {"train", "dev", "test"}
SHA256 = re.compile(r"[0-9a-f]{64}")


def _text(record, field, location):
    value = record.get(field) if isinstance(record, dict) else None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{location}: missing or invalid {field}")
    return value


def audit(manifest: Path, *, language_reference: Path | None = None):
    manifest = manifest.resolve(strict=True)
    raw = manifest.read_bytes()
    plan = json.loads(raw)
    if (not isinstance(plan, dict) or type(plan.get("schema_version")) is not int
            or plan["schema_version"] != 1):
        raise ValueError("Expected corpus manifest schema version 1")
    sources, shards = plan.get("sources"), plan.get("shards")
    if not isinstance(sources, list) or not isinstance(shards, list) or not shards:
        raise ValueError("A corpus manifest needs sources and at least one shard")

    registry = {}
    for source in sources:
        identifier = _text(source, "id", "source")
        _text(source, "reference", "source")
        _text(source, "license", "source")
        allowed = source.get("allowed_splits")
        if (identifier in registry or source.get("rights_review") != "approved"
                or not isinstance(allowed, list) or not allowed
                or any(not isinstance(split, str) or split not in SPLITS for split in allowed)):
            raise ValueError(f"Invalid or unapproved source {identifier}")
        registry[identifier] = set(allowed)

    content_check = ContentCheck(language_reference) if language_reference is not None else None
    opened, documents, texts, groups = set(), set(), set(), {}
    verified = []
    for shard in shards:
        name = _text(shard, "path", "shard")
        language = _text(shard, "language", name)
        split = _text(shard, "split", name)
        source = _text(shard, "source_id", name)
        expected = _text(shard, "sha256", name)
        if (language not in LANGUAGES or split not in registry.get(source, set())
                or shard.get("language_review") != "approved" or not SHA256.fullmatch(expected)):
            raise ValueError(f"{name}: invalid or unapproved shard metadata")
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"{name}: expected a relative shard path")
        path = (manifest.parent / relative).resolve(strict=True)
        if not path.is_relative_to(manifest.parent) or not path.is_file() or path in opened:
            raise ValueError(f"{name}: escaped, invalid or repeated shard path")
        opened.add(path)

        digest = hashlib.sha256()
        count = text_bytes = 0
        with path.open("rb") as stream:
            for index, line in enumerate(stream, 1):
                digest.update(line)
                location = f"{name}:{index}"
                try:
                    record = json.loads(line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as error:
                    raise ValueError(f"{location}: invalid UTF-8 JSONL record") from error
                identifier = _text(record, "id", location)
                family = _text(record, "family", location)
                value = _text(record, "text", location)
                if _text(record, "language", location) != language:
                    raise ValueError(f"{location}: declared language differs from the shard")
                if content_check is not None:
                    content_check.require(value, language, location)
                normalized = unicodedata.normalize("NFC", " ".join(value.casefold().split()))
                text_hash = hashlib.sha256(normalized.encode("utf-8")).digest()
                if identifier in documents or text_hash in texts:
                    raise ValueError(f"{location}: repeated document or exact normalized text")
                if groups.setdefault(family, (language, split)) != (language, split):
                    raise ValueError(f"{location}: family crosses a language or split")
                documents.add(identifier)
                texts.add(text_hash)
                count += 1
                text_bytes += len(value.encode("utf-8"))
        if not count or digest.hexdigest() != expected:
            raise ValueError(f"{name}: empty shard or SHA256 mismatch")
        verified.append({"path": name, "language": language, "split": split, "source_id": source,
                         "sha256": expected, "documents": count, "text_utf8_bytes": text_bytes})
    return {"schema_version": 1, "kind": "corpus_manifest_audit",
            "language_content_check": content_check.evidence if content_check else "not_run",
            "manifest_sha256": hashlib.sha256(raw).hexdigest(), "shards": verified}


def _sync_file(stream):
    stream.flush()
    os.fsync(stream.fileno())


def _sync_directory(path):
    if os.name == "posix":
        descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def prepare_tokenizer_input(manifest: Path, language: str, destination: Path, *, language_reference: Path):
    """Screen training text and publish the input and receipt as one directory."""
    manifest = manifest.resolve(strict=True)
    inventory = audit(manifest)
    sources = [shard for shard in inventory["shards"]
               if shard["language"] == language and shard["split"] == "train"]
    if not sources:
        raise ValueError(f"No approved training shards for {language}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    content_check = ContentCheck(language_reference)
    text_digest = hashlib.sha256()
    count = 0

    with TemporaryDirectory(prefix=".dovis-tokenizer-", dir=destination.parent) as temporary:
        staged = Path(temporary)
        with (staged / "input.txt").open("xb") as output:
            for shard in sources:
                path = (manifest.parent / shard["path"]).resolve(strict=True)
                if not path.is_relative_to(manifest.parent):
                    raise ValueError(f"{shard['path']}: shard path changed after audit")
                shard_digest = hashlib.sha256()
                with path.open("rb") as stream:
                    for index, line in enumerate(stream, 1):
                        shard_digest.update(line)
                        row = json.loads(line.decode("utf-8"))
                        content_check.require(row["text"], language, f"{shard['path']}:{index}")
                        text = unicodedata.normalize("NFC", " ".join(row["text"].split()))
                        encoded = (text + "\n").encode("utf-8")
                        text_digest.update(encoded)
                        output.write(encoded)
                        count += 1
                if shard_digest.hexdigest() != shard["sha256"]:
                    raise ValueError(f"{shard['path']}: shard bytes changed after audit")
            _sync_file(output)

        receipt = {"schema_version": 1, "kind": "tokenizer_training_input",
                   "language": language, "split": "train", "documents": count,
                   "manifest_sha256": inventory["manifest_sha256"], "input_file": "input.txt",
                   "input_sha256": text_digest.hexdigest(), "source_shards": sources,
                   "language_content_check": content_check.evidence}
        with (staged / "receipt.json").open("x", encoding="utf-8") as stream:
            json.dump(receipt, stream, ensure_ascii=False, indent=2)
            _sync_file(stream)
        _sync_directory(staged)
        if os.path.lexists(destination):
            raise FileExistsError(destination)
        # Both files are complete. A concurrent publisher's populated directory cannot be replaced.
        os.rename(staged, destination)
        _sync_directory(destination.parent)
        return receipt

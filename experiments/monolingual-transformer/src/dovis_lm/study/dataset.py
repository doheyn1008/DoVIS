"""Disk-backed monolingual corpus admission and protected-set decontamination."""

from collections import Counter
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import unicodedata
import zlib

from .common import (LANGUAGES, child, digest, file_sha, fresh_dir, lexical, line_json, locked_jsonl,
                     normalized, require_sha, source_host, text_field, verify, write_json)
from .evaluation import load_items, protected_texts


LICENSES = {"CC-BY-4.0", "CC-BY-SA-4.0", "CC0-1.0", "PUBLIC-DOMAIN-REVIEWED"}
PII = re.compile(r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}|\b\d{3}[- ]\d{3,4}[- ]\d{4}\b")
BREAKS = re.compile(r"\n|[.!?。！？]+\s*")
MIN_PROTECTED = 12
SHINGLE = 8
MAX_DOCUMENT = 24_000
MAX_SEGMENT = 2400
MAX_LANG_SPAN = 128
SHARD_ROWS = 2000
LID_176_FTZ_SHA256 = "8f3472cfe8738a7b6099e8e999c3cbfae0dcd15696aac7d7738a8039db603e83"


class FastText:
    """A separate, hash-checked corpus detector. No detector state reaches a research model."""

    def __init__(self, path, sha):
        verify(path, sha)
        import fasttext

        self.model = fasttext.load_model(str(path))
        verify(path, sha)
        self.evidence = {"detector": "fastText-lid", "model_sha256": sha, "fixture": False}

    def predict(self, texts):
        labels, probabilities = self.model.predict(list(texts), k=2)
        results = []
        for names, scores in zip(labels, probabilities, strict=True):
            if not len(names) or not len(scores):
                results.append(("", 0.0, 1.0))
                continue
            winner = float(scores[0])
            if len(scores) > 1:
                runner_up = float(scores[1])
            elif self.evidence["model_sha256"] == LID_176_FTZ_SHA256 and math.isfinite(winner):
                # The pinned detection model normalizes class scores. Bound an omitted
                # class by the remaining probability mass with slack for rounding.
                runner_up = max(0.0, 1.001 - winner)
            else:
                runner_up = 1.0
            results.append((str(names[0]).removeprefix("__label__"), winner, runner_up))
        return results


def _source_rows(manifest_path, expected):
    require_sha(expected, "release manifest")
    raw = manifest_path.read_bytes()
    if digest(raw) != expected:
        raise ValueError("Corpus release manifest SHA256 mismatch")
    spec = json.loads(raw)
    if spec.get("version") != 1 or spec.get("purpose") not in ("research", "synthetic-fixture"):
        raise ValueError("Unsupported corpus release manifest")
    specs = spec.get("shards")
    if not isinstance(specs, list) or not specs:
        raise ValueError("At least one approved shard is required")
    seen = set()
    shards = []
    for row in specs:
        identifier = text_field(row, "id")
        lang = row.get("language")
        url = text_field(row, "origin")
        basis = text_field(row, "review")
        license_url = text_field(row, "license_url")
        reference_hosts = row.get("reference_hosts")
        if (identifier in seen or lang not in LANGUAGES or row.get("license") not in LICENSES
                or row.get("training_approved") is not True or not isinstance(reference_hosts, list)
                or not reference_hosts or not all(isinstance(host, str) and re.fullmatch(r"[a-z0-9.-]+", host)
                                                 for host in reference_hosts)):
            raise ValueError(f"Missing source clearance or unsupported source: {identifier}")
        source_host(url)
        source_host(license_url)
        seen.add(identifier)
        shards.append({**row, "path": child(manifest_path.parent, row.get("path")),
                       "sha256": require_sha(row.get("sha256"), identifier), "review": basis})
    protected = spec.get("protected")
    if not isinstance(protected, dict):
        raise ValueError("A separately locked protected evaluation bundle is required")
    protected_path = child(manifest_path.parent, protected.get("path"))
    protected_sha = require_sha(protected.get("sha256"), "protected bundle")
    paths = {row["path"] for row in shards}
    if len(paths) != len(shards) or protected_path in paths:
        raise ValueError("Training and protected paths must be distinct")
    return spec["purpose"], sorted(shards, key=lambda row: row["id"]), protected_path, protected_sha


def _identity(row):
    identifier = text_field(row, "id")
    reference = text_field(row, "reference")
    revision = text_field(row, "revision")
    groups = row.get("groups")
    if (row.get("split", "train") != "train" or not isinstance(groups, list) or not groups
            or any(not isinstance(x, str) or ":" not in x or len(x) > 160 for x in groups)
            or len(groups) != len(set(groups))):
        raise ValueError(f"Invalid training identity or missing lineage for {identifier}")
    return identifier, reference, revision, groups


def _allowed_script(text, language):
    names = [unicodedata.name(c, "") for c in unicodedata.normalize("NFKC", text) if c.isalpha()]
    if language == "ko":
        return bool(names) and all(name.startswith("HANGUL") for name in names)
    if language == "ja":
        allowed = ("HIRAGANA", "KATAKANA", "CJK UNIFIED IDEOGRAPH", "CJK COMPATIBILITY IDEOGRAPH",
                   "IDEOGRAPHIC ITERATION MARK")
        return any(name.startswith(("HIRAGANA", "KATAKANA")) for name in names) and all(
            name.startswith(allowed) for name in names)
    return bool(names) and all(name.startswith("LATIN") for name in names)


def _spans(text):
    for sentence in BREAKS.split(text):
        sentence = sentence.strip()
        if sum(c.isalpha() for c in sentence) < 12:
            continue
        for start in range(0, len(sentence), MAX_LANG_SPAN // 2):
            yield sentence[start:start + MAX_LANG_SPAN]
            if start + MAX_LANG_SPAN >= len(sentence):
                break


def admit_text(text, language, detector):
    if (len(text) > MAX_DOCUMENT or len(lexical(text)) < 40 or PII.search(text)
            or any(unicodedata.category(c) in ("Cc", "Cf", "Cs") and c not in "\n\t\r" for c in text)):
        return "text_or_privacy"
    if not _allowed_script(text, language):
        return "script"
    samples = [" ".join(text[:MAX_SEGMENT].split())]
    samples.extend(span for span in _spans(text) if len(lexical(span)) >= 12)
    result = detector.predict(samples)
    if len(result) != len(samples):
        raise ValueError("Language detector omitted spans")
    for label, score, runner_up in result:
        if (label != language or not all(math.isfinite(x) and 0 <= x <= 1.001 for x in (score, runner_up))
                or score < 0.9 or score - runner_up < 0.2):
            return "language"
    return None


def _shingles(value):
    return {hashlib.blake2b(value[i:i + SHINGLE].encode("utf-8"), digest_size=12).digest()
            for i in range(len(value) - SHINGLE + 1)}


def _index(connection):
    connection.executescript("""
        CREATE TABLE family (name TEXT PRIMARY KEY, mask INTEGER NOT NULL) WITHOUT ROWID;
        CREATE TABLE ids (id TEXT PRIMARY KEY) WITHOUT ROWID;
        CREATE TABLE doc (id INTEGER PRIMARY KEY, digest TEXT UNIQUE, protected INTEGER, size INTEGER, packed BLOB);
        CREATE TABLE post (term BLOB, protected INTEGER, doc INTEGER, PRIMARY KEY (term, protected, doc)) WITHOUT ROWID;
        CREATE TEMP TABLE probe (term BLOB PRIMARY KEY) WITHOUT ROWID;
    """)


def _prefix(terms):
    # At Jaccard >= 4/5, the first common term in a shared total ordering
    # must be in both prefixes or the required overlap cannot be reached.
    return sorted(terms)[:len(terms) - (4 * len(terms) + 4) // 5 + 1]


def _register(connection, value, protected, terms=None):
    raw = value.encode("utf-8")
    terms = _shingles(value) if terms is None else terms
    packed = None if protected else zlib.compress(raw, level=1)
    row = connection.execute("INSERT OR IGNORE INTO doc(digest, protected, size, packed) VALUES (?, ?, ?, ?)",
                             (digest(raw), int(protected), len(terms), packed))
    if row.rowcount:
        indexed = terms if protected else _prefix(terms)
        connection.executemany("INSERT INTO post VALUES (?, ?, ?)",
                               ((term, int(protected), row.lastrowid) for term in indexed))


def _overlap(connection, value, terms=None, *, check_train=True):
    hit = connection.execute("SELECT protected FROM doc WHERE digest=?",
                             (digest(value.encode("utf-8")),)).fetchone()
    if hit:
        return "protected_overlap" if hit[0] else "duplicate"
    terms = _shingles(value) if terms is None else terms
    connection.execute("DELETE FROM probe")
    connection.executemany("INSERT INTO probe VALUES (?)", ((term,) for term in terms))
    hit = connection.execute("""
        SELECT doc.id FROM probe CROSS JOIN post ON post.term = probe.term JOIN doc ON doc.id = post.doc
        WHERE post.protected = 1 GROUP BY doc.id HAVING 5 * COUNT(*) >= 4 * doc.size LIMIT 1
    """).fetchone()
    if hit:
        return "protected_overlap"
    if not check_train:
        return None
    connection.execute("DELETE FROM probe")
    connection.executemany("INSERT INTO probe VALUES (?)", ((term,) for term in _prefix(terms)))
    candidates = connection.execute("""
        SELECT doc.packed, doc.size FROM probe CROSS JOIN post ON post.term = probe.term JOIN doc ON doc.id = post.doc
        WHERE post.protected = 0 AND 5 * doc.size >= 4 * ? AND 5 * ? >= 4 * doc.size GROUP BY doc.id
    """, (len(terms), len(terms)))
    for packed, size in candidates:
        other = _shingles(zlib.decompress(packed).decode("utf-8"))
        overlap = len(terms.intersection(other))
        if 5 * overlap >= 4 * (len(terms) + size - overlap):
            return "near_duplicate"
    return None


class Shards:
    def __init__(self, directory, stack):
        self.directory = directory
        self.stack = stack
        self.streams = {}
        self.entries = []
        self.counts = Counter()

    def add(self, language, row):
        if self.counts[language] % SHARD_ROWS == 0:
            if language in self.streams:
                self.streams[language].close()
            name = f"train-{language}-{self.counts[language] // SHARD_ROWS:05d}.jsonl"
            self.streams[language] = self.stack.enter_context((self.directory / name).open("x", encoding="utf-8", newline="\n"))
            self.entries.append({"language": language, "path": name, "split": "train", "documents": 0})
        self.streams[language].write(line_json(row))
        self.counts[language] += 1
        next(entry for entry in reversed(self.entries) if entry["language"] == language)["documents"] += 1


def index_protected(connection, protected):
    _index(connection)
    for item in protected:
        connection.execute("INSERT OR REPLACE INTO family VALUES (?, ?)", (item["family"], 16))
        for raw in protected_texts(item):
            value = lexical(raw)
            if len(value) >= MIN_PROTECTED:
                _register(connection, value, True)
            for start in range(0, len(value) - 63, 32):
                _register(connection, value[start:start + 64], True)


def _prepare(connection, shards, protected):
    index_protected(connection, protected)
    for shard in shards:
        language = shard["language"]
        mask = 1 << LANGUAGES.index(language)
        for row in locked_jsonl(shard["path"], shard["sha256"]):
            identifier, reference, _, groups = _identity(row)
            if source_host(reference) not in shard["reference_hosts"]:
                raise ValueError(f"Document {identifier} has a reference outside its source clearance")
            try:
                connection.execute("INSERT INTO ids VALUES (?)", (identifier,))
            except sqlite3.IntegrityError as exc:
                raise ValueError(f"Repeated corpus document id: {identifier}") from exc
            if row.get("language") != language:
                continue
            connection.executemany("""
                INSERT INTO family VALUES (?, ?) ON CONFLICT(name) DO UPDATE SET mask=mask | excluded.mask
            """, ((group, mask) for group in groups))
        connection.commit()


def _filter(connection, row, language, detector):
    _, _, _, groups = _identity(row)
    if row.get("language") != language:
        return None, "declared_language"
    mask = 1 << LANGUAGES.index(language)
    for group in groups:
        owner = connection.execute("SELECT mask FROM family WHERE name=?", (group,)).fetchone()[0]
        if owner != mask:
            return None, "protected_family" if owner & 16 else "cross_language_family"
    raw = text_field(row, "text")
    if any(unicodedata.category(c) in ("Cc", "Cf", "Cs") and c not in "\n\t\r" for c in raw):
        return None, "text_or_privacy"
    cleaned = normalized(raw)
    reason = admit_text(cleaned, language, detector)
    if reason is None:
        value = lexical(cleaned)
        terms = _shingles(value)
        reason = _overlap(connection, value, terms)
        if reason is None:
            _register(connection, value, False, terms)
    return cleaned, reason


def prepare(manifest_path, expected_sha, detector, output):
    purpose, shards, protected_path, protected_sha = _source_rows(manifest_path, expected_sha)
    if not isinstance(detector.evidence, dict) or detector.evidence.get("fixture") is not (purpose == "synthetic-fixture"):
        raise ValueError("Detector scope disagrees with corpus purpose")
    protected = load_items(protected_path, protected_sha)
    with fresh_dir(output) as stage:
        database = stage / "index.sqlite"
        connection = sqlite3.connect(database)
        decisions = {}
        try:
            _prepare(connection, shards, protected)
            with ExitStack() as stack:
                writer = Shards(stage, stack)
                for shard in shards:
                    counts = decisions.setdefault(shard["id"], Counter())
                    for row in locked_jsonl(shard["path"], shard["sha256"]):
                        cleaned, rejected = _filter(connection, row, shard["language"], detector)
                        if rejected:
                            counts[rejected] += 1
                            continue
                        identifier, reference, revision, groups = _identity(row)
                        writer.add(shard["language"], {"id": identifier, "source": shard["id"], "text": cleaned,
                                   "language": shard["language"], "reference": reference, "revision": revision,
                                   "groups": groups, "text_sha256": digest(cleaned.encode("utf-8"))})
                        counts["accepted"] += 1
                    connection.commit()
        finally:
            connection.close()
        database.unlink()
        if not writer.entries:
            raise ValueError("No corpus documents passed admission")
        for row in writer.entries:
            row["sha256"] = file_sha(stage / row["path"])
        report = {"format": "dovis-train-corpus-v1", "purpose": purpose, "manifest_sha256": expected_sha,
                  "protected_sha256": protected_sha, "protected_items": len(protected),
                  "detector": detector.evidence, "thresholds": {"confidence": 0.9, "margin": 0.2,
                      "protected_shingle_coverage": 0.8, "protected_window": 64, "protected_window_stride": 32,
                      "train_shingle_jaccard": 0.8, "shingle_characters": SHINGLE},
                  "sources": [{key: row[key] for key in ("id", "origin", "reference_hosts", "license", "license_url",
                                                        "review", "sha256", "language")} for row in shards],
                  "decisions": decisions, "shards": writer.entries}
        write_json(stage / "corpus-receipt.json", report)
    return report

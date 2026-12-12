"""Freeze the block order and development panel for the Korean 128-step comparison."""

from argparse import ArgumentParser
from array import array
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import unicodedata
import random
import sys

from prepare_pilot import ACCUMULATE, CONTEXT
from dovis_lm.corpus import audit

STEPS = (8, 32, 64, 128)
TOPICS = ("생활", "교통", "문화", "자연")
SEED = 17
WIDTH = CONTEXT + 1
MAX_TRAIN_FAMILY_BLOCKS = (STEPS[-1] * ACCUMULATE) // 50
DEV_PER_TOPIC = 16


def fingerprint(raw):
    return hashlib.sha256(raw).hexdigest()


def make_blocks(manifest, shards, model, prepared, split, topics):
    encoded = array("H")
    blocks = []
    family = None
    start = 0
    seen_families = set()

    def finish_group():
        if family is not None:
            blocks.extend((offset, family, topics[family])
                          for offset in range(start, len(encoded) - WIDTH + 1, WIDTH))

    for shard in shards:
        if shard["split"] != split:
            continue
        path = (manifest.parent / shard["path"]).resolve(strict=True)
        if not path.is_relative_to(manifest.parent):
            raise ValueError("Shard escaped the approved manifest directory")
        raw = path.read_bytes()
        if fingerprint(raw) != shard["sha256"]:
            raise ValueError("A shard changed after its audit")
        for line in raw.splitlines():
            row = json.loads(line)
            if row["family"] != family:
                finish_group()
                family = row["family"]
                if family in seen_families or topics.get(family) not in TOPICS:
                    raise ValueError("Families must be contiguous and assigned to a known topic")
                seen_families.add(family)
                start = len(encoded)
            text = unicodedata.normalize("NFC", " ".join(row["text"].split()))
            encoded.extend(model.encode(text, out_type=int, add_eos=True))
    finish_group()
    if sys.byteorder != "little":
        encoded.byteswap()
    if encoded.tobytes() != (prepared / f"{split}.u16").read_bytes():
        raise ValueError(f"{split} block provenance disagrees with the published token stream")
    return blocks


def choose(train, dev):
    rng = random.Random(SEED)
    candidates = list(train)
    rng.shuffle(candidates)
    selected = []
    family_counts = Counter()
    for block in candidates:
        family = block[1]
        if family_counts[family] < MAX_TRAIN_FAMILY_BLOCKS:
            selected.append(block)
            family_counts[family] += 1
        if len(selected) == STEPS[-1] * ACCUMULATE:
            break
    if len(selected) != STEPS[-1] * ACCUMULATE:
        raise ValueError("Insufficient unique training blocks under the family cap")

    groups = defaultdict(list)
    for row in dev:
        groups[row[2]].append(row)
    panel = []
    for topic in TOPICS:
        candidates = list(groups[topic])
        rng.shuffle(candidates)
        family_counts = Counter()
        chosen = []
        for block in candidates:
            family = block[1]
            if family_counts[family] < 2:
                chosen.append(block)
                family_counts[family] += 1
            if len(chosen) == DEV_PER_TOPIC:
                break
        if len(chosen) != DEV_PER_TOPIC:
            raise ValueError(f"Insufficient held-out blocks for topic {topic}")
        panel.extend(chosen)
    return selected, panel


def create_schedule(manifest, reference, prepared, topics_path, output):
    import sentencepiece
    from run_pilot import load_tokens

    manifest = manifest.resolve(strict=True)
    inventory = audit(manifest, language_reference=reference)
    raw_receipt = (prepared / "pilot-receipt.json").read_bytes()
    receipt = json.loads(raw_receipt)
    if receipt["manifest_sha256"] != inventory["manifest_sha256"] or receipt["max_steps"] < STEPS[-1]:
        raise ValueError("Prepared data does not match an audited comparison manifest")
    load_tokens(prepared, receipt)
    model_raw = (prepared / "tokenizer.model").read_bytes()
    if fingerprint(model_raw) != receipt["tokenizer_sha256"]:
        raise ValueError("Tokenizer changed after preparation")
    topics_raw = topics_path.read_bytes()
    topics = json.loads(topics_raw)
    model = sentencepiece.SentencePieceProcessor(model_proto=model_raw)
    groups = {split: make_blocks(manifest, inventory["shards"], model, prepared, split, topics)
              for split in ("train", "dev")}
    train, dev = choose(groups["train"], groups["dev"])
    schedule = {
        "schema_version": 1, "receipt_sha256": fingerprint(raw_receipt),
        "family_topics_sha256": fingerprint(topics_raw), "checkpoints": list(STEPS),
        "context": CONTEXT, "accumulate": ACCUMULATE, "seed": SEED,
        "available_blocks": {k: len(v) for k, v in groups.items()},
        "train": train, "dev": dev,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(schedule, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return schedule


def load_schedule(path, receipt_sha, train_size, dev_size, *, expected_sha256):
    raw = path.read_bytes()
    actual_sha = fingerprint(raw)
    if actual_sha != expected_sha256:
        raise ValueError("Comparison schedule SHA256 differs from its approved digest")
    spec = json.loads(raw)
    if (spec.get("schema_version") != 1 or spec.get("receipt_sha256") != receipt_sha
            or spec.get("checkpoints") != list(STEPS) or spec.get("seed") != SEED
            or spec.get("context") != CONTEXT or spec.get("accumulate") != ACCUMULATE):
        raise ValueError("Comparison schedule metadata disagrees with the pilot")
    for split, size, limit, family_cap in (
        ("train", train_size, STEPS[-1] * ACCUMULATE, MAX_TRAIN_FAMILY_BLOCKS),
        ("dev", dev_size, DEV_PER_TOPIC * len(TOPICS), 2),
    ):
        rows = spec.get(split)
        if not isinstance(rows, list) or len(rows) != limit or any(
            not isinstance(row, list) or len(row) != 3 or type(row[0]) is not int
            or row[0] < 0 or row[0] + WIDTH > size
            or not isinstance(row[1], str) or not row[1] or row[2] not in TOPICS for row in rows
        ):
            raise ValueError(f"Invalid {split} block in comparison schedule")
        offsets = sorted(row[0] for row in rows)
        if any(b - a < WIDTH for a, b in zip(offsets, offsets[1:])):
            raise ValueError(f"Overlapping {split} blocks in comparison schedule")
        if max(Counter(row[1] for row in rows).values()) > family_cap:
            raise ValueError(f"Exceeded {split} document family cap")
        if len({(row[1], row[2]) for row in rows}) != len({row[1] for row in rows}):
            raise ValueError(f"Inconsistent {split} topic for a document family")
    if ({row[1] for row in spec["train"]} & {row[1] for row in spec["dev"]}
            or Counter(row[2] for row in spec["dev"]) != dict.fromkeys(TOPICS, DEV_PER_TOPIC)):
        raise ValueError("Comparison schedule mixes split families or unbalances the development panel")
    return spec, actual_sha


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--manifest", type=Path, required=True)
    cli.add_argument("--language-reference", type=Path, required=True)
    cli.add_argument("--prepared", type=Path, required=True)
    cli.add_argument("--family-topics", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    result = create_schedule(args.manifest, args.language_reference, args.prepared, args.family_topics, args.output)
    print(result["available_blocks"], "selected", len(result["train"]), len(result["dev"]))

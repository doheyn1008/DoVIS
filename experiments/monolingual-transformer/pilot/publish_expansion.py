"""Admit verified Korean prose with fixed document-family roles and source evidence."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from collect_expansion import reject

TERMS = "https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use"
LICENSE = "https://creativecommons.org/licenses/by-sa/4.0/"
TOPICS = ("생활", "교통", "문화", "자연")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def rank(tag, value):
    return digest(f"{tag}:17:{value}".encode("utf-8"))


def load_pages(paths):
    groups = {}
    source_hashes = {}
    for path in paths:
        key = f"{path.name}/{path.parent.name}"
        if key in source_hashes:
            raise ValueError(f"Repeated collection snapshot identity: {key}")
        raw = path.read_bytes()
        source_hashes[key] = digest(raw)
        for line in raw.splitlines():
            page = json.loads(line)
            if not page["candidates"]:
                continue
            family = f"kowiki-{page['page_id']}"
            if family in groups:
                raise ValueError("Repeated page family across collection batches")
            if (type(page["revision"]) is not int or page["revision"] < 1
                    or page["reference"] != f"https://ko.wikipedia.org/w/index.php?oldid={page['revision']}"
                    or not re.fullmatch(r"[0-9a-f]{64}", page["html_sha256"]) or page["topic"] not in TOPICS):
                raise ValueError(f"Invalid source evidence for {family}")
            groups[family] = page
    return groups, source_hashes


def cap_rows(rows, estimates, cap):
    kept = []
    total = 0
    for row in rows:
        count = estimates[row["id"]]
        if total + count <= cap:
            kept.append(row)
            total += count
    return kept, total


def shingles(text):
    words = text.casefold().split()
    return {tuple(words[i:i + 5]) for i in range(len(words) - 4)}


def remove_near_duplicates(train, dev):
    posting = defaultdict(list)
    sizes = []
    for index, row in enumerate(dev):
        parts = shingles(row["text"])
        sizes.append(len(parts))
        for item in parts:
            posting[item].append(index)
    kept = []
    rejected = []
    for row in train:
        parts = shingles(row["text"])
        shared = Counter(number for item in parts for number in posting.get(item, ()))
        if any(count * 5 >= (len(parts) + sizes[number] - count) * 4
               for number, count in shared.items()):
            rejected.append(row["id"])
        else:
            kept.append(row)
    return kept, rejected


def build(paths, old_tokenizer, review_record, output):
    import sentencepiece

    raw_review = review_record.read_bytes()
    reviewed = json.loads(raw_review)
    if (reviewed.get("method") != "source-and-script-screen-plus-stratified-prose-review"
            or not isinstance(reviewed.get("inspected"), list) or not reviewed["inspected"]
            or not isinstance(reviewed.get("exclusions"), list)):
        raise ValueError("Provide the actual source and manual sample review")
    pages, raw_hashes = load_pages(paths)
    if reviewed.get("source_sha256") != raw_hashes:
        raise ValueError("Review record refers to different candidate snapshots")
    old_raw = old_tokenizer.read_bytes()
    model = sentencepiece.SentencePieceProcessor(model_proto=old_raw)
    unique = set()
    by_family = {}
    estimates = {}
    decisions = Counter()
    known_ids = set()
    exclusions = set(reviewed["exclusions"])
    for family, page in sorted(pages.items()):
        rows = []
        for row in page["candidates"]:
            known_ids.add(row["id"])
            if (row["family"] != family or row["language"] != "ko"
                    or not row["id"].startswith(f"{family}-{page['revision']}-p")
                    or reject(row["text"], False)):
                raise ValueError(f"Candidate no longer matches the retained content policy {row['id']}")
            key = row["text"].casefold()
            if family in exclusions or row["id"] in exclusions:
                decisions["manual_exclusion"] += 1
            elif key in unique:
                decisions["exact_duplicate"] += 1
            else:
                unique.add(key)
                rows.append(row)
        if rows:
            lengths = model.encode([row["text"] for row in rows], out_type=int, add_eos=True)
            estimates.update({row["id"]: len(ids) for row, ids in zip(rows, lengths, strict=True)})
            by_family[family] = rows
    if any(item not in known_ids for item in reviewed["inspected"]) or exclusions - (set(pages) | known_ids):
        raise ValueError("Manual review cites an unknown paragraph or family")

    train = []
    dev = []
    topic_totals = {}
    for topic in TOPICS:
        families = [family for family in by_family if pages[family]["topic"] == topic]
        heldout = set()
        estimated_dev = 0
        for family in sorted(families, key=lambda item: rank("dev-family", item)):
            rows, count = cap_rows(by_family[family], estimates, 850)
            if count < 440:
                continue
            heldout.add(family)
            dev.extend(rows)
            estimated_dev += count
            if len(heldout) >= 14 and estimated_dev >= 9_200:
                break
        if len(heldout) < 14 or estimated_dev < 9_200:
            raise ValueError(f"Insufficient reviewed development families in {topic}")
        estimated_train = 0
        for family in sorted(set(families) - heldout, key=lambda item: rank("train-family", item)):
            limit = min(2_600, 113_000 - estimated_train)
            if limit < 80:
                break
            rows, count = cap_rows(by_family[family], estimates, limit)
            train.extend(rows)
            estimated_train += count
        topic_totals[topic] = {"train_sizing_tokens": estimated_train, "dev_sizing_tokens": estimated_dev,
                               "dev_families": len(heldout)}

    train, duplicate_ids = remove_near_duplicates(train, dev)
    decisions["cross_split_near_duplicate"] = len(duplicate_ids)
    selected = {row["family"] for row in train + dev}
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".reviewed-ko-expansion-", dir=output.parent) as temporary:
        stage = Path(temporary)
        shards = []
        for split, rows in (("train", train), ("dev", dev)):
            filename = f"{split}.jsonl"
            data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
            (stage / filename).write_bytes(data)
            shards.append({"path": filename, "split": split, "language": "ko", "language_review": "approved",
                           "source_id": "ko-wikipedia", "sha256": digest(data)})
        metadata = (
            ("approved-manifest.json", {
                "schema_version": 1,
                "sources": [{"id": "ko-wikipedia", "reference": TERMS,
                             "license": "CC-BY-SA-4.0", "rights_review": "approved",
                             "allowed_splits": ["train", "dev"]}],
                "shards": shards,
            }),
            ("family-topics.json", {family: pages[family]["topic"] for family in sorted(selected)}),
            ("attribution.json", {
                "license": LICENSE, "terms": TERMS,
                "changes": "Selected prose and normalized whitespace. Omitted markup and citation superscripts.",
                "sources": [{k: pages[family][k] for k in
                             ("page_id", "title", "revision", "topic", "reference", "history", "html_sha256")}
                            for family in sorted(selected)],
            }),
            ("review-record.json", {**reviewed, "manual_record_sha256": digest(raw_review),
                                    "sizing_tokenizer_sha256": digest(old_raw), "decisions": dict(decisions),
                                    "near_duplicate_ids": duplicate_ids, "sizing": topic_totals}),
        )
        for name, content in metadata:
            (stage / name).write_bytes((json.dumps(content, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
        stage.rename(output)
    print("Accepted paragraphs", len(train), len(dev), "families", len(selected), "estimated", topic_totals,
          "exclusions", dict(decisions), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--pages", nargs="+", type=Path, required=True)
    parser.add_argument("--sizing-tokenizer", type=Path, required=True)
    parser.add_argument("--review-record", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    build(options.pages, options.sizing_tokenizer, options.review_record, options.output)

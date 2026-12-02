"""Collect a small Korean Wikipedia candidate corpus from pinned revisions."""

import argparse
from collections import Counter
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import tempfile
import time
import unicodedata
from urllib.request import Request, urlopen

from dovis_lm.language_content import ContentCheck


USER_AGENT = "DoVISCorpusPilot/0.1 (https://github.com/doheyn1008/DoVIS)"
WIKI = "https://ko.wikipedia.org"
IGNORE = {"aside", "figure", "script", "style", "sup", "table"}


class Paragraphs(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paragraphs = []
        self.parts = None
        self.ignored = []

    def handle_starttag(self, tag, attrs):
        if tag in IGNORE:
            self.ignored.append(tag)
        elif tag == "p" and not self.ignored:
            self.parts = []
        elif tag == "br" and self.parts is not None and not self.ignored:
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if self.ignored and tag == self.ignored[-1]:
            self.ignored.pop()
        elif tag == "p" and self.parts is not None and not self.ignored:
            text = unicodedata.normalize("NFC", " ".join("".join(self.parts).split()))
            if len(text) >= 40:
                self.paragraphs.append(text)
            self.parts = None

    def handle_data(self, data):
        if self.parts is not None and not self.ignored:
            self.parts.append(data)


def collect(lock, reference, output):
    lock_bytes = lock.read_bytes()
    sources = json.loads(lock_bytes)
    if sources["language"] != "ko" or len(sources["pages"]) > 40:
        raise ValueError("Expected a small Korean Wikipedia snapshot")
    screen = ContentCheck(reference)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    seen = set()
    groups = set()
    rejected = Counter()
    records = {"train": [], "dev": []}
    with tempfile.TemporaryDirectory(prefix=".wiki-candidate-", dir=output.parent) as scratch:
        stage = Path(scratch)
        attribution = []
        for page in sources["pages"]:
            group = page["page_id"]
            if type(group) is not int or type(page["revision"]) is not int or group in groups:
                raise ValueError("Source lock has invalid or reused page identity")
            groups.add(group)
            revision = page["revision"]
            html_url = f"{WIKI}/w/rest.php/v1/revision/{revision}/html"
            with urlopen(Request(html_url, headers={"User-Agent": USER_AGENT}), timeout=30) as response:
                raw = response.read(8_000_001)
            if len(raw) > 8_000_000:
                raise ValueError(f"Source {revision} exceeds the per-page limit")
            parser = Paragraphs()
            parser.feed(raw.decode("utf-8"))
            accepted = 0
            for index, text in enumerate(parser.paragraphs, 1):
                key = text.casefold()
                if key in seen:
                    rejected["exact_duplicate"] += 1
                    continue
                try:
                    screen.require(text, "ko", f"{group}:{index}")
                except ValueError:
                    rejected["language_screen"] += 1
                    continue
                seen.add(key)
                records[page["split"]].append({
                    "id": f"kowiki-{group}-{revision}-p{index}", "family": f"kowiki-{group}",
                    "language": "ko", "text": text,
                })
                accepted += 1
            attribution.append({
                **page, "source": f"{WIKI}/w/index.php?oldid={revision}", "rendered_html": html_url,
                "html_sha256": hashlib.sha256(raw).hexdigest(), "paragraphs": accepted,
            })
            time.sleep(0.2)

        shards = []
        for split, rows in records.items():
            if not rows:
                raise ValueError(f"No {split} candidates")
            data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
            path = f"{split}.jsonl"
            (stage / path).write_bytes(data)
            shards.append({"path": path, "language": "ko", "split": split, "source_id": "ko-wikipedia",
                           "sha256": hashlib.sha256(data).hexdigest(), "language_review": "pending"})
        manifest = {"schema_version": 1, "sources": [{
            "id": "ko-wikipedia", "reference": f"{WIKI}/", "license": "CC-BY-SA-4.0",
            "rights_review": "pending", "allowed_splits": ["train", "dev"],
        }], "shards": shards}
        for name, data in (
            ("candidate-manifest.json", manifest),
            ("attribution.json", {"license": "https://creativecommons.org/licenses/by-sa/4.0/",
                                  "changes": "Extracted and filtered prose paragraphs; omitted citations and markup.",
                                  "pages": attribution}),
            ("selection.json", {"status": "candidate", "documents": {k: len(v) for k, v in records.items()},
                                "filtered_paragraphs": dict(rejected), "language_screen": screen.evidence,
                                "source_lock_sha256": hashlib.sha256(lock_bytes).hexdigest()}),
        ):
            (stage / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)
    return {k: len(v) for k, v in records.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--language-reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(collect(args.lock, args.language_reference, args.output))

"""Local regression exercise with generated Korean-script data."""

import hashlib
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from urllib.request import Request

from collect_expansion import WIKI, WikiRedirect
from prepare_pilot import prepare, reject_near_duplicates
from publish_expansion import load_pages
from run_pilot import load_tokens, run
from comparison_schedule import STEPS, TOPICS, WIDTH, choose, load_schedule


REFERENCE = Path(__file__).resolve().parent / "language-screen-reference.jsonl"


class PilotTests(unittest.TestCase):
    def test_revision_redirect_checks_before_creating_request(self):
        endpoint = "/w/rest.php/v1/revision/123/html"
        source = WIKI + endpoint
        opener = WikiRedirect(endpoint)
        for target in ("https://example.org" + endpoint, source.replace("https:", "http:"),
                       source.replace("/123/", "/456/")):
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, "Unexpected|revision endpoint"):
                opener.redirect_request(Request(source), None, 302, "Found", {}, target)
        redirected = opener.redirect_request(Request(source), None, 302, "Found", {}, source + "?ok=1")
        self.assertEqual(redirected.full_url, source + "?ok=1")

    def test_collection_snapshot_hashes_cannot_be_overwritten_by_a_second_path(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            paths = [root / name / batch / "pages.jsonl" for name, batch in (("a", "same"), ("b", "same"), ("b", "other"))]
            for index, path in enumerate(paths):
                path.parent.mkdir(parents=True)
                path.write_bytes(json.dumps({"candidates": [], "index": index}).encode("utf-8") + b"\n")
            with self.assertRaisesRegex(ValueError, "Repeated collection snapshot identity"):
                load_pages(paths[:2])
            self.assertEqual(load_pages([paths[0], paths[2]])[1], {
                "pages.jsonl/same": hashlib.sha256(paths[0].read_bytes()).hexdigest(),
                "pages.jsonl/other": hashlib.sha256(paths[2].read_bytes()).hexdigest(),
            })

    def test_comparison_order_is_frozen_and_rejects_overlaps(self):
        train = [(index * WIDTH, f"t{index // 8}", TOPICS[(index // 8) % 4]) for index in range(600)]
        dev = [(index * WIDTH, f"d{index // 2}", TOPICS[(index // 2) % 4]) for index in range(96)]
        selected, panel = choose(train, dev)
        self.assertEqual((len(selected), len(panel)), (512, 64))
        self.assertEqual((selected, panel), choose(train, dev))
        spec = {"schema_version": 1, "receipt_sha256": "evidence", "checkpoints": list(STEPS),
                "context": 256, "accumulate": 4, "seed": 17, "train": selected, "dev": panel}
        with TemporaryDirectory() as folder:
            path = Path(folder) / "schedule.json"
            path.write_text(json.dumps(spec), encoding="utf-8")
            original_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            accepted, _ = load_schedule(path, "evidence", len(train) * WIDTH, len(dev) * WIDTH,
                                        expected_sha256=original_hash)
            self.assertEqual([tuple(row) for row in accepted["train"]], selected)
            spec["train"][0], spec["train"][1] = spec["train"][1], spec["train"][0]
            path.write_text(json.dumps(spec), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "schedule SHA256"):
                load_schedule(path, "evidence", len(train) * WIDTH, len(dev) * WIDTH,
                              expected_sha256=original_hash)
            spec["dev"][1] = (spec["dev"][0][0] + 1, *spec["dev"][1][1:])
            path.write_text(json.dumps(spec), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Overlapping dev"):
                load_schedule(path, "evidence", len(train) * WIDTH, len(dev) * WIDTH,
                              expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    def test_near_duplicates_are_rejected_across_splits(self):
        pattern = "사과 우산 겨울 감자 여름 보리 새벽 가지 오후 저녁 주말 다시 종이 물결 도시 바구니"
        with self.assertRaisesRegex(ValueError, "Near-duplicate"):
            reject_near_duplicates([pattern], [pattern + " 봄"])

    def test_prepare_and_one_synthetic_cpu_update(self):
        rng = random.Random(101)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            shards = []
            for split, count in (("train", 190), ("dev", 18)):
                rows = []
                for index in range(count):
                    text = " ".join("".join(chr(0xAC00 + rng.randrange(120)) for _ in range(5)) for _ in range(45))
                    name = f"{split}-{index}"
                    rows.append({"id": name, "family": name, "language": "ko", "text": text})
                data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
                path = f"{split}.jsonl"
                (root / path).write_bytes(data)
                shards.append({"path": path, "split": split, "language": "ko", "source_id": "fixture",
                               "sha256": hashlib.sha256(data).hexdigest(), "language_review": "approved"})
            manifest = root / "manifest.json"
            source = {"id": "fixture", "reference": "Generated fixture", "license": "CC0-1.0",
                      "rights_review": "pending", "allowed_splits": ["train", "dev"]}
            plan = {"schema_version": 1, "sources": [source], "shards": shards}
            manifest.write_text(json.dumps(plan), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unapproved source"):
                prepare(manifest, REFERENCE, root / "prepared")
            self.assertFalse((root / "prepared").exists())

            source["rights_review"] = "approved"
            manifest.write_text(json.dumps(plan), encoding="utf-8")
            prepared = root / "prepared"
            receipt = prepare(manifest, REFERENCE, prepared)
            self.assertEqual(receipt["vocabulary"], 8192)
            self.assertGreaterEqual(receipt["max_steps"], 1)
            self.assertIsNotNone(load_tokens(prepared, receipt))
            output = root / "run"
            report = run(prepared, output, steps=1, device="cpu", allocated_gpu=False)
            self.assertEqual(report["steps_completed"], 1)
            self.assertEqual(report["status"], "completed")
            self.assertEqual([row["step"] for row in report["metrics"]], [0, 1])
            recorded = json.loads((output / "report.json").read_bytes())
            self.assertEqual(recorded, report)
            self.assertTrue((output / "development-checkpoint.pt").is_file())
            with (prepared / "dev.u16").open("ab") as stream:
                stream.write(b"\x00")
            with self.assertRaisesRegex(ValueError, "does not match dev receipt"):
                load_tokens(prepared, receipt)


if __name__ == "__main__":
    unittest.main()

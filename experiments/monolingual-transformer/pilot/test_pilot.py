"""Local regression exercise with generated Korean-script data."""

import hashlib
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

from prepare_pilot import prepare, reject_near_duplicates
from run_pilot import load_tokens, run


REFERENCE = Path(__file__).resolve().parent / "language-screen-reference.jsonl"


class PilotTests(unittest.TestCase):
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

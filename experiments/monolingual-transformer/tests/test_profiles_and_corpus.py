import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from dovis_lm.corpus import audit, prepare_tokenizer_input
from dovis_lm.profiles import PROFILES, Profile


class ProfileTests(unittest.TestCase):
    def test_four_parameter_counts_match_the_design(self):
        self.assertEqual(
            {name: profile.parameters for name, profile in PROFILES.items()},
            {"10m": 10130688, "50m": 49166848, "100m": 99434880, "300m": 299351040},
        )
        with self.assertRaisesRegex(ValueError, "even head dimension"):
            Profile(1, 6, 2, 4)


class CorpusTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = {"id": "fixture", "license": "CC0-1.0", "reference": "Synthetic unittest fixture",
                       "rights_review": "approved", "allowed_splits": ["train", "dev", "test"]}

    def shard(self, name, split, records, language="ko"):
        content = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records).encode("utf-8")
        (self.root / name).write_bytes(content)
        return {"path": name, "split": split, "language": language, "source_id": self.source["id"],
                "language_review": "approved", "sha256": hashlib.sha256(content).hexdigest()}

    def plan(self, *shards):
        path = self.root / "manifest.json"
        path.write_text(json.dumps({"schema_version": 1, "sources": [self.source], "shards": shards}),
                        encoding="utf-8")
        return path

    def test_verified_bytes_and_split_provenance(self):
        train = self.shard("train.jsonl", "train", [
            {"id": "a", "family": "alpha", "language": "ko", "text": "안녕하세요."}
        ])
        dev = self.shard("dev.jsonl", "dev", [
            {"id": "b", "family": "beta", "language": "ko", "text": "좋은 아침이에요."}
        ])
        report = audit(self.plan(train, dev))
        self.assertEqual([(row["split"], row["documents"]) for row in report["shards"]],
                         [("train", 1), ("dev", 1)])
        self.assertEqual(report["shards"][0]["sha256"], train["sha256"])

    def test_changed_bytes_are_rejected(self):
        train = self.shard("train.jsonl", "train", [
            {"id": "a", "family": "alpha", "language": "ko", "text": "안녕하세요."}
        ])
        # A valid JSONL line whose raw representation differs also fails the hash.
        path = self.root / "train.jsonl"
        path.write_bytes(path.read_bytes().rstrip(b"\n") + b" \n")
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            audit(self.plan(train))

    def test_duplicate_or_shared_family_cannot_cross_split(self):
        train = self.shard("train.jsonl", "train", [
            {"id": "a", "family": "alpha", "language": "ko", "text": "안녕하세요."}
        ])
        for text, family, message in (
            ("좋은 아침이에요.", "alpha", "family crosses"),
            ("안녕하세요.   ", "beta", "repeated document or exact normalized text"),
        ):
            with self.subTest(message=message):
                dev = self.shard("dev.jsonl", "dev", [
                    {"id": "b", "family": family, "language": "ko", "text": text}
                ])
                with self.assertRaisesRegex(ValueError, message):
                    audit(self.plan(train, dev))

    def test_declared_language_and_source_approval_are_checked(self):
        train = self.shard("train.jsonl", "train", [
            {"id": "a", "family": "alpha", "language": "ja", "text": "こんにちは。"}
        ])
        with self.assertRaisesRegex(ValueError, "declared language differs"):
            audit(self.plan(train))
        self.source["rights_review"] = "pending"
        with self.assertRaisesRegex(ValueError, "unapproved source"):
            audit(self.plan(train))

    def test_tokenizer_input_contains_only_the_requested_language_and_train_split(self):
        train = self.shard("ko-train.jsonl", "train", [
            {"id": "a", "family": "alpha", "language": "ko", "text": "훈련\n문장"}
        ])
        dev = self.shard("ko-dev.jsonl", "dev", [
            {"id": "b", "family": "beta", "language": "ko", "text": "개발 문장"}
        ])
        ja = self.shard("ja-train.jsonl", "train", [
            {"id": "c", "family": "gamma", "language": "ja", "text": "こんにちは。"}
        ], language="ja")
        output = self.root / "tokenizer"
        receipt = prepare_tokenizer_input(self.plan(train, dev, ja), "ko", output)
        exported = (output / "input.txt").read_bytes()
        self.assertEqual(exported, "훈련 문장\n".encode("utf-8"))
        self.assertEqual(receipt["input_sha256"], hashlib.sha256(exported).hexdigest())
        self.assertEqual([shard["path"] for shard in receipt["source_shards"]], ["ko-train.jsonl"])
        self.assertEqual(json.loads((output / "receipt.json").read_bytes()), receipt)

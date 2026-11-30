import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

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
        self.reference = self.root / "language-reference.jsonl"
        self.reference.write_text("\n".join(json.dumps({"language": label, "text": text}) for label, text in (
            ("en", "The people in the neighborhood meet for dinner and share stories about their plans. "
                   "They visit their friends at the park and talk about the new garden by the station."),
            ("es", "Las personas del barrio se reúnen para cenar y comparten historias sobre sus planes. "
                   "Visitan a sus amigos en el parque y conversan sobre el nuevo jardín cerca de la estación."),
        )), encoding="utf-8")

    def publish(self, manifest, destination, language="ko"):
        return prepare_tokenizer_input(manifest, language, destination, language_reference=self.reference)

    def korean_plan(self):
        return self.plan(self.shard("ko-train.jsonl", "train", [
            {"id": "a", "family": "alpha", "language": "ko", "text": "훈련 문장"}
        ]))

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
        self.assertEqual(report["language_content_check"], "not_run")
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
        receipt = self.publish(self.plan(train, dev, ja), output)
        exported = (output / "input.txt").read_bytes()
        self.assertEqual(exported, "훈련 문장\n".encode("utf-8"))
        self.assertEqual(receipt["input_sha256"], hashlib.sha256(exported).hexdigest())
        self.assertEqual([shard["path"] for shard in receipt["source_shards"]], ["ko-train.jsonl"])
        self.assertEqual(json.loads((output / "receipt.json").read_bytes()), receipt)
        self.assertEqual(receipt["language_content_check"]["latin_reference_sha256"],
                         hashlib.sha256(self.reference.read_bytes()).hexdigest())

    def test_publication_is_one_rename_and_never_replaces_existing_delivery(self):
        manifest = self.korean_plan()
        output = self.root / "tokenizer"
        original_rename = os.rename

        def check_rename(staged, destination):
            self.assertEqual(destination, output)
            self.assertFalse(output.exists())
            self.assertEqual({file.name for file in staged.iterdir()}, {"input.txt", "receipt.json"})
            receipt = json.loads((staged / "receipt.json").read_bytes())
            self.assertEqual(receipt["input_sha256"], hashlib.sha256((staged / "input.txt").read_bytes()).hexdigest())
            original_rename(staged, destination)

        with patch("dovis_lm.corpus.os.rename", side_effect=check_rename) as rename:
            receipt = self.publish(manifest, output)
            rename.assert_called_once()
        with self.assertRaises(FileExistsError):
            self.publish(manifest, output)
        self.assertEqual(json.loads((output / "receipt.json").read_bytes()), receipt)

    def test_partial_write_and_interrupt_never_publish(self):
        manifest = self.korean_plan()
        output = self.root / "tokenizer"
        for failure in (OSError("disk full"), KeyboardInterrupt()):
            def partial_write(_receipt, stream, **_options):
                stream.write('{"partial":')
                raise failure

            with self.subTest(failure=type(failure)), patch("dovis_lm.corpus.json.dump", side_effect=partial_write):
                with self.assertRaises(type(failure)):
                    self.publish(manifest, output)
                self.assertFalse(output.exists())
                self.assertEqual(list(self.root.glob(".dovis-tokenizer-*")), [])
        with patch("dovis_lm.corpus.os.rename", side_effect=PermissionError("cannot rename")):
            with self.assertRaises(PermissionError):
                self.publish(manifest, output)
        self.assertFalse(output.exists())
        self.assertEqual(list(self.root.glob(".dovis-tokenizer-*")), [])

    def test_structural_approval_does_not_admit_mixed_script_or_ambiguous_han(self):
        for text, error in (("여기서 만나요. Where should we go?", "incompatible alphabet"),
                            ("여기서 만나요。東京。", "ambiguous alphabet")):
            with self.subTest(text=text):
                manifest = self.plan(self.shard("ko-train.jsonl", "train", [
                    {"id": "a", "family": "alpha", "language": "ko", "text": text}
                ]))
                self.assertEqual(audit(manifest)["language_content_check"], "not_run")
                with self.assertRaisesRegex(ValueError, error):
                    audit(manifest, language_reference=self.reference)
                output = self.root / "tokenizer"
                with self.assertRaisesRegex(ValueError, error):
                    self.publish(manifest, output)
                self.assertFalse(output.exists())

    def test_latin_trigrams_reject_mislabeled_and_mixed_segments(self):
        english = "The people in the neighborhood talk about the new garden."
        spanish = "Las personas del barrio conversan sobre el nuevo jardín."
        for text, error in ((english, None), (spanish, "incompatible English/Spanish"),
                            (english + " " + spanish, "incompatible English/Spanish"),
                            (english[:-1] + " " + spanish[:-1], "ambiguous English/Spanish")):
            with self.subTest(text=text):
                manifest = self.plan(self.shard("en-train.jsonl", "train", [
                    {"id": "a", "family": "alpha", "language": "en", "text": text}
                ], language="en"))
                output = self.root / "tokenizer"
                if error is None:
                    self.publish(manifest, output, language="en")
                    self.assertEqual((output / "input.txt").read_text(encoding="utf-8"), text + "\n")
                else:
                    rejected = self.root / "rejected"
                    with self.assertRaisesRegex(ValueError, error):
                        self.publish(manifest, rejected, language="en")
                    self.assertFalse(rejected.exists())

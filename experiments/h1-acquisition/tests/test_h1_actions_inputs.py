import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import h1_actions_inputs as recovery


def sha(data):
    return hashlib.sha256(data).hexdigest()


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.plan_path = self.root / "plan.json"
        self.context = {"repository": "doheyn1008/DoVIS", "code_revision": "f" * 40,
                        "run_id": "123", "run_attempt": "1", "original_factory": "H1",
                        "source_condition": "H1", "source_language_checkpoints_downloaded_or_resumed": False,
                        "fresh_seed_pairs": [[99007, 99009]]}
        self.context_bytes = json.dumps(self.context).encode()
        self.plan = {"languages": ["ko", "ja"], "replica": 0, "seed_pair": [99007, 99009],
                     "fixed_l1_step": 9600, "source": {"repository": "https://github.com/doheyn1008/DoVIS",
                         "training_revision": "f" * 40, "run_id": 123, "run_attempt": 1,
                         "factory": "H1", "blueprint_sha256": sha(b"blueprint"), "checkpoint_format": "fixture"},
                     "checkpoints": {}, "prior": {"sha256": sha(b"prior"), "sidecar_sha256": sha(b"prior receipt")}}
        self.specs = {role: dict(spec) for role, spec in recovery.ARTIFACTS.items()}
        self.members = {"prior": {"prior/prior.pt": b"prior", "prior/prior.json": b"prior receipt",
                                  self.specs["prior"]["context"]: self.context_bytes}}
        for role in ("ko", "ja"):
            checkpoint = f"{role} fixed weights".encode()
            receipt = json.dumps({"format": "fixture", "kind": "development_only", "step": 9600,
                                  "sha256": sha(checkpoint), "excluded_from_research": True,
                                  "eligible_for_fresh_experiment": False}).encode()
            self.plan["checkpoints"][role] = {"sha256": sha(checkpoint), "sidecar_sha256": sha(receipt)}
            trial = self.specs[role]["trial"]
            self.members[role] = {f"{trial}/step-009600.pt": checkpoint, f"{trial}/step-009600.json": receipt,
                                  f"{trial}/config.json": b"blueprint", self.specs[role]["context"]: self.context_bytes}
        self.plan_path.write_bytes(json.dumps(self.plan).encode())
        self.plan_sha = sha(self.plan_path.read_bytes())
        for role in self.specs:
            self.publish(role)

    def publish(self, role):
        path = self.root / self.specs[role]["filename"]
        with ZipFile(path, "w") as archive:
            for name, data in self.members[role].items():
                archive.writestr(name, data)
        self.specs[role]["sha256"] = sha(path.read_bytes())

    def recover(self, **kwargs):
        with patch.object(recovery, "ARTIFACTS", self.specs), \
             patch.object(recovery, "CONTEXT_SHA256", sha(self.context_bytes)), \
             patch.object(recovery, "PLAN_SHA256", self.plan_sha):
            return recovery.recover_actions_inputs(self.root, self.plan_path, **kwargs)

    def test_identical_bytes_and_provenance_are_published(self):
        paths, proof = self.recover(destination=self.root / "output")
        self.assertEqual(paths["ko"]["checkpoint"].read_bytes(), b"ko fixed weights")
        self.assertEqual(paths["ja"]["checkpoint"].read_bytes(), b"ja fixed weights")
        self.assertEqual(paths["ja"]["prior"].read_bytes(), b"prior")
        self.assertEqual(paths["ko"]["prior"], paths["ja"]["prior"])
        self.assertEqual(paths["ko"]["config"].read_bytes(), b"blueprint")
        self.assertEqual(proof["training_provenance"]["run_id"], "123")
        self.assertEqual(proof["artifacts"]["ko"]["artifact_id"], self.specs["ko"]["id"])
        self.assertNotIn("models_archive_sha256", proof)
        recovery.verify_archives_unchanged(self.root, proof)

    def test_repacked_outer_zip_is_rejected_even_with_matching_inner_weights(self):
        path = self.root / self.specs["ko"]["filename"]
        with ZipFile(path, "a") as archive:
            archive.comment = b"changed transport bytes"
        with self.assertRaisesRegex(ValueError, "Actions artifact SHA256 mismatch"):
            self.recover()

    def test_bad_checkpoint_is_rejected_before_any_files_are_written(self):
        self.members["ja"][f'{self.specs["ja"]["trial"]}/step-009600.pt'] = b"substitution"
        self.publish("ja")
        destination = self.root / "output"
        with self.assertRaisesRegex(ValueError, "Pinned member SHA256 mismatch"):
            self.recover(destination=destination)
        self.assertFalse(destination.exists())

    def test_another_attempt_and_an_edited_execution_plan_are_rejected(self):
        self.context["run_attempt"] = "2"
        self.context_bytes = json.dumps(self.context).encode()
        self.members["prior"][self.specs["prior"]["context"]] = self.context_bytes
        self.publish("prior")
        with self.assertRaisesRegex(ValueError, "Actions run provenance"):
            self.recover()
        self.plan["seed_pair"] = [11, 13]
        self.plan_path.write_bytes(json.dumps(self.plan).encode())
        with self.assertRaisesRegex(ValueError, "unchanged frozen development-smoke plan"):
            self.recover()

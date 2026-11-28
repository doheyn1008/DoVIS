"""Native coverage cannot be borrowed from training or other protected pools."""
import builtins
from contextlib import redirect_stdout
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import native_preflight as n


class NativePreflightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, cls.development, cls.inputs = n.load_inputs()
        cls.plan = json.loads((ROOT / "configs/native-v2-preparation.json").read_text())
        cls.original = n.original_preflight(cls.config, cls.development)
        cls.proposed = n.prepare_v2(cls.config, cls.development, cls.plan)

    def test_historical_native_blocks_before_scores_with_exact_missing_categories(self):
        report = self.original
        self.assertEqual(report["status"], "indeterminate_coverage")
        self.assertFalse(report["native"]["coverage_pass"])
        self.assertEqual((report["native"]["scene_count"], report["native"]["pair_count"]), (16, 4))
        for category, count in (("role_reversal", 16), ("color_only", 0), ("shape_only", 0), ("binding_swap", 0)):
            self.assertEqual(report["native"]["diagnostics"][category]["available_anchors"], count)
        for role in ("subject", "object"):
            missing = report["native"]["role_coverage"][role]["missing_objects"]
            self.assertTrue({"yellow", "purple"} <= {r["color"] for r in missing})
        self.assertTrue(report["manifest"]["all_pair_disjoint"])
        self.assertEqual(len(report["manifest"]["pair_intersections"]), 15)

    def test_contrast_counterfactuals_stay_in_the_exact_native_pool(self):
        research = n.make_research_dataset(self.config)
        native = tuple(p.scene for p in research.native_test)
        allowed = set(native)
        original = n.is_contrast
        calls = []
        def checked(anchor, other, category):
            self.assertIn(anchor, allowed)
            self.assertIn(other, allowed)
            calls.append(category)
            return original(anchor, other, category)
        with patch.object(n, "is_contrast", side_effect=checked):
            report = n.coverage(native)
        self.assertTrue(calls)
        self.assertEqual(report["diagnostics"]["binding_swap"]["available_anchors"], 0)

    def test_pair_leakage_is_rejected_even_for_different_role_or_axis(self):
        a = self.development["train"][:4]
        with self.assertRaisesRegex(ValueError, "Pair leakage"):
            n.partition_manifest({"train": a, "native": tuple(reversed(a))})
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            n.partition_manifest({"native": a[:1]})
        with self.assertRaisesRegex(ValueError, "Repeated"):
            n.coverage((*a, a[0]))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            n.coverage(a[:3])
        self.assertFalse(n.coverage(())["coverage_pass"])

    def test_v2_has_native_only_diagnostics_and_preserves_every_legacy_boundary(self):
        report = self.proposed
        self.assertEqual(report["selection_attempt"], 4173)
        self.assertEqual(report, n.prepare_v2(self.config, self.development, self.plan))
        partitions = report["manifest"]["partitions"]
        self.assertEqual({k: p["pair_count"] for k, p in partitions.items()},
                         {"train": 40, "dev": 15, "native": 28, "legacy_native": 4,
                          "pretest": 6, "curve": 6, "final": 6})
        historical = self.original["manifest"]["partitions"]
        for name in ("native", "pretest", "curve", "final"):
            new_name = "legacy_native" if name == "native" else name
            self.assertEqual(partitions[new_name], historical[name])
        old = {n.canonical(p) for name in ("fit", "dev") for p in historical[name]["pairs"]}
        new = {n.canonical(p) for name in ("train", "dev", "native") for p in partitions[name]["pairs"]}
        self.assertEqual(new, old)
        self.assertEqual(len(report["manifest"]["pair_intersections"]), 21)
        for name in ("native", "dev"):
            self.assertTrue(report[name]["coverage_pass"])
            for d in report[name]["diagnostics"].values():
                self.assertGreaterEqual(d["available_anchors"], 8)
                self.assertGreaterEqual(d["available_object_pairs"], 2)
        self.assertEqual(report["prior_training_scene_count"], 160)
        self.assertEqual(len(report["fresh_cells"]), 12)
        self.assertEqual(len({c["initialization_seed"] for c in report["fresh_cells"]}), 3)
        self.assertEqual(report["historical_candidate_pool_overlap_pairs"], 28)

    def test_no_manifest_can_grant_qualification_or_start_training(self):
        for report in (self.original, self.proposed):
            self.assertTrue(report["preparation_only"])
            for name in ("training_performed", "score_gate_executed", "protected_images_rendered_or_scored",
                         "checkpoints_opened", "native_qualification_granted", "eligible_for_l2",
                         "eligible_for_fresh_experiment"):
                self.assertIs(report[name], False)

    def test_lowered_rules_reused_seeds_or_prior_and_invalid_types_are_rejected(self):
        changes = [{"all_six_raw_accuracy_min": .8}, {"reuse_existing_prior": True},
                   {"reuse_existing_checkpoints": True}, {"contrast_min_anchors": 1},
                   {"contrast_min_pairs": 1}, {"max_split_attempts": True},
                   {"fresh_seed_pairs": [[99007, 99009], [129017, 129019], [129027, 129029]]},
                   {"fresh_seed_pairs": [[True, 129009], [129017, 129019], [129027, 129029]]},
                   {"claim": {**n.CLAIM, "colors": ["red", "blue", "green"]}},
                   {"formal_l2_authorized": True}]
        changes.extend([{"schema_version": True}, {"minimum_partners": {"train": 4, "dev": True, "native": 2}}])
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                n.validate_plan({**copy.deepcopy(self.plan), **change})
        for malformed in (None, [], {}):
            with self.subTest(malformed=malformed), self.assertRaises(ValueError):
                n.validate_plan(malformed)

    def test_entire_real_preparation_uses_no_png_neural_import_or_checkpoint(self):
        original_import = builtins.__import__
        original_read = Path.read_bytes
        def checked_import(name, *args, **kwargs):
            if name.split(".")[0] in {"torch", "numpy", "PIL"} or name == "mutual_lab.neural":
                raise AssertionError("Neural dependency opened: " + name)
            return original_import(name, *args, **kwargs)
        def checked_read(path):
            self.assertNotIn(path.suffix, {".pt", ".zip", ".png"})
            return original_read(path)
        with patch("mutual_lab.development_world.render_scene", side_effect=AssertionError("PNG rendered")), \
             patch("mutual_lab.images.scene_png", side_effect=AssertionError("PNG rendered")), \
             patch("builtins.__import__", side_effect=checked_import), \
             patch.object(Path, "read_bytes", checked_read):
            reports = n.build_reports()
        self.assertEqual(reports["original-native-preflight.json"]["status"], "indeterminate_coverage")

    def test_frozen_source_blueprint_is_checked_before_partition_construction(self):
        with patch.object(n, "file_sha", return_value="0" * 64), \
             patch.object(n, "development_splits", side_effect=AssertionError("Wrong config admitted")):
            with self.assertRaisesRegex(ValueError, "blueprint changed"):
                n.load_inputs()

    def test_cli_preserves_existing_reports(self):
        minimal = {"report.json": {"status": "prepared_not_trained", "native": {"coverage_pass": True}}}
        with tempfile.TemporaryDirectory() as temp, patch.object(n, "build_reports", return_value=minimal):
            output = Path(temp) / "reports"
            with patch.object(sys, "argv", ["native_preflight.py", "--output", str(output)]), redirect_stdout(io.StringIO()):
                n.main()
                before = (output / "report.json").read_bytes()
                with self.assertRaises(FileExistsError):
                    n.main()
                self.assertEqual((output / "report.json").read_bytes(), before)

    def test_report_check_rejects_tampering_before_output_is_created(self):
        minimal = {"report.json": {"status": "prepared_not_trained", "native": {"coverage_pass": True}}}
        with tempfile.TemporaryDirectory() as temp, patch.object(n, "build_reports", return_value=minimal):
            recorded = Path(temp) / "recorded"
            recorded.mkdir()
            (recorded / "report.json").write_text(json.dumps({**minimal["report.json"], "status": "pass"}))
            output = Path(temp) / "new"
            with patch.object(sys, "argv", ["native_preflight.py", "--output", str(output), "--check-against", str(recorded)]):
                with self.assertRaisesRegex(ValueError, "Preserved report differs"):
                    n.main()
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()

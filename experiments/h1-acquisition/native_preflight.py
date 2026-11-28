"""Score-free native admission checks and a separately versioned split proposal.

This module never renders PNGs, imports neural code, opens model states, or
grants research eligibility. Old protected partitions stay reserved.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
LAB = HERE.parent / "mutual-understanding"
sys.path.insert(0, str(LAB))

from mutual_lab.composition_diagnostics import CATEGORIES, is_contrast
from mutual_lab.config import ExperimentConfig
from mutual_lab.development_world import COLORS, development_splits
from mutual_lab.world import Object, RELATIONS, SHAPES, make_research_dataset, variants

CLAIM = {"colors": list(COLORS), "shapes": list(SHAPES), "relations": list(RELATIONS)}
MIN_ANCHORS, MIN_PAIRS = 8, 2
BASE_CONFIG_SHA = "aeabb50e2543fbfdc24b559f8f41df69e483c7c60244e6592e6aec0fe35ef44d"
OLD_PAIR_SHA = "1c3c190107ce23ce8245fb17c402c17d21f836ed4e96b5b13172b082a6ed26f6"
V2_KIND = "h1-native-five-color-partition-v2-preparation"


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def value_sha(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pair_rows(scenes):
    return [[asdict(o) for o in pair] for pair in sorted({s.group for s in scenes})]


def coverage(scenes):
    """Count native-only contrasts. No development/other protected alternatives."""
    scenes = tuple(scenes)
    require(len(scenes) == len(set(scenes)), "Repeated scene in qualification pool")
    required_objects = {Object(c, s) for c in COLORS for s in SHAPES}
    require(all(s.relation in RELATIONS and s.subject != s.object
                and {s.subject, s.object} <= required_objects for s in scenes), "Invalid scene")
    groups = {s.group for s in scenes}
    require(set(scenes) == {s for p in groups for s in variants(p)}, "Incomplete four-variant pair")
    role_coverage = {}
    for role in ("subject", "object"):
        found = {getattr(s, role) for s in scenes}
        role_coverage[role] = {
            "missing_objects": [asdict(o) for o in sorted(required_objects - found)],
            "colors": sorted({o.color for o in found}),
            "shapes": sorted({o.shape for o in found}),
        }
    missing_relations = sorted(set(RELATIONS) - {s.relation for s in scenes})
    diagnostics = {}
    for category in CATEGORIES:
        anchors = [s for s in scenes if any(is_contrast(s, other, category) for other in scenes)]
        pairs = len({s.group for s in anchors})
        diagnostics[category] = {"scheduled_anchors": len(scenes), "available_anchors": len(anchors),
            "available_object_pairs": pairs, "unavailable_anchors": len(scenes) - len(anchors),
            "planned_binary_queries": len(anchors) * 4,
            "coverage_pass": len(anchors) >= MIN_ANCHORS and pairs >= MIN_PAIRS}
    passed = (bool(scenes) and not missing_relations
              and all(not r["missing_objects"] for r in role_coverage.values())
              and all(d["coverage_pass"] for d in diagnostics.values()))
    return {"coverage_pass": passed, "scene_count": len(scenes), "pair_count": len(groups),
        "claim": CLAIM, "role_coverage": role_coverage, "missing_relations": missing_relations,
        "minimum_contrast_anchors": MIN_ANCHORS, "minimum_contrast_pairs": MIN_PAIRS,
        "counterfactual_pool": "same qualification partition only", "diagnostics": diagnostics}


def partition_manifest(partitions):
    """Reject even a role/axis variant crossing an unordered-pair boundary."""
    groups = {n: {s.group for s in scenes} for n, scenes in partitions.items()}
    rows, intersections = {}, {}
    for name, scenes in partitions.items():
        scenes = tuple(scenes)
        require(len(scenes) == len(set(scenes)), "Repeated scene in " + name)
        require(set(scenes) == {s for p in groups[name] for s in variants(p)}, "Incomplete pair in " + name)
        pairs = pair_rows(scenes)
        rows[name] = {"pairs": pairs, "pair_sha256": value_sha(pairs),
                      "pair_count": len(pairs), "scene_count": len(scenes)}
    names = sorted(partitions)
    for i, name in enumerate(names):
        for other in names[i + 1:]:
            count = len(groups[name] & groups[other])
            intersections[name + "/" + other] = count
            require(count == 0, "Pair leakage between " + name + " and " + other)
    return {"partitions": rows, "pair_intersections": intersections,
            "partition_sha256": value_sha(rows), "all_pair_disjoint": True}


def load_inputs():
    """Bind the historical split without needing the archived model blueprint."""
    config_path = LAB / "configs/neural.example.json"
    require(file_sha(config_path) == BASE_CONFIG_SHA, "Frozen repository split blueprint changed")
    config = ExperimentConfig.load(config_path)
    from run_smoke import verify_core_sources
    core = verify_core_sources(HERE / "configs/frozen-core-source-sha256.json")
    development = development_splits(config, 59003)
    identity = {n: pair_rows(s) for n, s in development.items()}
    require(value_sha(identity) == OLD_PAIR_SHA, "Original development membership changed")
    return config, development, {"repository_blueprint_sha256": BASE_CONFIG_SHA,
        "historical_development_pair_sha256": OLD_PAIR_SHA, "core_sources": core,
        "blueprint_scope": "Pinned repository split definition, not an opened archived model state"}


def original_preflight(config, development):
    research = make_research_dataset(config)
    partitions = {"fit": development["train"], "dev": development["dev"],
                  **{n: tuple(p.scene for p in research.view(n).probes)
                     for n in ("native", "pretest", "curve", "final")}}
    native = coverage(partitions["native"])
    return {"kind": "h1-native-admission-preflight-v1", **scope(),
        "status": "coverage_ready_only" if native["coverage_pass"] else "indeterminate_coverage",
        "native": native, "manifest": partition_manifest(partitions),
        "decision": "Coverage only; fresh training and all six fixed-final metrics remain mandatory"}


def scope():
    return {"preparation_only": True, "training_performed": False, "score_gate_executed": False,
        "protected_images_rendered_or_scored": False, "checkpoints_opened": False,
        "eligible_for_l2": False, "eligible_for_fresh_experiment": False,
        "native_qualification_granted": False}


def validate_plan(plan):
    require(isinstance(plan, dict), "Preparation plan must be an object")
    required = {"kind", "schema_version", "claim", "pair_counts", "minimum_partners",
        "contrast_min_anchors", "contrast_min_pairs", "data_seed", "max_split_attempts",
        "fixed_final_step", "prior_seed", "languages", "fresh_seed_pairs", "all_six_raw_accuracy_min",
        "native_only_counterfactuals", "reuse_existing_checkpoints", "reuse_existing_prior",
        "preparation_only", "formal_l2_authorized"}
    require(required <= plan.keys(), "Preparation plan is incomplete")
    require(plan["kind"] == V2_KIND and type(plan["schema_version"]) is int
            and plan["schema_version"] == 1, "Unknown v2 preparation plan")
    require(plan["claim"] == CLAIM, "Claim must retain five colors, three shapes and both relations")
    require(plan["pair_counts"] == {"train": 40, "dev": 15, "native": 28}, "Changed v2 population")
    require(plan["minimum_partners"] == {"train": 4, "dev": 1, "native": 2}, "Changed partner rule")
    require(all(type(v) is int for key in ("pair_counts", "minimum_partners") for v in plan[key].values()),
            "Partition counts must be integers")
    require(type(plan["contrast_min_anchors"]) is int and type(plan["contrast_min_pairs"]) is int
            and plan["contrast_min_anchors"] == MIN_ANCHORS and plan["contrast_min_pairs"] == MIN_PAIRS,
            "Contrast coverage rule changed")
    for key in ("data_seed", "max_split_attempts", "fixed_final_step", "prior_seed"):
        require(type(plan[key]) is int and plan[key] > 0, "Invalid integer: " + key)
    require(plan["max_split_attempts"] == 10000 and plan["fixed_final_step"] == 9600, "Changed bound/budget")
    require(plan["languages"] == ["ko", "ja", "en", "es"], "Need all four languages")
    seeds = plan["fresh_seed_pairs"]
    require(isinstance(seeds, list) and len(seeds) == 3
            and all(isinstance(p, list) and len(p) == 2 for p in seeds), "Need three initialization blocks")
    all_seeds = [s for pair in seeds for s in pair] + [plan["prior_seed"], plan["data_seed"]]
    require(all(type(s) is int and 0 <= s < 2**32 for s in all_seeds)
            and len(set(all_seeds)) == len(all_seeds), "Seeds must be distinct valid integers")
    # All prior development seeds were below this reserved range. Also inspect
    # the checked-in discovery/confirmation plans instead of trusting labels.
    historical = set()
    for path in (LAB / "configs").glob("mastery*plan.json"):
        old = json.loads(path.read_text())
        historical.update(s for pair in old.get("seed_pairs", []) for s in pair)
        historical.update(old.get("b_seed_pair", []))
    require(not (set(all_seeds) & historical), "A historical language seed was reused")
    require(plan["all_six_raw_accuracy_min"] == .9 and plan["native_only_counterfactuals"] is True,
            "Native metric policy changed")
    require(plan["reuse_existing_checkpoints"] is False and plan["reuse_existing_prior"] is False,
            "Fresh initialization/prior required")
    require(plan["preparation_only"] is True and plan["formal_l2_authorized"] is False,
            "Preparation cannot grant training or L2 admission")
    return plan


def prepare_v2(config, development, plan):
    validate_plan(plan)
    pairs = sorted({s.group for scenes in development.values() for s in scenes})
    require(len(pairs) == 83, "Expected unchanged 83-pair development population")
    required_objects = {Object(c, s) for c in COLORS for s in SHAPES}
    rng = random.Random(plan["data_seed"])
    selected = None
    for attempt in range(1, plan["max_split_attempts"] + 1):
        order = pairs.copy()
        rng.shuffle(order)
        pools = {"native": order[:28], "dev": order[28:43], "train": order[43:]}
        if any(min(Counter(o for p in pools[n] for o in p)[o] for o in required_objects) < minimum
               for n, minimum in plan["minimum_partners"].items()):
            continue
        selected = {n: tuple(s for p in sorted(pool) for s in variants(p)) for n, pool in pools.items()}
        checks = {n: coverage(selected[n]) for n in ("native", "dev")}
        if all(c["coverage_pass"] for c in checks.values()):
            break
    else:
        raise ValueError("No admissible v2 split within the frozen search bound")
    research = make_research_dataset(config)
    partitions = {**selected, **{("legacy_native" if n == "native" else n):
        tuple(p.scene for p in research.view(n).probes) for n in ("native", "pretest", "curve", "final")}}
    manifest = partition_manifest(partitions)
    return {"kind": V2_KIND, **scope(), "status": "prepared_not_trained",
        "plan_sha256": value_sha(plan), "selection_attempt": attempt,
        "selection_rule": "first-valid-seeded-permutation-semantic-coverage-only",
        "native": checks["native"], "dev": checks["dev"], "manifest": manifest,
        "prior_training_scene_count": len(selected["train"]),
        "fresh_cells": [{"language": language, "replica": replica, "initialization_seed": seeds[0],
                         "training_seed": seeds[1], "fixed_final_step": plan["fixed_final_step"]}
                        for replica, seeds in enumerate(plan["fresh_seed_pairs"]) for language in plan["languages"]],
        "historical_candidate_pool_overlap_pairs": len(pools["native"]),
        "old_image_prior_overlap_native_pairs": len(set(pools["native"]) & {s.group for s in development["train"]}),
        "limitations": ["The new native partition was part of historical candidate development; it is not an untouched semantic holdout.",
            "Only future fresh weights will have a train/dev/native boundary under this separately versioned protocol.",
            "The old 22 protected pairs, including legacy_native, remain unused and unchanged.",
            "A separate training/evaluation runner and frozen execution request are still required; this manifest cannot launch training.",
            "Neither coverage nor eventual qualification alone establishes language distance or general natural-language proficiency."]}


def build_reports():
    config, development, inputs = load_inputs()
    plan = json.loads((HERE / "configs/native-v2-preparation.json").read_text())
    provenance = {**inputs, "implementation_sha256": file_sha(__file__),
                  "preparation_plan_file_sha256": file_sha(HERE / "configs/native-v2-preparation.json")}
    return {"original-native-preflight.json": {**original_preflight(config, development), "provenance": provenance},
            "native-v2-manifest.json": {**prepare_v2(config, development, plan), "provenance": provenance}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory; existing reports are never overwritten")
    parser.add_argument("--check-against", type=Path, help="Require exact JSON agreement with preserved score-free reports")
    args = parser.parse_args()
    reports = build_reports()
    if args.check_against:
        for name, report in reports.items():
            saved = json.loads((args.check_against / name).read_text())
            require(canonical(saved) == canonical(report), "Preserved report differs: " + name)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, report in reports.items():
        with (args.output / name).open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(report, ensure_ascii=True, allow_nan=False, indent=2) + "\n")
    print(canonical({n: {"status": r["status"], "coverage_pass": r["native"]["coverage_pass"]}
                     for n, r in reports.items()}))


if __name__ == "__main__":
    main()

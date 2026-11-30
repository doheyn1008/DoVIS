"""Recover the exact frozen H1 smoke inputs from their GitHub Actions run."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import stat
from zipfile import ZipFile

from run_smoke import HERE, file_sha, require, verify_core_sources


PLAN_SHA256 = "f66230bd12168d4b20555f884059f2acaf1c4a0f906323d3e38528a89595593d"
CONTEXT_SHA256 = "cb804978093f07bc0bcf4796e342f49e09a7def419f6702e8c7c20ae6641ffb6"
ARTIFACTS = {
    "ko": {"id": 14146575902, "filename": "dovis-h1-actions-ko-r0.zip",
           "sha256": "9402890a0e697eed260b1858232a001b6f26177c32f9934d1263fa8580455569",
           "trial": "cohort-ko-r0-750336e5/raw-engine/C1-r0-f0ff53e0",
           "context": "provenance-ko-r0/run-context.json"},
    "ja": {"id": 14145613312, "filename": "dovis-h1-actions-ja-r0.zip",
           "sha256": "26344e9d27bc1a81d197580c24a435a3042ca96163663e0fbb7f0b4eed2af74c",
           "trial": "cohort-ja-r0-f4789912/raw-engine/C1-r0-b42c7ab1",
           "context": "provenance-ja-r0/run-context.json"},
    "prior": {"id": 14146095617, "filename": "dovis-h1-actions-input.zip",
              "sha256": "9cbd7a51dec4418384f29700c24e3b6990d63c93b361d15e8ddfe6fe4abb037b",
              "context": "provenance/run-context.json"},
}


def read_verified_members(root, role, expected):
    spec = ARTIFACTS[role]
    path = root / spec["filename"]
    require(path.is_file(), f"Missing Actions artifact {spec['id']}: {path.name}")
    expected = {**expected, "run_context": (spec["context"], CONTEXT_SHA256)}
    members, receipt = {}, {}
    with path.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == spec["sha256"],
                f"Actions artifact SHA256 mismatch: {path.name}")
        stream.seek(0)
        with ZipFile(stream) as bundle:
            names = bundle.namelist()
            require(len(names) == len(set(names)), f"Duplicate member in {path.name}")
            for key, (name, sha256) in expected.items():
                require(name in names, f"Missing pinned member {name} in {path.name}")
                info = bundle.getinfo(name)
                require(not info.is_dir() and not stat.S_ISLNK(info.external_attr >> 16),
                        f"Invalid pinned member type: {name}")
                raw = bundle.read(info)
                require(hashlib.sha256(raw).hexdigest() == sha256, f"Pinned member SHA256 mismatch: {name}")
                members[key] = raw
                receipt[key] = {"member": name, "sha256": sha256}
    return members, {"artifact_id": spec["id"], "filename": path.name, "sha256": spec["sha256"],
                     "members": receipt}


def recover_actions_inputs(root, plan_path, *, destination=None):
    """Verify all artifacts and input hashes before publishing any model files."""
    root, plan_path = Path(root), Path(plan_path)
    raw_plan = plan_path.read_bytes()
    require(hashlib.sha256(raw_plan).hexdigest() == PLAN_SHA256,
            "Actions recovery requires the unchanged frozen development-smoke plan")
    plan = json.loads(raw_plan)
    source = plan["source"]
    repository = source["repository"].removeprefix("https://github.com/")
    prior = plan["prior"]
    common, prior_receipt = read_verified_members(root, "prior", {
        "prior": ("prior/prior.pt", prior["sha256"]),
        "prior_sidecar": ("prior/prior.json", prior["sidecar_sha256"]),
    })
    expected_context = {
        "repository": repository,
        "code_revision": source["training_revision"],
        "run_id": str(source["run_id"]),
        "run_attempt": str(source["run_attempt"]),
        "original_factory": source["factory"],
        "source_condition": "H1",
        "source_language_checkpoints_downloaded_or_resumed": False,
    }
    context = json.loads(common["run_context"])
    require(all(context.get(key) == value for key, value in expected_context.items())
            and context["fresh_seed_pairs"][plan["replica"]] == plan["seed_pair"],
            "Actions run provenance or fixed L1 seeds differ")

    recovered, receipts = {}, {"prior": prior_receipt}
    for language in plan["languages"]:
        checkpoint = plan["checkpoints"][language]
        trial = ARTIFACTS[language]["trial"]
        members, receipts[language] = read_verified_members(root, language, {
            "checkpoint": (f"{trial}/step-009600.pt", checkpoint["sha256"]),
            "sidecar": (f"{trial}/step-009600.json", checkpoint["sidecar_sha256"]),
            "config": (f"{trial}/config.json", source["blueprint_sha256"]),
        })
        require(members["run_context"] == common["run_context"], "Trial and prior provenance differ")
        sidecar = json.loads(members["sidecar"])
        require(sidecar["step"] == plan["fixed_l1_step"] and sidecar["sha256"] == checkpoint["sha256"]
                and sidecar["format"] == source["checkpoint_format"] and sidecar["kind"] == "development_only"
                and sidecar["excluded_from_research"] is True and sidecar["eligible_for_fresh_experiment"] is False,
                "Fixed development checkpoint sidecar differs")
        recovered[language] = members

    paths = {}
    if destination is not None:
        destination = Path(destination)
        destination.mkdir(parents=True, exist_ok=False)
        prior_dir = destination / "prior"
        prior_dir.mkdir()
        prior_paths = {"prior": prior_dir / "prior.pt", "prior_sidecar": prior_dir / "prior.json"}
        for key, path in prior_paths.items():
            path.write_bytes(common[key])
        for language, members in recovered.items():
            folder = destination / language
            folder.mkdir()
            paths[language] = {**prior_paths}
            for key, filename in (("checkpoint", "step-009600.pt"), ("sidecar", "step-009600.json"),
                                  ("config", "config.json")):
                path = folder / filename
                path.write_bytes(members[key])
                paths[language][key] = path
    return paths, {
        "transport": "github_actions_artifacts", "training_provenance": expected_context,
        "frozen_plan_sha256": PLAN_SHA256, "run_context_sha256": CONTEXT_SHA256,
        "artifacts": receipts, "eligible_for_fresh_experiment": False,
    }


def verify_archives_unchanged(root, proof):
    root = Path(root)
    require(all(file_sha(root / record["filename"]) == record["sha256"]
                for record in proof["artifacts"].values()), "Actions input archive changed during smoke")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", required=True, type=Path)
    args = parser.parse_args(argv)
    verify_core_sources(HERE / "configs/frozen-core-source-sha256.json")
    _, proof = recover_actions_inputs(args.artifacts, HERE / "configs/development-smoke.json")
    print(json.dumps(proof, indent=2))


if __name__ == "__main__":
    main()

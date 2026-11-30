"""Run the frozen 12-cell H1 v2 native validation cohort on Reboot."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import random
import signal
import sys
import time
import uuid

from run_smoke import HERE, LAB, file_sha, require, value_sha, write_json

import native_preflight as preflight


PREPARATION = HERE / "configs/native-v2-preparation.json"
PRESERVED = HERE / "results/2026-11-28-native-preparation/native-v2-manifest.json"
H1_PLAN = LAB / "configs/mastery-H-plan.json"
H1_REQUEST = LAB / "configs/mastery-H-run.request.json"
FORMAT = "h1-native-v2-development-v1"
SCOPE = {"kind": "development_only", "excluded_from_research": True,
         "eligible_for_l2": False, "eligible_for_fresh_experiment": False,
         "native_qualification_granted": False}
CHECKPOINT_EVERY = 200


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def inputs():
    from mutual_lab.world import Object, variants
    config, development, provenance = preflight.load_inputs()
    plan = preflight.validate_plan(read_json(PREPARATION))
    prepared = preflight.prepare_v2(config, development, plan)
    published = read_json(PRESERVED)
    for key in ("manifest", "plan_sha256", "fresh_cells", "native", "dev"):
        require(prepared[key] == published[key], "Preserved v2 preparation differs: " + key)
    parts = prepared["manifest"]["partitions"]
    splits = {name: tuple(scene for pair in parts[name]["pairs"]
                           for scene in variants(tuple(Object(**item) for item in pair)))
              for name in ("train", "dev", "native")}
    historical = read_json(H1_PLAN)
    request = read_json(H1_REQUEST)
    require(request["policy"] == "mixed_blocks" and request["fixed_prior_condition"] == "B1",
            "Historical H1 training policy differs")
    return config, plan, historical, request, prepared, splits, provenance


def cell_for(prepared, language, replica):
    return next(cell for cell in prepared["fresh_cells"]
                if (cell["language"], cell["replica"]) == (language, replica))


def location(root, cell):
    return root / "cells" / f'{cell["language"]}-r{cell["replica"]}'


@contextmanager
def locked(directory):
    # Reboot uses Linux advisory locks. A process crash releases the lock.
    import fcntl
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def prior_images(splits):
    from mutual_lab.development_world import render_scene
    images = [render_scene(scene) for scene in splits["train"]]
    require(len(images) == len(set(images)) == 160, "Expected exactly 160 unique v2 train PNGs")
    return images


def create_prior(root, plan, historical, splits):
    from mutual_lab.spatial_prior import pretrain_prior, save_prior_bundle
    directory = root / "prior"
    with locked(directory):
        path = directory / "prior.pt"
        require(not path.exists() and not path.with_suffix(".json").exists(),
                "Prior output already exists; retain the original prior and its report")
        settings = historical["metadata"]["b_prior"]
        bundle = pretrain_prior(prior_images(splits), seed=plan["prior_seed"],
                                dim=historical["model_profile"]["hidden_dim"], steps=settings["steps"],
                                batch_size=settings["batch_size"], learning_rate=settings["learning_rate"],
                                max_seconds=settings["max_seconds"])
        save_prior_bundle(bundle, path)
        require(bundle["report"]["status"] == "completed", "Prior failed; see its preserved report")
        return path


def read_prior(root, plan, historical, splits):
    from mutual_lab.spatial_prior import fit_pool_hash, load_prior_bundle
    pngs = prior_images(splits)
    prior = load_prior_bundle(root / "prior/prior.pt", expected_fit_pool_sha256=fit_pool_hash(pngs))
    report = prior["report"]
    settings = historical["metadata"]["b_prior"]
    require(report["seed"] == plan["prior_seed"] and report["image_count"] == 160
            and report["status"] == "completed" and report["steps"] == report["steps_completed"] == settings["steps"]
            and report["batch_size"] == settings["batch_size"] and report["learning_rate"] == settings["learning_rate"],
            "Prior settings differ from the v2 training plan")
    return prior


def execution_key(runtime, config, prepared, prior, historical):
    from h1_device import execution_identity
    return {"partition_sha256": prepared["manifest"]["partition_sha256"],
            "preparation_sha256": file_sha(PREPARATION), "h1_plan_sha256": file_sha(H1_PLAN),
            "h1_request_sha256": file_sha(H1_REQUEST), "config_sha256": value_sha(config.to_dict()),
            "model_profile_sha256": value_sha(historical["model_profile"]),
            "prior_sha256": prior["_bundle_sha256"], "execution": execution_identity(runtime),
            "source_sha256": {path.name: file_sha(path) for path in
                              (Path(__file__), HERE / "h1_device.py", HERE / "native_preflight.py", HERE / "run_smoke.py",
                               HERE / "native_v2_eval.py",
                               HERE.parent / "neural-device/device_lab/runtime.py",
                               HERE.parent / "neural-device/device_lab/backend.py")}}


def model_for(runtime, historical, prior, initial_seed):
    from h1_device import place_h1
    from mutual_lab.frozen_features import enforce_singleton_features
    from mutual_lab.producer_context import build_producer_context_model
    from mutual_lab.profiles import ModelProfile
    with runtime.torch.device("cpu"):
        model = build_producer_context_model(ModelProfile(**historical["model_profile"]),
                                             initial_seed, prior, condition="B1", context="object_moments")
    return place_h1(enforce_singleton_features(model), runtime)


def save_checkpoint(directory, state, torch):
    from h1_device import cpu_tree
    name = f'step-{state["step"]:06d}-{uuid.uuid4().hex}.pt'
    path = directory / name
    temporary = path.with_suffix(".tmp")
    try:
        with temporary.open("xb") as stream:
            torch.save(cpu_tree(state, torch), stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        write_json(directory / "latest.json",
                   {"format": FORMAT, "step": state["step"], "file": name, "sha256": file_sha(path)})
    finally:
        temporary.unlink(missing_ok=True)


def load_checkpoint(directory, torch, cell, identity):
    pointer = read_json(directory / "latest.json")
    name = pointer.get("file")
    require(type(name) is str and Path(name).name == name and name.endswith(".pt"), "Invalid checkpoint path")
    path = directory / name
    require(pointer["format"] == FORMAT and file_sha(path) == pointer["sha256"], "Checkpoint SHA256 mismatch")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    step = saved.get("step")
    require(saved["format"] == FORMAT and all(saved.get(k) == v for k, v in SCOPE.items())
            and saved["cell"] == cell and saved["identity"] == identity
            and type(step) is int and step == pointer["step"] and 0 <= step <= cell["fixed_final_step"],
            "Checkpoint scope, step, cell or execution identity differs")
    return saved


def training_update(torch, model, optimizer, batch, selected):
    optimizer.zero_grad(set_to_none=True)
    production = [dict(example, text=example["_first_caption"]) for example in batch]
    loss = model.grounding_loss(selected) + model.production_loss(production)
    require(bool(torch.isfinite(loss)), "Nonfinite L1 loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.understanding.parameters(), 1, error_if_nonfinite=True)
    torch.nn.utils.clip_grad_norm_(model.producer.parameters(), 1, error_if_nonfinite=True)
    optimizer.step()
    return float(loss.detach())


def train_cell(directory, runtime, identity, config, historical, request, prior, scenes, cell, *, resume, seconds):
    from h1_device import write_final_report
    from mutual_lab.development_world import make_examples, render_scene
    from mutual_lab.fit_distractors import build_fit_catalog, make_training_examples
    from mutual_lab.neural import digest
    from mutual_lab.spatial_prior import spatial_prior_hash

    torch = runtime.torch
    profile = config.native_training_profile
    seed = cell["training_seed"]
    rng = random.Random(seed)
    negative_rng = random.Random(seed + historical["negative_seed_offset"])
    torch.random.default_generator.manual_seed(seed)
    if runtime.device.type == "cuda":
        torch.cuda.manual_seed(seed)
    model = model_for(runtime, historical, prior, cell["initialization_seed"])
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=profile.learning_rate)
    frozen_prior = spatial_prior_hash(model)
    model_initial = digest(model.state_dict())
    examples = make_examples(model, scenes, cell["language"])
    catalog = build_fit_catalog(scenes, render_fn=render_scene)
    png_hashes = {png: file_hash for png, file_hash in zip(catalog.pngs, catalog.png_sha256)}

    step, stream_hash, timings, negative_counts = 0, "0" * 64, [], Counter()
    latest = directory / "latest.json"
    require(latest.exists() == resume,
            "Use --resume exactly when this cell has a published checkpoint")
    if resume:
        saved = load_checkpoint(directory, torch, cell, identity)
        require(saved["initial_model_sha256"] == model_initial, "Fresh model initialization no longer matches")
        model.load_state_dict(saved["weights"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        require(spatial_prior_hash(model) == frozen_prior, "Checkpoint changed the frozen prior")
        rng.setstate(saved["rng"])
        negative_rng.setstate(saved["negative_rng"])
        torch.random.set_rng_state(saved["torch_rng"])
        if runtime.device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"], runtime.device)
        step = saved["step"]
        stream_hash = saved["stream_sha256"]
        timings = saved["timings"]
        negative_counts.update(saved["negative_exposures"])

    def checkpoint():
        require(spatial_prior_hash(model) == frozen_prior, "Frozen visual prior changed")
        save_checkpoint(directory, {"format": FORMAT, **SCOPE, "identity": identity, "cell": cell,
            "step": step, "weights": model.state_dict(), "optimizer": optimizer.state_dict(),
            "rng": rng.getstate(), "negative_rng": negative_rng.getstate(),
            "torch_rng": torch.random.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(runtime.device) if runtime.device.type == "cuda" else None,
            "initial_model_sha256": model_initial, "frozen_prior_sha256": frozen_prior,
            "stream_sha256": stream_hash, "timings": timings,
            "negative_exposures": dict(negative_counts)}, torch)

    if not resume:
        checkpoint()
    last_published_step = step
    final = cell["fixed_final_step"]
    if step == final:
        report = {"format": FORMAT, **SCOPE, "cell": cell, "execution": runtime.describe(),
                  "status": "completed", "step": step, "stream_sha256": stream_hash,
                  "timings": timings, "negative_exposures": dict(negative_counts), "prior_sha256": frozen_prior}
        write_json(directory / "training.json", report)
        return report
    end = time.monotonic() + seconds
    attempt = directory / f"attempt-{uuid.uuid4().hex}.json"
    status = {"format": FORMAT, **SCOPE, "cell": cell, "execution": runtime.describe(),
              "start_step": step, "wall_limit_seconds": seconds, "status": "running"}
    write_json(attempt, status)
    try:
        while step < final and time.monotonic() < end:
            first = step
            peak = reserved = None
            if runtime.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(runtime.device)
            runtime.synchronize()
            start = time.perf_counter()
            while step < final and step - first < CHECKPOINT_EVERY and time.monotonic() < end:
                batch = rng.choices(examples, k=profile.batch_size)
                selected, exposure = make_training_examples(batch, catalog, negative_rng,
                    exposure_offset=step * len(batch), policy=request["policy"])
                loss = training_update(torch, model, optimizer, batch, selected)
                stream_hash = value_sha([stream_hash, [[row["_scene_key"], row["text"], row["answer"],
                    [png_hashes[png] for png in row["choices"]]] for row in selected]])
                negative_counts.update(exposure)
                step += 1
            runtime.synchronize()
            wall = time.perf_counter() - start
            if step == first:
                break
            if runtime.device.type == "cuda":
                peak = torch.cuda.max_memory_allocated(runtime.device)
                reserved = torch.cuda.max_memory_reserved(runtime.device)
            timings.append({"start_step": first, "end_step": step, "wall_seconds": wall,
                            "steps_per_second": (step - first) / wall, "last_loss": loss,
                            "peak_allocated_bytes": peak, "peak_reserved_bytes": reserved})
            checkpoint()
            last_published_step = step
        status["status"] = "completed" if step == final else "time_limit"
        report = {**status, "step": step, "stream_sha256": stream_hash, "timings": timings,
                  "negative_exposures": dict(negative_counts), "prior_sha256": frozen_prior}
        write_json(directory / "training.json", report)
        return report
    except BaseException as exc:
        status.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                      error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        status["last_published_step"] = last_published_step
        write_final_report(attempt, status)


def install_stop_handler():
    def terminate(_signal, _frame):
        raise KeyboardInterrupt("SIGTERM received; resume from the last published checkpoint")
    signal.signal(signal.SIGTERM, terminate)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "prior", "train", "evaluate"):
        command = commands.add_parser(name)
        command.add_argument("--output", type=Path, required=True)
        if name in {"train", "evaluate"}:
            command.add_argument("--device", default="cpu")
            command.add_argument("--allocated-gpu", action="store_true")
        if name == "train":
            command.add_argument("--language", choices=("ko", "ja", "en", "es"), required=True)
            command.add_argument("--replica", type=int, choices=(0, 1, 2), required=True)
            command.add_argument("--resume", action="store_true")
            command.add_argument("--seconds", type=float, default=3300)
    args = parser.parse_args(argv)
    root = args.output.resolve()
    config, plan, historical, request, prepared, splits, provenance = inputs()
    plan_path = root / "run-plan.json"
    envelope = {"format": FORMAT, **SCOPE, "preparation": prepared, "provenance": provenance,
                "historical_plan_sha256": file_sha(H1_PLAN), "historical_request_sha256": file_sha(H1_REQUEST),
                "policy": request["policy"], "checkpoint_every_steps": CHECKPOINT_EVERY}
    if args.command == "plan":
        with locked(root):
            require(not plan_path.exists(), "Run plan already exists")
            write_json(plan_path, envelope)
        print(plan_path)
        return 0
    require(read_json(plan_path) == envelope, "Run plan does not match the frozen inputs")
    if args.command == "prior":
        print(create_prior(root, plan, historical, splits))
        return 0
    from h1_device import runtime_for
    runtime = runtime_for(args.device, allocated_gpu=args.allocated_gpu)
    prior = read_prior(root, plan, historical, splits)
    identity = execution_key(runtime, config, prepared, prior, historical)
    if args.command == "evaluate":
        from native_v2_eval import evaluate
        print(evaluate(root, runtime, identity, config, historical, prior, prepared, plan, splits["native"]))
        return 0
    require(math.isfinite(args.seconds) and 0 < args.seconds <= historical["max_trial_seconds"],
            "A training segment must fit the frozen per-trial wall budget")
    install_stop_handler()
    cell = cell_for(prepared, args.language, args.replica)
    directory = location(root, cell)
    with locked(directory):
        report = train_cell(directory, runtime, identity, config, historical, request, prior,
                            splits["train"], cell, resume=args.resume, seconds=args.seconds)
    print(f'{directory}: {report["status"]} at step {report["step"]}')
    return 0 if report["status"] == "completed" else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(130) from error

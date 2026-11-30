"""Score the 12 fixed final checkpoints on the v2 native partition only."""
from uuid import uuid4

from native_v2 import FORMAT, SCOPE, load_checkpoint, location, locked, model_for, read_json
from run_smoke import file_sha, require, write_json


def checked_predictions(model, torch):
    def predict(text, choices):
        with torch.no_grad():
            logits = model.comprehension_logits([text], [choices])
            require(bool(torch.isfinite(logits).all()), "Nonfinite comprehension logits")
            return int(logits[0].argmax())

    def check_producer(_module, _args, output):
        require(bool(torch.isfinite(output[0]).all()), "Nonfinite generation logits")

    model.predict = predict
    return model.producer.register_forward_hook(check_producer)


def generation_rates(rows):
    def valid(row):
        return row["terminated"] and not row["invalid_encoding"] and not row["special_tokens_in_body"]

    def preserved(row, key):
        parsed = row["recognized_meaning"]
        target = row["scene"]
        return valid(row) and parsed is not None and all(
            parsed[role][key] == target[role][key] for role in ("subject", "object"))

    return {"valid_generations": sum(valid(row) and row["exact_match"] for row in rows),
            "color_preserved": sum(preserved(row, "color") for row in rows),
            "shape_preserved": sum(preserved(row, "shape") for row in rows),
            "role_and_relation_verified": sum(valid(row) and row["recognized_semantic_correct"] is True for row in rows),
            "scheduled_scenes": len(rows)}


def fingerprint(torch, device, model):
    from mutual_lab.neural import digest
    return digest({"model": model.state_dict(), "cpu_rng": torch.random.get_rng_state(),
                   "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None})


def score(runtime, model, scenes, probes, language, prepared, plan):
    from mutual_lab import development_world as world
    from mutual_lab.world import variants
    torch = runtime.torch
    before = fingerprint(torch, runtime.device, model)
    hook = checked_predictions(model, torch)
    try:
        examples = world.make_examples(model, scenes, language)
        predictions = []
        with torch.no_grad():
            for scene, offset in zip(scenes, range(0, len(examples), 4)):
                for template, example in enumerate(examples[offset:offset + 4]):
                    pick = model.predict(example["text"], example["choices"])
                    predictions.append({"scene": scene.to_dict(), "template_index": template,
                        "text": example["text"], "answer": example["answer"], "prediction": pick,
                        "predicted_scene": variants(scene.group)[pick].to_dict()})
            generations = [world.grade_generation(model.generate_with_trace(world.render_scene(scene)), scene, language)
                           for scene in scenes]
            contrasts = world.score_development_contrasts(model, probes, language)
    finally:
        hook.remove()
    require(before == fingerprint(torch, runtime.device, model), "Evaluation changed model or RNG")
    require(len(generations) == prepared["native"]["scene_count"]
            and len(predictions) == 4 * len(generations), "Native comprehension/generation denominators differ")
    for category, values in contrasts["categories"].items():
        expected = prepared["native"]["diagnostics"][category]
        actual = contrasts["availability"][category]
        require(actual["available"] == expected["available_anchors"] >= plan["contrast_min_anchors"]
                and actual["available_object_pairs"] == expected["available_object_pairs"] >= plan["contrast_min_pairs"]
                and values["items"] == expected["planned_binary_queries"], "Native probe coverage differs: " + category)
    generation = generation_rates(generations)
    accuracies = {"comprehension": sum(row["prediction"] == row["answer"] for row in predictions) / len(predictions),
                  "generation": generation["valid_generations"] / len(generations),
                  **{name: values["accuracy"] for name, values in contrasts["categories"].items()}}
    require(len(accuracies) == 6, "Expected six fixed native metrics")
    return {"raw_accuracies": accuracies, "coverage_pass": True,
            "passes_all_six": all(value >= plan["all_six_raw_accuracy_min"] for value in accuracies.values()),
            "scheduled_comprehension": len(predictions), "generation_diagnostics": generation,
            "comprehension_predictions": predictions, "generations": generations, "binary_diagnostics": contrasts}


def evaluate(root, runtime, identity, config, historical, prior, prepared, plan, scenes):
    from h1_device import write_final_report
    from mutual_lab import development_world as world
    from mutual_lab.spatial_prior import spatial_prior_hash
    torch = runtime.torch
    directory = root / "evaluation"
    with locked(directory):
        summary_path = directory / "summary.json"
        require(not summary_path.exists(), "Final v2 evaluation has already been published")
        cells = prepared["fresh_cells"]
        require(len(cells) == 12, "Expected all twelve fixed cells")
        checkpoints = {}
        for cell in cells:
            folder = location(root, cell)
            pointer = read_json(folder / "latest.json")
            saved = load_checkpoint(folder, torch, cell, identity)
            require(saved["step"] == cell["fixed_final_step"], "All twelve fixed final checkpoints are required")
            checkpoints[folder.name] = pointer
        probes = world.build_development_contrasts(config, {"train": (), "dev": scenes})
        records = {}
        for cell in cells:
            folder = location(root, cell)
            checkpoint = checkpoints[folder.name]
            source = {"cell": cell, "checkpoint_sha256": checkpoint["sha256"], "identity": identity}
            path = directory / f"{folder.name}.json"
            if path.exists():
                recorded = read_json(path)
                require(recorded["source"] == source and recorded["status"] == "completed",
                        "Existing evaluation record differs")
            else:
                try:
                    saved = load_checkpoint(folder, torch, cell, identity)
                    require(read_json(folder / "latest.json") == checkpoint, "Checkpoint changed after admission")
                    model = model_for(runtime, historical, prior, cell["initialization_seed"])
                    model.load_state_dict(saved["weights"], strict=True)
                    model.eval()
                    require(spatial_prior_hash(model) == saved["frozen_prior_sha256"]
                            == prior["report"]["trained_prior_sha256"], "Frozen prior differs")
                    result = score(runtime, model, scenes, probes, cell["language"], prepared, plan)
                    recorded = {"format": FORMAT, **SCOPE, "source": source, "status": "completed", **result}
                    write_json(path, recorded)
                except BaseException as error:
                    write_final_report(directory / f"{folder.name}-failed-{uuid4().hex}.json",
                               {"format": FORMAT, **SCOPE, "source": source,
                                "status": "failed", "error": f"{type(error).__name__}: {error}"})
                    raise
            records[folder.name] = {"passes_all_six": recorded["passes_all_six"],
                                    "raw_accuracies": recorded["raw_accuracies"], "report_sha256": file_sha(path)}
        write_json(summary_path, {"format": FORMAT, **SCOPE, "status": "completed",
            "all_twelve_pass": all(row["passes_all_six"] for row in records.values()),
            "evaluation_scope": "v2 native only; legacy protected partitions unused", "cells": records})
    return summary_path

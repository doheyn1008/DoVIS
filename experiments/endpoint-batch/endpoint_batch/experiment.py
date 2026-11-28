"""Endpoint orchestration with the original prompts, images and metric functions.

The historical 42-file mutual_lab package remains byte-for-byte frozen. A parity
test compares this lifecycle with its original endpoint runner. All scientific
input construction, answer parsing and score calculations are reused directly.
"""
import hashlib
import json
from pathlib import Path
import random
import time

from mutual_lab.agents import EndpointAgent, choose, observe, speak
from mutual_lab.images import choice_sheet
from mutual_lab.metrics import evaluate, raw_threshold, summarize_points
from mutual_lab.prompts import PROMPTS
from mutual_lab.runner import ExperimentFailed
from mutual_lab.storage import RunStore, now, write_json
from mutual_lab.world import make_dataset

from . import LAB, __version__
from .client import EndpointFailure, RoutedTransport


def provenance():
    roots = (Path(__file__).parent, LAB / "mutual_lab")
    files = {str(p.relative_to(LAB.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
             for root in roots for p in sorted(root.glob("*.py"))}
    return {"infrastructure_version": __version__, "source_sha256": files,
            "prompt_version": "unchanged-mutual-lab-prompts",
            "prompts_sha256": hashlib.sha256(json.dumps(PROMPTS, sort_keys=True).encode()).hexdigest(),
            "deterministic_reproduction_guaranteed": False,
            "model_weights_trained_or_modified": False}


class RunFailure(ExperimentFailed):
    def __init__(self, message, path, kind, retryable=False):
        super().__init__(message, path)
        self.kind, self.retryable = kind, retryable


def prepare(settings, output, context, smoke_only=False):
    safe_settings = settings.to_dict()  # Refuse secret aliases before RunStore writes any files.
    config = settings.experiment.validate()
    if (4 if smoke_only else config.request_upper_bound()) > config.max_requests:
        raise ValueError("Experiment exceeds the explicit request budget")
    store = RunStore(output, config)
    write_json(store.path / "runtime.json", {"settings": safe_settings, "context": context,
                                           "provenance": provenance()})
    transport = RoutedTransport(settings, store.event)
    agents = [EndpointAgent(a, config, transport) for a in config.agents]
    return config, store, transport, agents


def run_experiment(settings, output="runs", context=None):
    started = time.monotonic()
    config, store, transport, agents = prepare(settings, output, context or {})
    dataset = make_dataset(config)
    points, exchange, reason = [], 0, "max_exchanges"
    limitations = ["Fixed weights; only bounded conversation history changes (in-context adaptation).",
        "Initial foreign-language knowledge is unverified; native-language prompting does not remove it.",
        "Model servers must be stateless between requests and isolated from external tools.",
        "A restricted colored-shape task is not general language comprehension.",
        "Checkpoint intervals locate threshold times only to sampled exchanges.",
        "Repeated use of fixed probes supports comparison but is not an independent final test.",
        "Wilson intervals are descriptive item-level intervals; probes within object pairs are correlated.",
        "A declared revision or server fingerprint is not independent verification of loaded weights.",
        "Seeds and temperature do not guarantee identical responses across runs or servers."]
    if settings.external_evaluator:
        limitations.append("Explicit external evaluator: scores are that model's comprehension of the learner history, not direct evidence of the dialogue model's own comprehension.")
    if any(e.backend == "mock" for e in settings.endpoints.values()):
        limitations.append("Offline fixture outputs are infrastructure checks, not model ability results.")

    def snapshot(status, error=None, kind=None, retryable=False):
        summary = {"schema_version": 1, "run_id": store.run_id, "status": status, "mode": "endpoint",
            "learning_mode": "bounded_context_adaptation", "analysis_eligibility": "not a qualified monolingual persistent learner",
            "seed": config.seed, "started_at": store.started_at, "updated_at": now(),
            "exchanges_completed": exchange, "utterances_completed": 2 * exchange,
            "threshold": config.threshold, "threshold_scale": config.evaluation_profile.threshold_scale,
            "threshold_raw_equivalent": raw_threshold(config.threshold, config.evaluation_profile.threshold_scale),
            "sustained_checks": config.sustained_checks, "stop_reason": reason if status == "completed" else None,
            "dataset_sha256": dataset.fingerprint, "transport": transport.budget.to_dict(),
            "agents": [a.config.__dict__ for a in agents], "endpoint_routes": settings.routes,
            "evaluation_model_role": "external_evaluator_proxy" if settings.external_evaluator else "learner_self_comprehension",
            "context": context or {}, "elapsed_seconds": time.monotonic() - started,
            "directions": summarize_points(points, config.threshold, config.sustained_checks,
                config.evaluation_profile.threshold_scale, config.evaluation_profile.common_horizon, status) if points else [],
            "limitations": limitations, "error": error, "error_kind": kind, "retryable": retryable}
        write_json(store.path / "summary.json", summary)
        return summary

    def checkpoint():
        current = evaluate(agents, dataset, captions, exchange, config.effective_seed("evaluation"))
        points.extend(current)
        store.metrics(points)
        store.event({"type": "evaluation", "exchange": exchange, "points": current})
        snapshot("running")

    def should_stop():
        directions = summarize_points(points, config.threshold, config.sustained_checks,
                                      config.evaluation_profile.threshold_scale)
        return config.stop_on_threshold and len(directions) == 2 and all(
            d["threshold_outcome"] == "reached" for d in directions)

    snapshot("running")
    try:
        data = dataset.to_dict()
        data.update(fingerprint=dataset.fingerprint, train_images=[store.image(s) for s in dataset.train])
        for i, probe in enumerate(dataset.probes):
            name = f"probe-{i:04d}.png"
            (store.path / "assets" / name).write_bytes(choice_sheet(probe.choices))
            data["probes"][i]["choice_image"] = name
        write_json(store.path / "dataset.json", data)
        store.event({"type": "run_started", "mode": "endpoint", "seed": config.seed,
                     "planned_request_upper_bound": config.request_upper_bound()})
        captions = {a.config.name: [speak(a, p.scene, frozen=True) for p in dataset.probes] for a in agents}
        write_json(store.path / "frozen_captions.json", captions)
        checkpoint()
        if should_stop():
            reason = "sustained_threshold_both_directions"
        else:
            rng = random.Random(config.effective_seed("dialogue") + 104729)
            order = list(dataset.train)
            rng.shuffle(order)
            for next_exchange in range(1, config.max_exchanges + 1):
                offset = (next_exchange - 1) % len(order)
                if offset == 0 and next_exchange > 1:
                    rng.shuffle(order)
                scene = order[offset]
                first, second = (agents[0], agents[1]) if next_exchange % 2 else (agents[1], agents[0])
                first_text = speak(first, scene)
                second_text = speak(second, scene, first_text)
                observe(second, scene, first_text)
                observe(first, scene, second_text)
                exchange = next_exchange
                store.event({"type": "dialogue", "exchange": exchange, "image": store.image(scene),
                    "messages": [{"speaker": first.config.name, "language": first.config.language, "text": first_text},
                                 {"speaker": second.config.name, "language": second.config.language, "text": second_text}]})
                if exchange % config.eval_every == 0 or exchange == config.max_exchanges:
                    checkpoint()
                    if should_stop():
                        reason = "sustained_threshold_both_directions"
                        break
        snapshot("completed")
        store.event({"type": "run_completed", "exchange": exchange, "stop_reason": reason})
        return store.path
    except (Exception, KeyboardInterrupt) as exc:
        status = "cancelled" if isinstance(exc, KeyboardInterrupt) else "failed"
        kind = getattr(exc, "kind", "interrupted" if status == "cancelled" else type(exc).__name__)
        retryable = getattr(exc, "retryable", status == "cancelled")
        message = f"{type(exc).__name__}: {exc}"
        snapshot(status, message, kind, retryable)
        store.event({"type": "run_failed", "exchange": exchange, "error": message, "error_kind": kind})
        raise RunFailure(message, store.path, kind, retryable) from None


def smoke(settings, output="runs/smoke"):
    config, store, transport, agents = prepare(settings, output, {"kind": "protocol_smoke"}, smoke_only=True)
    probe = make_dataset(config).probes[0]
    try:
        texts = [speak(a, probe.scene, frozen=True) for a in agents]
        choices = [choose(a, texts[1-i], probe.choices, random.Random(config.seed))[0] for i, a in enumerate(agents)]
        if any(c is None for c in choices):
            raise EndpointFailure("invalid_response", "Smoke evaluator response is not a valid choice")
        write_json(store.path / "smoke.json", {"status": "completed", "kind": "protocol_smoke",
            "requests": transport.budget.used, "speeches": texts, "choice_format_valid": True,
            "comprehension_score": None, "gpu_compatibility_verified": False})
        return store.path
    except (Exception, KeyboardInterrupt) as exc:
        write_json(store.path / "smoke.json", {"status": "failed", "kind": "protocol_smoke", "error": str(exc)})
        raise RunFailure(str(exc), store.path, getattr(exc, "kind", "smoke_failure")) from None

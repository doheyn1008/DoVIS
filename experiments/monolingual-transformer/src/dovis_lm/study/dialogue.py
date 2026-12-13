"""Open two-agent interaction with private situations and symmetric updates."""

from contextlib import closing
from math import isfinite
import re
import sqlite3

from .common import LANGUAGES, fresh_dir, lexical, locked_jsonl, text_field, write_json
from .dataset import _allowed_script, _overlap, admit_text, index_protected
from .engine import execution, save_checkpoint
from .evaluation import load_items


def load_scenarios(path, expected, protected, protected_sha, languages, detector=None):
    tests = load_items(protected, protected_sha)
    protected_families = {item["family"] for item in tests}
    seen = set()
    result = []
    with closing(sqlite3.connect(":memory:")) as index:
        index_protected(index, tests)
        for row in locked_jsonl(path, expected):
            identifier = text_field(row, "id")
            family = text_field(row, "family")
            event = text_field(row, "event")
            if (identifier in seen or family in protected_families or re.fullmatch(r"[0-9:./ -]{1,24}", event) is None
                    or not isinstance(row.get("private"), dict) or set(row["private"]) != set(languages)):
                raise ValueError(f"Duplicate, protected or invalid scenario: {identifier}")
            for language in languages:
                text = text_field(row["private"], language)
                if (len(text.encode("utf-8")) > 4096
                        or _overlap(index, lexical(text), check_train=False) == "protected_overlap"):
                    raise ValueError(f"Scenario text exceeds limits or overlaps protected evaluation: {identifier}")
                if ((detector is not None and admit_text(text, language, detector) is not None)
                        or (detector is None and not _allowed_script(text, language))):
                    raise ValueError(f"Scenario private text did not pass its own language boundary: {identifier}")
            result.append(row)
            seen.add(identifier)
    if not result:
        raise ValueError("No interaction scenarios")
    return result


def converse(agents, scenarios, *, rounds, max_new, mode, lr):
    """A round shows both agents the previous transcript before either new reply is published."""
    if (len(agents) != 2 or len({agent.language for agent in agents}) != 2 or mode not in ("online", "frozen")
            or type(rounds) is not int or rounds < 1 or type(max_new) is not int or max_new < 1
            or max_new >= min(agent.context for agent in agents) or not isfinite(lr) or lr <= 0):
        raise ValueError("Invalid two-agent protocol")
    records = []
    for scenario in scenarios:
        transcript = []
        for number in range(1, rounds + 1):
            proposed = []
            for agent in agents:
                history = tuple(("assistant" if row["sender"] == agent.language else "user", row["text"])
                                for row in transcript)
                previous_truncation = agent.truncated_prompts
                reply = agent.generate(history, max_new=max_new,
                                       situation=f'{scenario["event"]}\n{scenario["private"][agent.language]}')
                if len(reply.encode("utf-8")) > 4096:
                    raise ValueError("Generated utterance exceeds the byte limit")
                proposed.append({"sender": agent.language, "round": number, "text": reply,
                                 "bytes": len(reply.encode("utf-8")),
                                 "prompt_truncated": agent.truncated_prompts != previous_truncation})
            if mode == "online":
                # Check the budget in both directions before changing either agent.
                for agent, received in zip(agents, reversed(proposed), strict=True):
                    if len(agent.encode(received["text"])) + 1 > agent.context:
                        raise ValueError("Received utterance exceeds the learner's context")
            for agent, received in zip(agents, reversed(proposed), strict=True):
                actual = len(agent.encode(received["text"])) + 1 if received["text"] else 0
                received["learner"] = agent.language
                received["receiver_tokens"] = actual
                received["update"] = agent.learn(received["text"], lr) if mode == "online" else None
            transcript.extend(proposed)
        records.append({"id": scenario["id"], "family": scenario["family"], "event": scenario["event"],
                        "transcript": transcript})
    return records


def run(agents, scenarios_path, scenarios_sha, protected, protected_sha, output, *, rounds, max_new, mode, lr,
        detector=None):
    languages = [a.language for a in agents]
    if (len(set(languages)) != 2 or not set(languages) <= set(LANGUAGES)
            or any(a.settings["protected_sha256"] != protected_sha for a in agents)
            or any(a.state.get("adaptation") for a in agents)
            or len({a.settings["purpose"] for a in agents}) != 1
            or len({a.settings["tokenizer_sha256"] for a in agents}) != 2
            or len({a.settings["corpus_sha256"] for a in agents}) != 1):
        raise ValueError("Pair requires independent native tokenizers from one locked corpus and two scratch baselines")
    if agents[0].settings["purpose"] == "research" and (detector is None or any(
            agent.settings["detector"] != detector.evidence for agent in agents)):
        raise ValueError("Research scenarios require the original approved training language detector")
    scenarios = load_scenarios(scenarios_path, scenarios_sha, protected, protected_sha, languages, detector)
    with fresh_dir(output) as stage:
        records = converse(agents, scenarios, rounds=rounds, max_new=max_new, mode=mode, lr=lr)
        lineage = {"mode": mode, "scenario_sha256": scenarios_sha, "protected_sha256": protected_sha,
                   "rounds": rounds, "max_new_tokens": max_new, "learning_rate": lr if mode == "online" else None,
                   "parent_checkpoints": {a.language: a.sha for a in agents}}
        checkpoints = {}
        if mode == "online":
            for agent in agents:
                name = f"adapted-{agent.language}.pt"
                sha = save_checkpoint(stage / name, {**agent.state, "adaptation": lineage,
                    "model": agent.model.state_dict(), "execution": execution(agent.runtime)}, agent.runtime.torch)
                checkpoints[agent.language] = {"path": name, "sha256": sha}
        result = {"format": "dovis-dialogue-v1", "status": "completed", "lineage": lineage,
                  "language_order": languages, "episodes": records, "adapted": checkpoints}
        write_json(stage / "dialogue.json", result)
    return result

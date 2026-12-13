"""Read-only native and transfer tests with separate objective and human rubrics."""

from collections import defaultdict
import re
import unicodedata

from .common import LANGUAGES, digest, lexical, locked_jsonl, text_field


STAGES = {
    "foundation": {"comprehension", "grammar", "semantics"},
    "production": {"generation", "qa"},
    "interaction": {"context", "dialogue"},
}
RUBRICS = {"fluency", "grammar", "meaning", "grounding", "continuity", "appropriateness"}
CHOICE_FORMAT = {"ko": "번호 하나만 답하세요.", "ja": "番号だけで答えてください。",
                 "en": "Reply with one option number.", "es": "Responde solo con el número de la opción."}


def load_items(path, expected):
    items = []
    ids = set()
    families = {}
    for item in locked_jsonl(path, expected):
        identifier = text_field(item, "id")
        family = text_field(item, "family")
        text_field(item, "reference")
        language = item.get("language")
        stage = text_field(item, "stage")
        split = item.get("split")
        skill = text_field(item, "skill")
        turns = item.get("turns")
        if (identifier in ids or language not in LANGUAGES or split not in ("dev", "test")
                or skill not in STAGES.get(stage, set())
                or not isinstance(turns, list) or not 1 <= len(turns) <= 12):
            raise ValueError(f"Invalid evaluation item: {identifier}")
        if skill in ("context", "dialogue") and len(turns) < 2:
            raise ValueError(f"{skill} requires at least two turns")
        if families.setdefault(family, split) != split:
            raise ValueError(f"Evaluation family crosses dev and test: {family}")
        for turn in turns:
            text_field(turn, "user")
            _validate_turn(turn)
        if "lm_text" in item and len(lexical(text_field(item, "lm_text"))) < 12:
            raise ValueError("Held-out language-model text must be substantive")
        if not any(len(lexical(turn["user"])) >= 12 for turn in turns):
            raise ValueError(f"Evaluation item needs a substantive protected prompt: {identifier}")
        items.append(item)
        ids.add(identifier)
    if not items:
        raise ValueError("Protected evaluation bundle is empty")
    return items


def _validate_turn(turn):
    score = turn.get("scoring")
    if score == "exact":
        options = turn.get("answers")
        if not _strings(options):
            raise ValueError("Exact evaluation requires answer aliases")
    elif score == "choice":
        options = turn.get("choices")
        if not _strings(options) or len(options) > 9 or len(options) < 2:
            raise ValueError("Choice evaluation requires 2–9 options")
        if len(set(options)) != len(options) or type(turn.get("correct")) is not int or not 1 <= turn["correct"] <= len(options):
            raise ValueError("Invalid correct choice")
    elif score == "human":
        criteria = turn.get("rubric")
        if not isinstance(criteria, dict) or not criteria or criteria.keys() - RUBRICS or not _strings(list(criteria.values())):
            raise ValueError("Human evaluation needs documented rubric criteria")
        if "reference_answer" in turn:
            text_field(turn, "reference_answer")
    elif score != "context_only":
        raise ValueError(f"Unknown scoring method: {score}")


def _strings(value):
    return isinstance(value, list) and bool(value) and all(isinstance(x, str) and x.strip() for x in value)


def protected_texts(item):
    fragments = [item["lm_text"]] if "lm_text" in item else []
    for turn in item["turns"]:
        fragments.append(turn["user"])
        fragments.extend(turn.get("choices", ()))
        fragments.extend(turn.get("answers", ()))
        if "reference_answer" in turn:
            fragments.append(turn["reference_answer"])
        fragments.extend(turn.get("rubric", {}).values())
    return tuple(dict.fromkeys(fragments + ["\n".join(turn["user"] for turn in item["turns"])]))


def score_turn(turn, reply):
    method = turn["scoring"]
    if method == "choice":
        match = re.fullmatch(r"\s*([1-9])(?:[.)])?\s*", unicodedata.normalize("NFKC", reply))
        return int(bool(match and int(match[1]) == turn["correct"]))
    if method == "exact":
        return int(_answer(reply) in {_answer(x) for x in turn["answers"]})
    return None


def _answer(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def evaluate(items, generator, *, language, split, stages, checkpoint_sha256, step, mode="native"):
    stages = set(stages)
    if not stages or stages - STAGES.keys() or language not in LANGUAGES or split not in ("dev", "test"):
        raise ValueError("Unknown evaluation language, split or stage")
    examples = []
    for item in items:
        if item["language"] != language or item["split"] != split or item["stage"] not in stages:
            continue
        history = []
        for number, turn in enumerate(item["turns"], 1):
            prompt = turn["user"]
            if turn["scoring"] == "choice":
                prompt += "\n" + "\n".join(f"{i}. {x}" for i, x in enumerate(turn["choices"], 1))
                prompt += "\n" + CHOICE_FORMAT[language]
            history.append(("user", prompt))
            context = tuple(history)
            reply = generator(tuple(history))
            if not isinstance(reply, str):
                raise ValueError("Generator must return text")
            history.append(("assistant", reply))
            if turn["scoring"] == "context_only":
                continue
            examples.append({
                "item": item["id"], "family": item["family"], "turn": number, "stage": item["stage"],
                "skill": item["skill"], "scoring": turn["scoring"], "prompt": prompt,
                "context": context,
                "reply": reply, "reply_sha256": digest(reply.encode("utf-8")),
                "correct": score_turn(turn, reply), "rubric": turn.get("rubric"),
            })
    if not examples:
        raise ValueError("Requested evaluation selection has no scored examples")
    return {"checkpoint_sha256": checkpoint_sha256, "step": step, "language": language, "split": split,
            "mode": mode, "examples": examples, "skills": summarize(examples),
            "missing_skills": sorted(set().union(*(STAGES[stage] for stage in stages))
                                     - {row["skill"] for row in examples})}


def summarize(examples):
    buckets = defaultdict(list)
    for row in examples:
        buckets[row["skill"]].append(row)
    result = {}
    for skill, rows in sorted(buckets.items()):
        objective = [row["correct"] for row in rows if row["correct"] is not None]
        ratings = [score for row in rows for score in row.get("human_scores", ())]
        pending = sum(row["scoring"] == "human" and not row.get("human_scores") for row in rows)
        result[skill] = {"examples": len(rows), "objective_n": len(objective),
                         "accuracy": sum(objective) / len(objective) if objective else None,
                         "human_n": len(ratings), "human_pending": pending,
                         "human_mean_1_to_5": sum(ratings) / len(ratings) if ratings else None}
    return result


def apply_ratings(report, ratings):
    """Attach independent human scores to unchanged, hash-matched generations."""
    targets = {(row["item"], row["turn"]): row for row in report["examples"] if row["scoring"] == "human"}
    attached = defaultdict(list)
    seen = set()
    for rating in ratings:
        key = (text_field(rating, "item"), rating.get("turn"))
        who = text_field(rating, "rater")
        sample = targets.get(key)
        scores = rating.get("scores")
        if ((key, who) in seen or sample is None or rating.get("checkpoint_sha256") != report["checkpoint_sha256"]
                or rating.get("reply_sha256") != sample["reply_sha256"] or not isinstance(scores, dict)
                or scores.keys() != sample["rubric"].keys()
                or any(type(value) is not int or not 1 <= value <= 5 for value in scores.values())):
            raise ValueError("Rating is duplicate, out of rubric, or refers to different output")
        attached[key].append(scores)
        seen.add((key, who))
    examples = []
    for row in report["examples"]:
        entries = attached.get((row["item"], row["turn"]), ())
        result = {**row}
        if entries:
            result["human_scores"] = [sum(x.values()) / len(x) for x in entries]
            result["human_rubric_means"] = {name: sum(x[name] for x in entries) / len(entries)
                                            for name in row["rubric"]}
        examples.append(result)
    return {**report, "examples": examples, "skills": summarize(examples)}

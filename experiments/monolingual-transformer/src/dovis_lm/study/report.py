"""Produce comparable checkpoint plots and escaped, local generation reports."""

import csv
import html
from pathlib import Path

from .common import fresh_dir, write_json
from .engine import read_locked_json


def render(runs, scores, output):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    if not runs:
        raise ValueError("At least one locked training run is required")
    base = runs[0]["settings"]
    records = {}
    for run in runs:
        if (run["format"] != "dovis-language-run-v1" or run["status"] != "completed" or run["settings"] != base
                or run["execution"] != runs[0]["execution"]):
            raise ValueError("Timeline requires completed segments of the same schedule and runtime")
        if records and run["resume_sha256"] != records[max(records)]["checkpoint_sha256"]:
            raise ValueError("Run segments are not exact continuations of one another")
        for row in run["rows"]:
            records.setdefault(row["step"], row)
    score_by_step = {}
    if scores:
        keys = ("protected_sha256", "language", "split", "mode", "stages", "max_new_tokens", "tokenizer_sha256")
        cohort = tuple(scores[0][key] for key in keys)
        for report in scores:
            step = report["step"]
            if (report.get("format") != "dovis-language-evaluation-v1" or step in score_by_step or step not in records
                    or report["checkpoint_sha256"] != records[step]["checkpoint_sha256"]
                    or report["protected_sha256"] != base["protected_sha256"]
                    or report["tokenizer_sha256"] != base["tokenizer_sha256"]
                    or tuple(report[key] for key in keys) != cohort):
                raise ValueError("Evaluation report has different checkpoint or evaluation cohort")
            score_by_step[step] = report

    with fresh_dir(output) as stage:
        steps = sorted(records)
        with (stage / "timeline.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("step", "train_tokens", "interval_train_loss", "heldout_loss", "heldout_tokens",
                             "heldout_perplexity", "checkpoint_sha256"))
            for step in steps:
                row = records[step]
                intrinsic = score_by_step.get(step, {}).get("intrinsic") or {}
                writer.writerow((step, row["tokens"], row["train_loss"], intrinsic.get("loss"), intrinsic.get("tokens"),
                                 intrinsic.get("perplexity"), row["checkpoint_sha256"]))

        fig, axis = plt.subplots(layout="constrained")
        points = [records[step] for step in steps if records[step]["train_loss"] is not None]
        axis.plot([row["tokens"] for row in points], [row["train_loss"] for row in points], marker="o", label="Train")
        heldout = [(records[step]["tokens"], report["intrinsic"]["loss"])
                   for step, report in sorted(score_by_step.items()) if report.get("intrinsic")]
        if heldout:
            axis.plot(*zip(*heldout, strict=True), marker="o", label="Held-out")
        axis.set(xlabel="Cumulative training tokens", ylabel="Mean next-token loss (nats)")
        axis.legend()
        axis.grid(alpha=0.25)
        fig.savefig(stage / "loss.png", dpi=150)
        plt.close(fig)

        if score_by_step:
            skills = sorted({skill for report in scores for skill in report["skills"]})
            fig, axes = plt.subplots(2, 1, figsize=(8, 7), layout="constrained")
            for axis, metric, label, limits in zip(axes, ("accuracy", "human_mean_1_to_5"),
                    ("Objective accuracy", "Human score"), ((0, 1), (1, 5)), strict=True):
                for skill in skills:
                    series = [(records[step]["tokens"], report["skills"].get(skill, {}).get(metric))
                              for step, report in sorted(score_by_step.items())]
                    if any(value is not None for _, value in series):
                        axis.plot([point for point, _ in series], [value for _, value in series], marker="o", label=skill)
                axis.set(xlabel="Cumulative training tokens", ylabel=label, ylim=limits)
                axis.grid(alpha=0.25)
                if axis.lines:
                    axis.legend()
            fig.savefig(stage / "skills.png", dpi=150)
            plt.close(fig)
        write_json(stage / "skills.json", {step: report["skills"] for step, report in sorted(score_by_step.items())})
        (stage / "examples.html").write_text(_examples(score_by_step), encoding="utf-8")


def _examples(scores):
    examples = {}
    for step, report in sorted(scores.items()):
        for row in report["examples"]:
            examples.setdefault((row["skill"], row["item"], row["turn"]), {})[step] = row
    text = ['<!doctype html><html lang="en"><meta charset="utf-8"><title>Checkpoint generations</title>',
            '<style>body{margin:2rem auto;max-width:92rem;font:1rem system-ui}table{border-collapse:collapse}',
            'th,td{border:1px solid #bbb;padding:.65rem;text-align:left;vertical-align:top}',
            'td{white-space:pre-wrap;overflow-wrap:anywhere}section{margin:1rem 0 2rem}</style>',
            '<main><h1>Checkpoint generations</h1>']
    columns = sorted(scores)
    for key, rows in sorted(examples.items()):
        skill, item, turn = key
        text.append(f"<section><h2>{html.escape(skill)} / {html.escape(item)} / turn {turn}</h2>")
        text.append(f"<p>{html.escape(next(iter(rows.values()))['prompt'])}</p>")
        text.append("<table><thead><tr>" + "".join(f"<th>Step {step}</th>" for step in columns) + "</tr></thead><tbody><tr>")
        for step in columns:
            row = rows.get(step)
            if row is None:
                text.append("<td>Missing</td>")
            else:
                rating = ""
                if row["correct"] is not None:
                    rating = f"<br>Correct: {bool(row['correct'])}"
                if row.get("human_scores"):
                    rating = f"<br>Human mean: {sum(row['human_scores']) / len(row['human_scores']):.2f}"
                text.append(f"<td>{html.escape(row['reply'])}{rating}</td>")
        text.append("</tr></tbody></table></section>")
    return "\n".join(text + ["</main></html>\n"])


def load_reports(entries):
    return [read_locked_json(Path(path), sha) for path, sha in entries]

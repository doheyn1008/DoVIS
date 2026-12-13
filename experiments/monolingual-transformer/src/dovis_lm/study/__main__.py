"""Command line for the independent language acquisition study."""

import argparse
import json
from pathlib import Path

from ..profiles import PROFILES
from . import acquire, dataset, dialogue, evaluation, report, resources, tokenizer
from .common import LANGUAGES, child, fresh_dir, locked_jsonl, write_json
from .engine import configure, read_locked_json, train


def _locked(parser, name, **kwargs):
    parser.add_argument(f"--{name}", nargs=2, metavar=("PATH", "SHA256"), **kwargs)


def _path(lock):
    return Path(lock[0]), lock[1]


def _device(parser):
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--allocated-gpu", action="store_true")


def _out(parser):
    parser.add_argument("--output", type=Path, required=True)


def parser_for_study():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("download", help="Download one hash-locked public HTTPS archive")
    fetch.add_argument("url")
    fetch.add_argument("sha256")
    fetch.add_argument("--max-bytes", type=int, required=True)
    _out(fetch)
    extract = commands.add_parser("extract-wiki", help="Extract rights-reviewed Wikipedia revisions")
    _locked(extract, "dump", required=True)
    _locked(extract, "clearance", required=True)
    extract.add_argument("--language", choices=LANGUAGES, required=True)
    _out(extract)
    prep = commands.add_parser("prepare", help="Apply rights, language and protected-content admission")
    _locked(prep, "manifest", required=True)
    _locked(prep, "lid", required=True)
    _out(prep)
    fit = commands.add_parser("tokenize", help="Fit a fresh monolingual tokenizer and emit verified train IDs")
    _locked(fit, "corpus", required=True)
    fit.add_argument("--language", choices=LANGUAGES, required=True)
    fit.add_argument("--vocabulary", type=int, default=8192)
    fit.add_argument("--fit-limit", type=int, default=250_000)
    _out(fit)
    training = commands.add_parser("train", help="Run a specified scratch training budget")
    _locked(training, "tokens", required=True)
    _locked(training, "resume")
    training.add_argument("--profile", choices=(*PROFILES, "fixture"), required=True)
    training.add_argument("--steps", type=int, required=True)
    training.add_argument("--every", type=int, required=True)
    training.add_argument("--context", type=int, default=256)
    training.add_argument("--batch", type=int, default=1)
    training.add_argument("--accum", type=int, default=4)
    training.add_argument("--seed", type=int, default=1)
    training.add_argument("--learning-rate", type=float, default=0.0003)
    _device(training)
    _out(training)
    for name in ("evaluate", "evaluate-run"):
        task = commands.add_parser(name, help="Run a fixed protected evaluation without updating weights")
        _locked(task, "checkpoint" if name == "evaluate" else "run", required=True)
        _locked(task, "protected", required=True)
        task.add_argument("--tokenizer", type=Path, required=True)
        task.add_argument("--language", choices=LANGUAGES, required=True)
        task.add_argument("--split", choices=("dev", "test"), default="dev")
        task.add_argument("--release-test", action="store_true")
        task.add_argument("--transfer", action="store_true")
        task.add_argument("--stage", action="append", choices=evaluation.STAGES)
        task.add_argument("--max-new", type=int, default=32)
        if name == "evaluate-run":
            task.add_argument("--step", type=int, action="append")
            task.add_argument("--plot", action="store_true")
        _device(task)
        _out(task)
    rates = commands.add_parser("ratings", help="Attach independent, hash-matched human ratings")
    _locked(rates, "evaluation", required=True)
    _locked(rates, "ratings", required=True)
    _out(rates)
    visualize = commands.add_parser("plot", help="Plot matched training runs and checkpoint evaluations")
    _locked(visualize, "run", action="append", required=True)
    _locked(visualize, "evaluation", action="append")
    _out(visualize)
    pair = commands.add_parser("interact", help="Run bounded, open two-agent dialogue and optional updates")
    for name in ("left", "right", "protected", "scenarios", "lid"):
        _locked(pair, name, required=name != "lid")
    pair.add_argument("--left-tokenizer", type=Path, required=True)
    pair.add_argument("--right-tokenizer", type=Path, required=True)
    pair.add_argument("--mode", choices=("frozen", "online"), required=True)
    pair.add_argument("--rounds", type=int, required=True)
    pair.add_argument("--max-new", type=int, default=24)
    pair.add_argument("--learning-rate", type=float, default=0.00003)
    _device(pair)
    _out(pair)
    size = commands.add_parser("resources", help="Separate measured anchors from theoretical estimates")
    size.add_argument("--context", type=int, default=256)
    size.add_argument("--batch", type=int, default=1)
    size.add_argument("--tokens-per-parameter", type=int, default=20)
    size.add_argument("--retained", type=int, default=5)
    return parser


def _eval_agent(agent, args, items, protected_sha):
    native = agent.language == args.language
    if native == args.transfer or agent.settings["protected_sha256"] != protected_sha:
        raise ValueError("Evaluation mode or protected bundle disagrees with checkpoint provenance")
    stages = sorted(set(args.stage or evaluation.STAGES))
    result = evaluation.evaluate(items, lambda history: agent.generate(history, max_new=args.max_new),
        language=args.language, split=args.split, stages=stages, checkpoint_sha256=agent.sha,
        step=agent.state["step"], mode="native" if native else "transfer")
    # A common tokenizer is required to compare intrinsic scores across checkpoints.
    texts = (item["lm_text"] for item in items if "lm_text" in item
             and item["language"] == args.language and item["split"] == args.split)
    return {**result, "format": "dovis-language-evaluation-v1", "protected_sha256": protected_sha,
            "stages": stages, "max_new_tokens": args.max_new, "source_language": agent.language,
            "tokenizer_sha256": agent.settings["tokenizer_sha256"], "adaptation": agent.state.get("adaptation"),
            "truncated_prompts": agent.truncated_prompts, "intrinsic": agent.intrinsic(texts)}


def _evaluate(args):
    from .agents import Agent

    if args.split == "test" and (not args.release_test or (args.command == "evaluate-run" and len(args.step or []) != 1)):
        raise ValueError("Release test evaluation requires acknowledgement and a single frozen checkpoint")
    protected, protected_sha = _path(args.protected)
    items = evaluation.load_items(protected, protected_sha)
    runtime = configure(args.device, args.allocated_gpu)
    if args.command == "evaluate":
        agent = Agent(*_path(args.checkpoint), args.tokenizer, runtime)
        result = _eval_agent(agent, args, items, protected_sha)
        with fresh_dir(args.output) as stage:
            write_json(stage / "evaluation.json", result)
        return {"skills": result["skills"], "output": str(args.output)}
    run_path, run_sha = _path(args.run)
    run = read_locked_json(run_path, run_sha)
    if run.get("format") != "dovis-language-run-v1" or run["status"] != "completed":
        raise ValueError("Checkpoint evaluation requires a completed study run")
    requested = set(args.step or (row["step"] for row in run["rows"]))
    entries = [row for row in run["rows"] if row["step"] in requested]
    if {row["step"] for row in entries} != requested:
        raise ValueError("Requested evaluation step does not exist in the run")
    with fresh_dir(args.output) as stage:
        results = []
        for row in entries:
            path = child(run_path.parent, row["checkpoint"])
            agent = Agent(path, row["checkpoint_sha256"], args.tokenizer, runtime)
            result = _eval_agent(agent, args, items, protected_sha)
            if result["step"] != row["step"] or agent.settings != run["settings"]:
                raise ValueError("Checkpoint settings disagree with its run")
            results.append(result)
            write_json(stage / f"eval-{row['step']:08d}.json", result)
            del agent
        if args.plot:
            report.render([run], results, stage / "plots")
    return {"steps": sorted(requested), "output": str(args.output)}


def dispatch(args):
    command = args.command
    if command == "download":
        return acquire.download(args.url, args.sha256, args.max_bytes, args.output)
    if command == "extract-wiki":
        return acquire.wikidump(*_path(args.dump), *_path(args.clearance), args.language, args.output)
    if command == "prepare":
        detector = dataset.FastText(*_path(args.lid))
        return dataset.prepare(*_path(args.manifest), detector, args.output)
    if command == "tokenize":
        return tokenizer.fit(*_path(args.corpus), args.language, args.output, args.vocabulary, args.fit_limit)
    if command == "train":
        checkpoint, sha = _path(args.resume) if args.resume else (None, None)
        result = train(*_path(args.tokens), args.output, profile=args.profile, steps=args.steps, every=args.every,
            context=args.context, batch=args.batch, accum=args.accum, seed=args.seed, learning_rate=args.learning_rate,
            device=args.device, allocated_gpu=args.allocated_gpu, resume=checkpoint, resume_sha=sha)
        return {"status": result["status"], "last": result["rows"][-1], "output": str(args.output)}
    if command in ("evaluate", "evaluate-run"):
        return _evaluate(args)
    if command == "ratings":
        source = read_locked_json(*_path(args.evaluation))
        result = evaluation.apply_ratings(source, locked_jsonl(*_path(args.ratings)))
        with fresh_dir(args.output) as stage:
            write_json(stage / "evaluation.json", result)
        return {"skills": result["skills"], "output": str(args.output)}
    if command == "plot":
        report.render(report.load_reports(args.run), report.load_reports(args.evaluation or []), args.output)
        return {"output": str(args.output)}
    if command == "interact":
        from .agents import Agent

        runtime = configure(args.device, args.allocated_gpu)
        agents = [Agent(*_path(args.left), args.left_tokenizer, runtime),
                  Agent(*_path(args.right), args.right_tokenizer, runtime)]
        detector = dataset.FastText(*_path(args.lid)) if args.lid else None
        result = dialogue.run(agents, *_path(args.scenarios), *_path(args.protected), args.output, rounds=args.rounds,
                              max_new=args.max_new, mode=args.mode, lr=args.learning_rate, detector=detector)
        return {"status": result["status"], "adapted": result["adapted"], "output": str(args.output)}
    return resources.estimate(args.context, args.batch, args.tokens_per_parameter, args.retained)


def main(argv=None):
    parser = parser_for_study()
    args = parser.parse_args(argv)
    try:
        result = dispatch(args)
    except (ImportError, OSError, RuntimeError, ValueError, KeyError, FloatingPointError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    print(json.dumps(result, ensure_ascii=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

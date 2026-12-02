import argparse
from dataclasses import asdict
import json
from pathlib import Path

from .corpus import LANGUAGES, audit, prepare_tokenizer_input
from .profiles import PROFILES


def main(argv=None):
    parser = argparse.ArgumentParser(description="DoVIS scratch monolingual Transformer development tools")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("profiles", help="Report model shapes and computed parameter counts")
    corpus = commands.add_parser("audit-corpus", help="Verify a reviewed local corpus manifest")
    corpus.add_argument("manifest", type=Path)
    corpus.add_argument("--language-reference", type=Path)
    tokenizer = commands.add_parser("prepare-tokenizer", help="Export text from one reviewed language's train split")
    tokenizer.add_argument("manifest", type=Path)
    tokenizer.add_argument("--language", choices=sorted(LANGUAGES), required=True)
    tokenizer.add_argument("--output", type=Path, required=True)
    tokenizer.add_argument("--language-reference", type=Path, required=True)
    bench = commands.add_parser("benchmark", help="Run synthetic resource measurements")
    bench.add_argument("--profile", choices=PROFILES, required=True)
    bench.add_argument("--output", type=Path, required=True)
    bench.add_argument("--device", default="cpu")
    bench.add_argument("--allocated-gpu", action="store_true")
    bench.add_argument("--context", type=int, default=512)
    bench.add_argument("--batch", type=int, default=1)
    bench.add_argument("--accumulate", type=int, default=1)
    bench.add_argument("--warmup", type=int, default=50)
    bench.add_argument("--steps", type=int, default=200)
    bench.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    bench.add_argument("--seed", type=int, default=17)
    args = parser.parse_args(argv)

    try:
        if args.command == "profiles":
            result = {name: {**asdict(profile), "parameters": profile.parameters} for name, profile in PROFILES.items()}
        elif args.command == "audit-corpus":
            result = audit(args.manifest, language_reference=args.language_reference)
        elif args.command == "prepare-tokenizer":
            result = prepare_tokenizer_input(
                args.manifest, args.language, args.output, language_reference=args.language_reference
            )
        else:
            from .benchmark import run
            result = run(PROFILES[args.profile], output=args.output, device=args.device,
                         allocated_gpu=args.allocated_gpu, context=args.context, batch=args.batch,
                         accumulate=args.accumulate, warmup=args.warmup, steps=args.steps,
                         precision=args.precision, seed=args.seed)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 2 if result.get("status") == "invalid" else 0


if __name__ == "__main__":
    raise SystemExit(main())

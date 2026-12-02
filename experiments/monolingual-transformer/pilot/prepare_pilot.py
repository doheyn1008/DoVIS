"""Prepare audited Korean development tokens for the DoVIS 10M pilot."""

from array import array
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unicodedata

from dovis_lm.corpus import audit, prepare_tokenizer_input
from dovis_lm.language_content import ContentCheck
from dovis_lm.profiles import PROFILES


VOCABULARY = PROFILES["10m"].vocabulary
MAX_TEXT_BYTES = 16 * 1024 * 1024
MAX_PARAGRAPH_BYTES = 16 * 1024
CONTEXT = 256
ACCUMULATE = 4
MAX_STEPS = 256


def digest(content):
    return hashlib.sha256(content).hexdigest()


def development_text(manifest, inventory, check):
    for shard in inventory["shards"]:
        if shard["split"] != "dev":
            continue
        path = (manifest.parent / shard["path"]).resolve(strict=True)
        if not path.is_relative_to(manifest.parent):
            raise ValueError("Development shard escaped its manifest directory")
        raw = path.read_bytes()
        if digest(raw) != shard["sha256"]:
            raise ValueError("Development shard changed after audit")
        for index, line in enumerate(raw.splitlines(), 1):
            text = json.loads(line)["text"]
            check.require(text, "ko", f"{shard['path']}:{index}")
            yield unicodedata.normalize("NFC", " ".join(text.split()))


def _shingles(text):
    words = text.casefold().split()
    return {tuple(words[i:i + 5]) for i in range(len(words) - 4)}


def reject_near_duplicates(train, dev):
    dev_rows = [(index, _shingles(text)) for index, text in enumerate(dev, 1)]
    for train_index, text in enumerate(train, 1):
        candidate = _shingles(text)
        if not candidate:
            continue
        for dev_index, other in dev_rows:
            if len(candidate & other) >= 0.8 * len(candidate | other):
                raise ValueError(f"Near-duplicate text across train and dev ({train_index}, {dev_index})")


def encode(processor, texts, path):
    ids = array("H")
    # EOS preserves document boundaries. No stochastic subword sampling is used.
    for text in texts:
        ids.extend(processor.encode(text, out_type=int, add_eos=True))
    if sys.byteorder != "little":
        ids.byteswap()
    with path.open("xb") as stream:
        ids.tofile(stream)
    return {"tokens": len(ids), "sha256": digest(path.read_bytes())}


def prepare(manifest, reference, output):
    manifest = manifest.resolve(strict=True)
    reference = reference.resolve(strict=True)
    initial = manifest.read_bytes()
    plan = json.loads(initial)
    if plan.get("schema_version") != 1 or not isinstance(plan.get("shards"), list):
        raise ValueError("Bad corpus manifest")
    if ({row.get("split") for row in plan["shards"]} != {"train", "dev"}
            or any(row.get("language") != "ko" for row in plan["shards"])):
        raise ValueError("Pilot manifest must contain only Korean train and dev shards")

    inventory = audit(manifest, language_reference=reference)
    if inventory["manifest_sha256"] != digest(initial):
        raise ValueError("Manifest changed during pilot audit")
    if sum(row["text_utf8_bytes"] for row in inventory["shards"]) > MAX_TEXT_BYTES:
        raise ValueError("Pilot source exceeds the bounded text budget")
    check = ContentCheck(reference)
    if check.evidence != inventory["language_content_check"]:
        raise ValueError("Language reference changed during pilot audit")

    import sentencepiece

    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(prefix=".dovis-pilot-", dir=output.parent) as temporary:
        stage = Path(temporary)
        train_receipt = prepare_tokenizer_input(manifest, "ko", stage / "tokenizer-input",
                                                language_reference=reference)
        if (train_receipt["manifest_sha256"] != inventory["manifest_sha256"]
                or train_receipt["language_content_check"] != check.evidence):
            raise ValueError("Train input provenance changed during preparation")
        train = (stage / "tokenizer-input/input.txt").read_text(encoding="utf-8").splitlines()
        dev = list(development_text(manifest, inventory, check))
        if any(len(text.encode("utf-8")) > MAX_PARAGRAPH_BYTES for text in train + dev):
            raise ValueError("A paragraph exceeds the pilot input limit")
        reject_near_duplicates(train, dev)
        serialized = io.BytesIO()
        sentencepiece.SentencePieceTrainer.train(
            sentence_iterator=iter(train), model_writer=serialized, model_type="bpe",
            vocab_size=VOCABULARY, hard_vocab_limit=True, character_coverage=1.0,
            byte_fallback=True, unk_id=0, bos_id=1, eos_id=2, pad_id=-1,
            max_sentence_length=MAX_PARAGRAPH_BYTES,
            shuffle_input_sentence=False, num_threads=1, minloglevel=2,
        )
        model = serialized.getvalue()
        processor = sentencepiece.SentencePieceProcessor(model_proto=model)
        if processor.vocab_size() != VOCABULARY:
            raise ValueError("Tokenizer vocabulary does not match the fixed 10M model")
        (stage / "tokenizer.model").write_bytes(model)
        splits = {}
        for name, paragraphs in (("train", train), ("dev", dev)):
            filename = f"{name}.u16"
            splits[name] = {"file": filename, "documents": len(paragraphs),
                            **encode(processor, paragraphs, stage / filename)}
        steps = min(MAX_STEPS, splits["train"]["tokens"] // ((CONTEXT + 1) * ACCUMULATE))
        if steps < 1 or splits["dev"]["tokens"] < CONTEXT + 1:
            raise ValueError("Not enough real input for one accumulation group and one development window")
        receipt = {
            "schema_version": 1, "language": "ko", "profile": "10m", "development_only": True,
            "vocabulary": VOCABULARY, "context": CONTEXT, "accumulate": ACCUMULATE,
            "manifest_sha256": inventory["manifest_sha256"], "language_content_check": check.evidence,
            "tokenizer_sha256": digest(model), "sentencepiece": sentencepiece.__version__,
            "max_steps": steps, "splits": splits,
        }
        (stage / "pilot-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)
    return receipt


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--manifest", type=Path, required=True)
    cli.add_argument("--language-reference", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    opts = cli.parse_args()
    print(json.dumps(prepare(opts.manifest, opts.language_reference, opts.output), indent=2))

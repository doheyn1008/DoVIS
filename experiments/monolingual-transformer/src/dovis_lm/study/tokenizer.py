"""Fit one fresh SentencePiece model per approved training language."""

from array import array
from hashlib import sha256
import io
import json
import random
import sys

from .common import LANGUAGES, child, digest, file_sha, fresh_dir, locked_jsonl, require_sha, write_json


def _sentences(root, corpus, language):
    for shard in corpus["shards"]:
        if shard.get("split") != "train":
            raise ValueError("Non-training shard in a training corpus receipt")
        if shard["language"] != language:
            continue
        count = 0
        for row in locked_jsonl(child(root, shard["path"]), shard["sha256"]):
            if row["language"] != language or digest(row["text"].encode("utf-8")) != row["text_sha256"]:
                raise ValueError("Wrong-language or changed released text")
            count += 1
            yield row["text"]
        if count != shard["documents"]:
            raise ValueError("Released shard document count differs")


def fit(root, expected_sha, language, output, vocabulary=8192, max_fit_documents=250_000):
    import sentencepiece

    raw = (root / "corpus-receipt.json").read_bytes()
    if digest(raw) != require_sha(expected_sha, "corpus receipt"):
        raise ValueError("Corpus receipt SHA256 mismatch")
    receipt = json.loads(raw)
    shards = receipt.get("shards")
    if (receipt.get("format") != "dovis-train-corpus-v1" or language not in LANGUAGES
            or not isinstance(shards, list) or not shards
            or not any(row.get("language") == language for row in shards)
            or not 260 <= vocabulary <= 65536 or type(max_fit_documents) is not int or max_fit_documents < 1):
        raise ValueError("Invalid corpus, language or vocabulary")
    if receipt.get("purpose") == "research" and vocabulary != 8192:
        raise ValueError("Research profiles require the locked 8192-piece vocabulary")
    require_sha(receipt.get("protected_sha256"), "protected evaluation bundle")

    with fresh_dir(output) as stage:
        model_io = io.BytesIO()
        expected_count = sum(row["documents"] for row in shards if row["language"] == language)
        fit_count = min(expected_count, max_fit_documents)
        random_selection = random.Random(17)
        sample_sha = sha256()
        sentence_count = 0
        selected = 0

        def counted():
            nonlocal sentence_count, selected
            for text in _sentences(root, receipt, language):
                remaining = expected_count - sentence_count
                sentence_count += 1
                if remaining < 1:
                    raise ValueError("Tokenizer input exceeds the approved document count")
                if random_selection.randrange(remaining) < fit_count - selected:
                    selected += 1
                    line = " ".join(text.split())[:MAX_FIT_CHARACTERS]
                    sample_sha.update((line + "\n").encode("utf-8"))
                    yield line

        sentencepiece.SentencePieceTrainer.train(
            sentence_iterator=counted(), model_writer=model_io, vocab_size=vocabulary, model_type="bpe",
            byte_fallback=True, hard_vocab_limit=True, character_coverage=1.0, shuffle_input_sentence=False,
            num_threads=1, normalization_rule_name="nmt_nfkc", pad_id=-1, unk_id=0, bos_id=1, eos_id=2,
            max_sentence_length=4 * MAX_FIT_CHARACTERS, minloglevel=2,
        )
        if sentence_count != expected_count or selected != fit_count:
            raise ValueError("Tokenizer fit did not exhaust the released training documents")
        model_path = stage / "tokenizer.model"
        model_path.write_bytes(model_io.getvalue())
        model = sentencepiece.SentencePieceProcessor(model_proto=model_io.getvalue())
        if model.vocab_size() != vocabulary:
            raise ValueError("Unexpected SentencePiece vocabulary size")

        token_shards = []
        byte_fallback = 0
        token_bytes = {index for index in range(vocabulary) if model.is_byte(index)}
        for row in shards:
            if row["language"] != language:
                continue
            index = len(token_shards)
            path = stage / f"tokens-{index:05d}.u16"
            total = 0
            with path.open("xb") as stream:
                for data in locked_jsonl(child(root, row["path"]), row["sha256"]):
                    if (data["language"] != language
                            or digest(data["text"].encode("utf-8")) != data["text_sha256"]):
                        raise ValueError("Wrong-language or changed released text")
                    ids = model.encode(" ".join(data["text"].split()), add_eos=True)
                    byte_fallback += sum(item in token_bytes for item in ids)
                    total += len(ids)
                    packed = array("H", ids)
                    if sys.byteorder != "little":
                        packed.byteswap()
                    packed.tofile(stream)
            token_shards.append({"path": path.name, "tokens": total, "sha256": file_sha(path),
                                 "source_sha256": row["sha256"], "documents": row["documents"]})
        result = {"format": "dovis-train-tokens-v1", "purpose": receipt["purpose"], "language": language,
                  "corpus_sha256": expected_sha, "protected_sha256": receipt["protected_sha256"],
                  "detector": receipt["detector"],
                  "tokenizer_sha256": file_sha(model_path), "sentencepiece": sentencepiece.__version__,
                  "vocabulary": vocabulary, "documents": sentence_count, "byte_fallback_tokens": byte_fallback,
                  "fit": {"documents": selected, "sample_sha256": sample_sha.hexdigest(), "seed": 17,
                          "max_characters_per_document": MAX_FIT_CHARACTERS},
                  "tokens": sum(row["tokens"] for row in token_shards), "shards": token_shards}
        write_json(stage / "token-receipt.json", result)
    return result


MAX_FIT_CHARACTERS = 2048

"""Conservative Unicode and local trigram screening for corpus construction."""

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import unicodedata


SCRIPTS = {"ko": {"hangul", "han"}, "ja": {"kana", "han"}, "en": {"latin"}, "es": {"latin"}}
SIGNAL = {"ko": "hangul", "ja": "kana", "en": "latin", "es": "latin"}
LATIN_LANGUAGES = ("en", "es")
SEGMENT_BOUNDARIES = re.compile(r"[\n\r.!?;:。！？；：…]+")
LATIN_WINDOWS = 12
MIN_TRIGRAM_COVERAGE = 0.5
MIN_LATIN_MARGIN = 0.3


def _normalize(text):
    return unicodedata.normalize("NFKC", text).casefold()


def _script(character):
    name = unicodedata.name(character, "")
    if name.startswith(("CJK UNIFIED IDEOGRAPH", "CJK COMPATIBILITY IDEOGRAPH")) or character == "々":
        return "han"
    if name.startswith("HANGUL"):
        return "hangul"
    if name.startswith(("HIRAGANA", "KATAKANA")):
        return "kana"
    if name.startswith("LATIN"):
        return "latin"
    return "other"


def _scripts(text):
    return {_script(char) for char in text if char.isalpha()}


def _latin_words(text):
    return "".join(char if char.isalpha() else " " for char in text).split()


def _trigrams(words):
    letters = " ".join(words)
    return (letters[index:index + 3] for index in range(len(letters) - 2))


class ContentCheck:
    def __init__(self, reference: Path):
        raw = reference.read_bytes()
        counts = {language: Counter() for language in LATIN_LANGUAGES}
        self.reference_texts = set()
        for index, line in enumerate(raw.decode("utf-8").splitlines(), 1):
            row = json.loads(line)
            language = row.get("language") if isinstance(row, dict) else None
            text = row.get("text") if isinstance(row, dict) else None
            if language not in LATIN_LANGUAGES or not isinstance(text, str):
                raise ValueError(f"Language reference line {index} needs an en/es label and text")
            text = _normalize(text)
            words = _latin_words(text)
            if _scripts(text) != {"latin"} or len("".join(words)) < 20:
                raise ValueError(f"Language reference line {index} needs at least 20 Latin letters")
            normalized = " ".join(words)
            if normalized in self.reference_texts:
                raise ValueError(f"Language reference line {index} repeats reference text")
            self.reference_texts.add(normalized)
            for segment in SEGMENT_BOUNDARIES.split(text):
                segment_words = _latin_words(segment)
                if segment_words:
                    self.reference_texts.add(" ".join(segment_words))
                    counts[language].update(_trigrams(segment_words))

        if any(table.total() < 100 for table in counts.values()):
            raise ValueError("Language reference needs at least 100 trigram observations for both en and es")
        vocabulary = counts["en"].keys() | counts["es"].keys()
        totals = {language: table.total() + len(vocabulary) for language, table in counts.items()}
        self.latin_log_odds = {
            gram: math.log((counts["en"][gram] + 1) / totals["en"])
            - math.log((counts["es"][gram] + 1) / totals["es"])
            for gram in vocabulary
        }
        self.evidence = {
            "method": "unicode-script-and-latin-trigrams-v1",
            "latin_reference_sha256": hashlib.sha256(raw).hexdigest(),
            "latin_min_trigram_coverage": MIN_TRIGRAM_COVERAGE,
            "latin_min_margin": MIN_LATIN_MARGIN,
            "latin_window_words": LATIN_WINDOWS,
        }

    def require(self, text, language, location):
        text = _normalize(text)
        if not _scripts(text):
            raise ValueError(f"{location}: language content needs review (no alphabetic evidence)")
        if language in LATIN_LANGUAGES and " ".join(_latin_words(text)) in self.reference_texts:
            raise ValueError(f"{location}: corpus overlaps the detector reference")
        for index, segment in enumerate(SEGMENT_BOUNDARIES.split(text), 1):
            scripts = _scripts(segment)
            if not scripts:
                continue
            where = f"{location} segment {index}"
            if scripts - SCRIPTS[language]:
                raise ValueError(f"{where}: incompatible alphabet in {language} content; quarantine for review")
            if SIGNAL[language] not in scripts:
                raise ValueError(f"{where}: language content needs review (ambiguous alphabet)")
            if language in LATIN_LANGUAGES:
                words = _latin_words(segment)
                if " ".join(words) in self.reference_texts:
                    raise ValueError(f"{where}: corpus overlaps the detector reference")
                last = max(0, len(words) - LATIN_WINDOWS)
                starts = list(range(0, last, LATIN_WINDOWS // 2)) + [last]
                for start in starts:
                    self._require_latin(words[start:start + LATIN_WINDOWS], language, where)

    def _require_latin(self, words, language, location):
        grams = list(_trigrams(words))
        scores = [self.latin_log_odds[gram] for gram in grams if gram in self.latin_log_odds]
        if (len("".join(words)) < 12 or not grams
                or len(scores) / len(grams) < MIN_TRIGRAM_COVERAGE):
            raise ValueError(f"{location}: language content needs review (insufficient Latin evidence)")
        margin = sum(scores) / len(scores)
        if abs(margin) < MIN_LATIN_MARGIN:
            raise ValueError(f"{location}: language content needs review (ambiguous English/Spanish)")
        if language != ("en" if margin > 0 else "es"):
            raise ValueError(f"{location}: incompatible English/Spanish content; quarantine for review")

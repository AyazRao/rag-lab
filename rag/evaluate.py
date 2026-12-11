"""Check whether an answer stays with its source text."""

from __future__ import annotations

import re

REFUSAL = "i don't have enough information"
MIN_WORDS = 4


def normalize(text: str) -> str:
    text = text.replace("\u00a0", " ").replace("\u202f", " ")
    text = text.lower()
    text = re.sub(r"[^a-z0-9.\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", normalize(text))


def answer_matches_source(answer: str, source_text: str, min_words: int = MIN_WORDS) -> bool:
    """True when a contiguous run of words from the answer appears in the source.

    A refusal, or an answer too short to check, does not match.
    """
    answer_n = normalize(answer)
    source_n = normalize(source_text)
    if not answer_n or REFUSAL in answer_n:
        return False

    words = _words(answer_n)
    if len(words) < min_words:
        return False

    for start in range(len(words) - min_words + 1):
        phrase = " ".join(words[start : start + min_words])
        if phrase in source_n:
            return True
    return False

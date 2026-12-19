from __future__ import annotations

import unicodedata
from collections.abc import Iterable
from typing import Any


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text)).replace("\u200b", "")
    return " ".join(text.split())


def edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    previous = list(range(len(hypothesis) + 1))
    for row, reference_item in enumerate(reference, 1):
        current = [row]
        for column, hypothesis_item in enumerate(hypothesis, 1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (reference_item != hypothesis_item),
                )
            )
        previous = current
    return previous[-1]


def script_category(text: str) -> str | None:
    has_khmer = any("\u1780" <= char <= "\u17ff" for char in text)
    has_latin = any(
        unicodedata.name(char, "").startswith("LATIN ") for char in text
    )
    if has_khmer and has_latin:
        return "mixed"
    if has_khmer:
        return "khmer"
    if has_latin:
        return "latin"
    return None


def sequence_metrics(reference: str, hypothesis: str) -> dict[str, Any]:
    reference = normalize_text(reference)
    hypothesis = normalize_text(hypothesis)
    reference_words = reference.split()
    hypothesis_words = hypothesis.split()
    return {
        "char_errors": edit_distance(list(reference), list(hypothesis)),
        "word_errors": edit_distance(reference_words, hypothesis_words),
        "reference_characters": len(reference),
        "reference_words": len(reference_words),
        "exact": reference == hypothesis,
    }


def corpus_metrics(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = list(records)
    if not rows:
        raise ValueError("Cannot calculate metrics for an empty evaluation set.")

    char_errors = sum(row["char_errors"] for row in rows)
    word_errors = sum(row["word_errors"] for row in rows)
    reference_characters = sum(row["reference_characters"] for row in rows)
    reference_words = sum(row["reference_words"] for row in rows)
    return {
        "total_evaluated_lines": len(rows),
        "overall_cer": char_errors / max(1, reference_characters),
        "overall_wer": word_errors / max(1, reference_words),
        "exact_sequence_accuracy": sum(row["exact"] for row in rows) / len(rows),
        "character_errors": char_errors,
        "reference_characters": reference_characters,
        "word_errors": word_errors,
        "reference_words": reference_words,
    }


def script_cer(records: Iterable[dict[str, Any]]) -> dict[str, float | int | None]:
    rows = list(records)
    result: dict[str, float | int | None] = {}
    for script in ("khmer", "latin", "mixed"):
        matching = [row for row in rows if row["script_category"] == script]
        chars = sum(row["reference_characters"] for row in matching)
        errors = sum(row["char_errors"] for row in matching)
        result[f"{script}_line_count"] = len(matching)
        result[f"{script}_cer"] = errors / chars if chars else None
    return result


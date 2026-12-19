"""OCR metrics: edit distance, CER, WER, exact-match accuracy."""
from typing import Sequence


def edit_distance(reference: Sequence, hypothesis: Sequence) -> int:
    """Levenshtein distance. Works on strings (chars) or lists (words)."""
    previous = list(range(len(hypothesis) + 1))
    for i, ref_item in enumerate(reference, start=1):
        current = [i]
        for j, hyp_item in enumerate(hypothesis, start=1):
            insertion = current[j - 1] + 1
            deletion = previous[j] + 1
            substitution = previous[j - 1] + (ref_item != hyp_item)
            current.append(min(insertion, deletion, substitution))
        previous = current
    return previous[-1]


def calculate_cer(references, predictions) -> float:
    errors = sum(edit_distance(r, p) for r, p in zip(references, predictions))
    total = sum(len(r) for r in references)
    return errors / max(1, total)


def calculate_wer(references, predictions) -> float:
    errors = sum(
        edit_distance(r.split(), p.split()) for r, p in zip(references, predictions)
    )
    total = sum(len(r.split()) for r in references)
    return errors / max(1, total)


def exact_match_accuracy(references, predictions) -> float:
    if not references:
        return 0.0
    return sum(r == p for r, p in zip(references, predictions)) / len(references)

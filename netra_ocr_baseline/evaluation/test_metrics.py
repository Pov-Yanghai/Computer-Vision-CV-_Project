from netra_ocr_baseline.evaluation.metrics import (
    corpus_metrics,
    script_category,
    script_cer,
    sequence_metrics,
)


def test_sequence_metrics_use_normalized_codepoints_and_whitespace_words():
    result = sequence_metrics("  e\u0301\u200b x  ", "\u00e9 y")
    assert result["char_errors"] == 1
    assert result["word_errors"] == 1
    assert result["reference_characters"] == 3
    assert result["exact"] is False


def test_script_cer_is_corpus_aggregated_and_missing_scripts_are_none():
    records = [
        {
            **sequence_metrics("ខ", "ក"),
            "script_category": "khmer",
        },
        {
            **sequence_metrics("ខ ខ", "ខ"),
            "script_category": "khmer",
        },
        {
            **sequence_metrics("A ខ", "A ខ"),
            "script_category": "mixed",
        },
    ]
    metrics = corpus_metrics(records)
    metrics.update(script_cer(records))
    assert metrics["overall_cer"] == 3 / 7
    assert metrics["khmer_cer"] == 3 / 4
    assert metrics["latin_cer"] is None
    assert metrics["mixed_cer"] == 0
    assert script_category("A ខ") == "mixed"
    assert script_category("ខ") == "khmer"
    assert script_category("A") == "latin"

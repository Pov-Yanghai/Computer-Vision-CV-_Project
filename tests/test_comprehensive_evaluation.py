from scripts.evaluate_comprehensive import decode_prediction, sequence_metrics
from src.models.sar.tokenizer import EOS, PAD, SOS, UNK, Tokenizer


def test_sequence_metrics_use_normalized_codepoints_and_whitespace_words():
    result = sequence_metrics("  abc  ", "axc")
    assert result["cer"] == 1 / 3
    assert result["wer"] == 1
    assert result["aligned_character_matches"] == 2
    assert not result["exact"]


def test_sequence_metrics_allow_insertion_rate_above_one():
    result = sequence_metrics("a", "a b c")
    assert result["cer"] == 4
    assert result["wer"] == 2


def test_decoder_handles_special_tokens_and_unknown_as_one_character():
    tokenizer = Tokenizer.build(["ខ"])
    decoded, unknown_count = decode_prediction(
        [
            tokenizer.stoi[SOS],
            tokenizer.stoi[UNK],
            tokenizer.stoi[PAD],
            tokenizer.stoi[EOS],
            tokenizer.stoi["ខ"],
        ],
        tokenizer,
    )
    assert decoded == "\uFFFD"
    assert unknown_count == 1

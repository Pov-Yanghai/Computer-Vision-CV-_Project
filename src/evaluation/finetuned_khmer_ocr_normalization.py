"""Khmer Unicode text normalization.

Must stay identical to the pretrained MengHeang model's normalization,
otherwise labels will not match the model vocabulary.
"""
import unicodedata

_REPLACE = {
    "\u200b": "",        # zero width space
    "\u200c": "",        # zero width non-joiner
    "\u200d": "",        # zero width joiner
    "\ufeff": "",        # BOM
    "\u17b4": "",        # Khmer inherent vowel AQ
    "\u17b5": "",        # Khmer inherent vowel AA
    "\u17a3": "\u17a2",  # ឣ -> អ
    "\u17a4": "\u17a2\u17b6",  # ឤ -> អា
    "\u201c": '"',
    "\u201d": '"',
    "\u2018": "'",
    "\u2019": "'",
    "\u2013": "-",
    "\u2014": "-",
    "\u2026": "...",
}


def normalize_text(text) -> str:
    text = unicodedata.normalize("NFC", str(text))
    text = "".join(_REPLACE.get(c, c) for c in text)
    return " ".join(text.split())

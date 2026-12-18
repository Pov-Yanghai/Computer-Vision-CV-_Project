from __future__ import annotations

import json
from pathlib import Path

try:
    import regex
except ImportError:  # pragma: no cover
    regex = None

PAD, SOS, EOS, UNK = "<PAD>", "<SOS>", "<EOS>", "<UNK>"


def tokenize(text: str) -> list[str]:
    # Unicode extended grapheme clusters preserve Khmer base + dependent marks.
    if regex:
        return regex.findall(r"\X", text)
    return list(text)  # documented fallback: Unicode code points


class Tokenizer:
    def __init__(self, tokens: list[str]):
        self.tokens = [PAD, SOS, EOS, UNK] + [t for t in tokens if t not in {PAD, SOS, EOS, UNK}]
        self.stoi = {t: i for i, t in enumerate(self.tokens)}

    @classmethod
    def build(cls, texts):
        return cls(sorted({token for text in texts for token in tokenize(text)}))

    def encode(self, text: str, add_eos: bool = True) -> list[int]:
        ids = [self.stoi[SOS]] + [self.stoi.get(t, self.stoi[UNK]) for t in tokenize(text)]
        if add_eos:
            ids.append(self.stoi[EOS])
        return ids

    def decode(self, ids: list[int]) -> str:
        result = []
        for idx in ids:
            if idx < 0 or idx >= len(self.tokens):
                continue
            token = self.tokens[idx]
            if token == EOS:
                break
            if token not in {PAD, SOS}:
                result.append(token)
        return "".join(result)

    def save(self, path: str | Path):
        Path(path).write_text(json.dumps(self.tokens, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))


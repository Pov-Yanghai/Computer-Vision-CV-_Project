"""Character <-> index mapping for CTC (blank = 0, characters start at 1)."""
import json
import os
from typing import List


class CTCTokenizer:
    def __init__(self, charset: List[str], blank_index: int = 0):
        if blank_index != 0:
            raise ValueError(f"Expected CTC blank index 0, got {blank_index}.")
        self.charset = list(charset)
        self.blank_index = blank_index
        self.char_to_index = {c: i + 1 for i, c in enumerate(self.charset)}

    @classmethod
    def from_model_dir(cls, model_dir: str) -> "CTCTokenizer":
        with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as f:
            config = json.load(f)
        return cls(config["charset"], int(config.get("blank", 0)))

    @property
    def num_classes(self) -> int:
        return len(self.charset) + 1  # + blank

    def clean(self, text: str) -> str:
        """Drop characters outside the model vocabulary."""
        return "".join(c for c in text if c in self.char_to_index)

    def encode(self, text: str) -> List[int]:
        return [self.char_to_index[c] for c in text]

    def decode_ids(self, ids: List[int]) -> str:
        return "".join(self.charset[i - 1] for i in ids if i != self.blank_index)

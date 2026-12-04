"""Character-level tokenizer used by MoonShadowAI-v1-fast.

Character tokenisation is deliberately chosen for this model:

* no external tokenizer dependency (sentencepiece / tokenizers are heavy);
* Chinese and English both work out of the box;
* the vocabulary stays small, which keeps RAM use low on old ARM phones.

Unknown characters are mapped to ``<unk>``.  Everything is stored inside the
checkpoint, so a trained model is fully self-contained.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, Iterable, List, Sequence

SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>"]
PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3


class CharTokenizer:
    def __init__(self, itos: Sequence[str]):
        if len(itos) < len(SPECIAL_TOKENS):
            raise ValueError("tokenizer vocabulary is too small")
        self.itos: List[str] = list(itos)
        self.stoi: Dict[str, int] = {token: i for i, token in enumerate(self.itos)}
        for i, token in enumerate(SPECIAL_TOKENS):
            if self.itos[i] != token:
                raise ValueError("the first four tokens must be the special tokens")

    @classmethod
    def from_text(cls, text: str, max_vocab: int = 384) -> "CharTokenizer":
        """Build a vocabulary from the most frequent characters in *text*."""
        if max_vocab < len(SPECIAL_TOKENS) + 8:
            raise ValueError("max_vocab must be at least 12")
        counts = Counter(text)
        # Deterministic ordering: frequency first, then code point.
        ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        chars = [ch for ch, _ in ranked[: max_vocab - len(SPECIAL_TOKENS)]]
        return cls(SPECIAL_TOKENS + chars)

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    @property
    def special_ids(self) -> List[int]:
        return list(range(len(SPECIAL_TOKENS)))

    @property
    def first_normal_id(self) -> int:
        return len(SPECIAL_TOKENS)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        ids = [self.stoi.get(ch, UNK_ID) for ch in text]
        if add_bos:
            ids.insert(0, BOS_ID)
        if add_eos:
            ids.append(EOS_ID)
        return ids

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        chars = []
        for token_id in ids:
            if token_id < 0 or token_id >= len(self.itos):
                continue
            if skip_special and token_id < len(SPECIAL_TOKENS):
                continue
            chars.append(self.itos[token_id])
        return "".join(chars)

    def to_dict(self) -> Dict[str, object]:
        return {
            "type": "char",
            "specials": SPECIAL_TOKENS,
            "itos": self.itos,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, object]) -> "CharTokenizer":
        itos = payload.get("itos")
        if not isinstance(itos, list) or not all(isinstance(x, str) for x in itos):
            raise ValueError("invalid tokenizer payload")
        return cls(itos)

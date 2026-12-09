"""Helpers for DeepSeek-style reasoning blocks.

DeepSeek-R1 models expose reasoning as either a ``reasoning_content`` field or
inline ``<think>...</think>`` tags.  The web UI shows the reasoning in a
collapsible block, while normal users/bots only receive the final answer.
"""

from __future__ import annotations

import re
from typing import Tuple

_OPEN_RE = re.compile(r"<think(?:ing)?\s*>", re.IGNORECASE)
_CLOSE_RE = re.compile(r"</think(?:ing)?\s*>", re.IGNORECASE)
_ANY_TAG_RE = re.compile(r"</?think(?:ing)?\s*>", re.IGNORECASE)


def split_think(text: str) -> Tuple[str, str]:
    """Return ``(reasoning, answer)`` from text containing think blocks.

    Multiple and unclosed blocks are tolerated: an unclosed block is treated as
    reasoning until the end of the text, which is also what the UI shows while a
    stream is still arriving.
    """
    value = str(text or "")
    if not _OPEN_RE.search(value) and not _CLOSE_RE.search(value):
        return "", value.strip()

    reasoning_parts = []
    answer_parts = []
    position = 0
    while position < len(value):
        open_match = _OPEN_RE.search(value, position)
        if not open_match:
            answer_parts.append(value[position:])
            break
        answer_parts.append(value[position:open_match.start()])
        close_match = _CLOSE_RE.search(value, open_match.end())
        if not close_match:
            reasoning_parts.append(value[open_match.end():])
            position = len(value)
            break
        reasoning_parts.append(value[open_match.end():close_match.start()])
        position = close_match.end()
    reasoning = "\n\n".join(part.strip() for part in reasoning_parts if part.strip())
    answer = "".join(answer_parts)
    answer = _ANY_TAG_RE.sub("", answer)
    return reasoning.strip(), answer.strip()


def strip_think(text: str) -> str:
    """Return only the final answer, without reasoning tags."""
    return split_think(text)[1]

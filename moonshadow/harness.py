"""Stable JSON event protocol for the web console and future Harness clients.

Every model/chat event is a single JSON object with a common envelope.  The
streaming endpoint writes one object per line (NDJSON, chunked transfer); the
non-streaming endpoint returns one object containing the same ``output`` shape.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, Optional

SCHEMA = "moonshadow.harness/1"


def event(kind: str, **fields: Any) -> Dict[str, Any]:
    """Build one JSON-safe event envelope."""
    data: Dict[str, Any] = {
        "schema": SCHEMA,
        "type": str(kind),
        "ts": round(time.time(), 3),
    }
    data.update(fields)
    return data


def output(
    text: str,
    *,
    reasoning: str = "",
    engine: str = "",
    mode: str = "assistant",
    elapsed_ms: Optional[int] = None,
    tokens: Optional[int] = None,
) -> Dict[str, Any]:
    """The single JSON object representing a completed model turn."""
    data: Dict[str, Any] = {
        "schema": SCHEMA,
        "type": "output",
        "text": str(text or ""),
        "reasoning": str(reasoning or ""),
        "engine": str(engine or ""),
        "mode": str(mode or "assistant"),
    }
    if elapsed_ms is not None:
        data["elapsed_ms"] = int(elapsed_ms)
    if tokens is not None:
        data["tokens"] = int(tokens)
    return data


def encode(item: Dict[str, Any]) -> bytes:
    """Encode one event as an NDJSON line (UTF-8, no extra whitespace)."""
    return json.dumps(item, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n"

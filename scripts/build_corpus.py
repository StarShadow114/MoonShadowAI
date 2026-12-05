#!/usr/bin/env python3
"""Build the v2 training corpus from bundled public-domain sources.

Sources:
  data/xiyouji_full.txt     Journey to the West, 100 chapters (public domain)
  data/poetry_subset.txt    Tang poems + Song ci from chinese-poetry (MIT)
  data/sample_moon.txt      original MoonShadow sample text
  data/collected/messages.jsonl   optional opt-in collected messages

The generated data/v2_corpus.txt is intentionally not committed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DEFAULT_OUTPUT = DATA / "v2_corpus.txt"
COLLECTED = DATA / "collected" / "messages.jsonl"


def read_jsonl_text(path: Path) -> str:
    lines = []
    if not path.is_file():
        return ""
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = str(item.get("text", "")).strip()
            if text:
                lines.append(text)
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--include-collected", action="store_true")
    args = parser.parse_args()

    parts = []
    for name in ("xiyouji_full.txt", "poetry_subset.txt", "sample_moon.txt"):
        path = DATA / name
        if not path.is_file():
            raise FileNotFoundError("missing corpus source: %s" % path)
        text = path.read_text(encoding="utf-8").strip()
        parts.append(text)
        print("  %-22s %8d chars" % (name, len(text)))

    if args.include_collected:
        collected = read_jsonl_text(COLLECTED)
        if collected:
            parts.append(collected)
            print("  %-22s %8d chars" % ("collected", len(collected)))
        else:
            print("  collected              (none)")

    corpus = "\n\n".join(parts).strip() + "\n"
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(corpus, encoding="utf-8")
    digest = hashlib.sha256(corpus.encode("utf-8")).hexdigest()[:16]
    print("")
    print("wrote %s" % output)
    print("chars: %d | sha256: %s" % (len(corpus), digest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

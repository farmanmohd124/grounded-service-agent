#!/usr/bin/env python3
"""Pin prompt files by content hash.

  python3 scripts/pin_prompts.py          rewrite prompts/MANIFEST.json (after a deliberate prompt edit)
  python3 scripts/pin_prompts.py --check  exit 1 if any prompt differs from the manifest (used by CI/tests)

A prompt edit therefore needs two visible things in the same diff: the prompt
file and a new manifest hash (and a new file version in the name for a breaking
change). Silent prompt drift fails CI.
"""
import hashlib
import json
import sys
from pathlib import Path

PROMPTS = Path(__file__).resolve().parents[1] / "prompts"
MANIFEST = PROMPTS / "MANIFEST.json"


def current() -> dict:
    return {p.stem: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(PROMPTS.glob("*.md"))}


def main() -> int:
    now = current()
    if "--check" in sys.argv:
        pinned = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}
        bad = sorted(k for k in set(now) | set(pinned) if now.get(k) != pinned.get(k))
        if bad:
            print("prompt manifest mismatch:", ", ".join(bad))
            return 1
        print("prompt manifest OK")
        return 0
    MANIFEST.write_text(json.dumps(now, indent=2) + "\n", encoding="utf-8")
    print("pinned:", ", ".join(now))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

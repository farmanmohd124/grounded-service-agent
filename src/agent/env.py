"""Tiny .env loader (stdlib only). Called by the CLI entry points (run.py,
scripts/check_llm.py, eval --live) — never on `import agent`, so unit tests and
the CI eval stay offline whatever is in a developer's .env.

Existing environment variables win over .env (override=False), so a value you
set in the shell is never silently replaced.
"""
from __future__ import annotations

import os
from pathlib import Path


def load_dotenv(path: Path | str | None = None) -> list[str]:
    """Load KEY=VALUE lines. Returns the names it set (never the values)."""
    path = Path(path) if path else Path(__file__).resolve().parents[2] / ".env"
    if not path.exists():
        return []
    loaded = []
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        elif " #" in value:                      # inline comment on an unquoted value
            value = value.split(" #", 1)[0].strip()
        if key and key not in os.environ:
            os.environ[key] = value
            loaded.append(key)
    return loaded

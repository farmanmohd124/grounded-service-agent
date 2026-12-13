"""Traces: one JSON object per request (JSONL), with spans, token usage,
estimated cost, latency and errors. This is the file a bank's model-risk team
would replay; examples/traces.jsonl is a captured sample."""
from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path


def estimate_tokens(text: str) -> int:
    """~4 chars/token. Exact when an LLM API returns usage; an estimate is
    labelled as one in the trace (usage.estimated=true)."""
    return max(1, len(text) // 4)


class Tracer:
    def __init__(self, path: Path | None = None):
        self.path = path
        self.trace_id = uuid.uuid4().hex[:16]
        self.started = time.perf_counter()
        self.spans: list[dict] = []
        self.errors: list[str] = []

    def span(self, name: str, **fields):
        self.spans.append({"span": name, **fields})

    def error(self, message: str):
        self.errors.append(message)

    def latency_ms(self) -> float:
        return round((time.perf_counter() - self.started) * 1000, 1)

    def emit(self, record: dict) -> dict:
        record = {"trace_id": self.trace_id, "latency_ms": self.latency_ms(),
                  "spans": self.spans, "errors": self.errors, **record}
        if self.path:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
        return record


def priced() -> bool:
    return bool(os.environ.get("PRICE_IN_PER_1M") and os.environ.get("PRICE_OUT_PER_1M"))


def cost_usd(tokens_in: int, tokens_out: int) -> float | None:
    """Prices are config, never code: set PRICE_IN_PER_1M / PRICE_OUT_PER_1M.
    Unset means None ("unpriced") — a cost figure is never invented."""
    if not priced():
        return None
    return round(tokens_in / 1e6 * float(os.environ["PRICE_IN_PER_1M"])
                 + tokens_out / 1e6 * float(os.environ["PRICE_OUT_PER_1M"]), 6)

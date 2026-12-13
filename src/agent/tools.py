"""Supplied tool contracts (data/tools.md) — implemented exactly, not changed.

get_account_state: 400ms latency, UpstreamTimeout ~1 call in 12, CustomerNotFound.
raise_service_request: category must be a queue named in POL-SVC-006, else InvalidCategory.
"""
from __future__ import annotations

import json
import random
import threading
import time
import uuid
from pathlib import Path

# Queue -> SLA in hours. POL-SVC-006 states SLAs in working days for most queues;
# we convert 1 working day = 24h wall-clock for the contract's int field and
# document the assumption in DESIGN.md (a bank would use its business calendar).
QUEUE_SLA_HOURS = {
    "CARDS_URGENT": 4,
    "DISPUTES": 48,       # 2 working days
    "SELFSERVE": 24,      # 1 working day
    "CREDIT_OPS": 72,     # 3 working days
    "PAYMENTS": 48,       # 2 working days
    "COMPLAINTS": 120,    # 5 working days
    "GENERAL": 24,        # human review within 1 working day
}


class CustomerNotFound(Exception):
    pass


class UpstreamTimeout(Exception):
    pass


class InvalidCategory(Exception):
    pass


class Tools:
    """Stateful so tests/eval can seed the timeout RNG and force failures."""

    def __init__(self, accounts_path: Path, *, seed: int | None = None,
                 latency_s: float = 0.4, timeout_rate: float = 1 / 12,
                 force_timeouts: int = 0):
        self._accounts = json.loads(Path(accounts_path).read_text(encoding="utf-8"))
        self._rng = random.Random(seed)
        self._latency_s = latency_s
        self._timeout_rate = timeout_rate
        self._force_timeouts = force_timeouts
        self._lock = threading.Lock()
        self.requests: list[dict] = []

    def get_account_state(self, customer_id: str) -> dict:
        if self._latency_s:
            time.sleep(self._latency_s)
        with self._lock:
            forced = self._force_timeouts > 0
            if forced:
                self._force_timeouts -= 1
            roll = self._rng.random()
        if forced or roll < self._timeout_rate:
            raise UpstreamTimeout("account service timed out")
        try:
            return dict(self._accounts[customer_id])
        except KeyError:
            raise CustomerNotFound(customer_id) from None

    def raise_service_request(self, customer_id: str, category: str, summary: str) -> dict:
        if category not in QUEUE_SLA_HOURS:
            raise InvalidCategory(category)
        if customer_id not in self._accounts:
            raise CustomerNotFound(customer_id)
        req = {"request_id": f"SR-{uuid.uuid4().hex[:8].upper()}",
               "queue": category, "sla_hours": QUEUE_SLA_HOURS[category],
               "customer_id": customer_id, "summary": summary}
        with self._lock:
            self.requests.append(req)
        return {"request_id": req["request_id"], "queue": req["queue"],
                "sla_hours": req["sla_hours"]}

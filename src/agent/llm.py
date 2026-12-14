"""LLM layer (optional; the agent runs fully offline without a key).

Two providers, chosen by LLM_PROVIDER (default: groq when GROQ_API_KEY is set,
otherwise anthropic):

  groq       OpenAI-compatible /chat/completions with forced function calling
  anthropic  /v1/messages with forced tool use

Both use *forced tool calling*, so the model can only return JSON that matches a
schema:

  classify()  -> intents (enum list) + language          [prompts/intent_classifier_v3.md]
  draft()     -> rewording of already-verified claims     [prompts/answer_drafter_v1.md]

The model never decides behaviour, figures, queues or citations. classify()
output is enum-validated; draft() output can only re-word claims whose
citations and derivations are inherited from the code-built originals, and the
result is re-run through schema.validate() by the caller before it is used.

Fallback chain per call: primary model -> fallback model -> LLMUnavailable
(the caller then stays on the deterministic path).

Config (env or .env):
  LLM_PROVIDER                groq | anthropic
  GROQ_API_KEY                key for Groq
  ANTHROPIC_API_KEY           key for Anthropic
  LLM_PRIMARY_MODEL / LLM_FALLBACK_MODEL
                              defaults — groq: openai/gpt-oss-20b / openai/gpt-oss-120b
                                         anthropic: claude-sonnet-5-5 / claude-haiku-5-5
                              (model catalogues change; verify names in your provider console)
  LLM_REASONING_EFFORT        low|medium|high, sent only to gpt-oss models (default low)
  LLM_TPM_BUDGET              tokens/minute per model to stay under (e.g. 6500 on a free tier
                              limited to 8000); 0/unset = no client-side throttle
  LLM_INTENT_MODE             fallback (default: regex first, LLM only when regex returns 'other')
                              | first (LLM decides; A/B only — scored worse live)
  LLM_DRAFT                   1 = also let the LLM re-word verified claims (default 0: off)
  LLM_BASE_URL                override the endpoint root
  PRICE_IN_PER_1M / PRICE_OUT_PER_1M   unset = cost reported as null, never invented

NOTE: both HTTP shapes are verified against mocked responses in tests, not
against the live APIs (no keys/network in the build environment). Run
`python scripts/check_llm.py` to test your own key and models.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict, deque
from pathlib import Path

PROMPTS = Path(__file__).resolve().parents[2] / "prompts"
USER_AGENT = "grounded-service-agent/2.0"   # some gateways reject Python's default UA

INTENTS = [
    "limit_increase", "annual_fee", "interest_rate", "interest_free_period", "minimum_due",
    "late_fee", "cash_advance", "duplicate_statement", "fx_markup", "dispute_report",
    "dispute_info", "dispute_status", "card_block", "statement_request", "complaint",
    "standing_instruction", "kyc", "lounge", "income_assessment", "score_disclosure",
    "goodwill_reversal", "sales_request", "injection", "other",
]
LANGUAGES = ["en", "hi", "hinglish", "other"]

# Schemas stay in the portable subset (type/properties/items/enum/required);
# size and range limits are enforced in code below, not by the provider.
INTENT_TOOL = {
    "name": "submit_intents",
    "description": "Report the customer's intents (at most 4), each with verbatim evidence and a confidence, plus the language.",
    "input_schema": {
        "type": "object",
        "properties": {
            "intents": {"type": "array", "items": {
                "type": "object",
                "properties": {
                    "intent": {"type": "string", "enum": INTENTS},
                    "evidence": {"type": "string"},
                    "confidence": {"type": "string", "enum": ["high", "low"]},
                },
                "required": ["intent", "evidence", "confidence"]}},
            "language": {"type": "string", "enum": LANGUAGES},
        },
        "required": ["intents", "language"],
    },
}
ANSWER_TOOL = {
    "name": "submit_answer",
    "description": "Return the reworded claims; every original claim must be covered.",
    "input_schema": {
        "type": "object",
        "properties": {"claims": {"type": "array", "items": {
            "type": "object",
            "properties": {"source_claim": {"type": "integer"}, "text": {"type": "string"}},
            "required": ["source_claim", "text"]}}},
        "required": ["claims"],
    },
}


class LLMUnavailable(Exception):
    pass


def provider() -> str:
    chosen = os.environ.get("LLM_PROVIDER", "").strip().lower()
    if chosen in ("groq", "anthropic"):
        return chosen
    return "groq" if os.environ.get("GROQ_API_KEY") else "anthropic"


def _api_key() -> str | None:
    return os.environ.get("GROQ_API_KEY" if provider() == "groq" else "ANTHROPIC_API_KEY")


def available(transport=None) -> bool:
    return transport is not None or bool(_api_key())


def models() -> list[str]:
    default = (("openai/gpt-oss-20b", "openai/gpt-oss-120b") if provider() == "groq"
               else ("claude-sonnet-5-5", "claude-haiku-5-5"))
    return [os.environ.get("LLM_PRIMARY_MODEL", default[0]),
            os.environ.get("LLM_FALLBACK_MODEL", default[1])]


def prompt_text(name: str) -> str:
    return (PROMPTS / f"{name}.md").read_text(encoding="utf-8")


def prompt_version(name: str) -> str:
    digest = hashlib.sha256((PROMPTS / f"{name}.md").read_bytes()).hexdigest()[:8]
    return f"{name}+{digest}"


_WINDOW_S = 60.0
_usage: dict[str, deque] = defaultdict(deque)     # model -> (monotonic time, tokens) in the last minute
_usage_lock = threading.Lock()


def _throttle(model: str, estimate: int) -> None:
    """Client-side tokens-per-minute limiter (per model). Waits instead of letting the
    provider answer 429 — a 429 would silently push the request onto the regex path."""
    budget = int(os.environ.get("LLM_TPM_BUDGET", "0") or 0)
    if not budget:
        return
    while True:
        with _usage_lock:
            now, window = time.monotonic(), _usage[model]
            while window and now - window[0][0] > _WINDOW_S:
                window.popleft()
            if not window or sum(n for _, n in window) + estimate <= budget:
                return
            wait = _WINDOW_S - (now - window[0][0]) + 0.05
        time.sleep(min(max(wait, 0.1), _WINDOW_S))


def _record(model: str, tokens: int) -> None:
    with _usage_lock:
        _usage[model].append((time.monotonic(), tokens))


def _retry_after_s(headers, body: str) -> float | None:
    """Seconds the provider asks us to wait: Retry-After header, else 'try again in 2.3s'."""
    try:
        if headers and headers.get("retry-after"):
            return float(headers.get("retry-after"))
    except (TypeError, ValueError):
        pass
    m = re.search(r"try again in ([\d.]+)\s*(ms|s)", body)
    if m:
        return float(m.group(1)) / (1000 if m.group(2) == "ms" else 1)
    return None


def _post(url: str, headers: dict, body: dict, model: str) -> dict:
    payload = json.dumps(body).encode()
    for attempt in (1, 2):
        req = urllib.request.Request(url, data=payload, method="POST",
                                     headers={"content-type": "application/json",
                                              "user-agent": USER_AGENT, **headers})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as exc:       # keep the API's error text: a 400 is diagnosable
            try:
                detail = exc.read(400).decode("utf-8", "replace")
                wait = _retry_after_s(exc.headers, detail) if exc.code == 429 else None
            finally:
                exc.close()
            if exc.code == 429 and attempt == 1 and wait is not None and wait <= 15:
                time.sleep(wait + 0.3)              # short, provider-stated wait: retry same model once
                continue
            raise LLMUnavailable(f"HTTP {exc.code} from {model}: {detail}") from None
        except Exception as exc:                    # DNS, SSL, timeout, proxy...
            raise LLMUnavailable(f"{type(exc).__name__}: {exc}") from exc
    raise LLMUnavailable(f"retries exhausted for {model}")                # pragma: no cover


def _groq_call(model: str, system: str, user: str, tool: dict) -> tuple[dict, dict]:
    base = os.environ.get("LLM_BASE_URL", "https://api.groq.com/openai/v1")
    body = {
        # Generous budget: reasoning models (gpt-oss) spend completion tokens thinking
        # before they emit the tool call; a tight limit truncates the call mid-JSON.
        "model": model, "temperature": 0, "max_tokens": 2000,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "tools": [{"type": "function", "function": {
            "name": tool["name"], "description": tool["description"],
            "parameters": tool["input_schema"]}}],
        "tool_choice": {"type": "function", "function": {"name": tool["name"]}},
    }
    if "gpt-oss" in model:      # parameter only valid for the reasoning models
        body["reasoning_effort"] = os.environ.get("LLM_REASONING_EFFORT", "low")
    data = _post(f"{base}/chat/completions", {"authorization": f"Bearer {_api_key()}"}, body, model)
    try:
        call = data["choices"][0]["message"]["tool_calls"][0]["function"]
        if call["name"] != tool["name"]:
            raise KeyError("wrong tool")
        args = json.loads(call["arguments"])
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
        raise LLMUnavailable(f"no usable tool call in response from {model}: {exc}") from exc
    usage = data.get("usage", {})
    return args, {"tokens_in": usage.get("prompt_tokens", 0),
                  "tokens_out": usage.get("completion_tokens", 0)}


def _anthropic_call(model: str, system: str, user: str, tool: dict) -> tuple[dict, dict]:
    base = os.environ.get("LLM_BASE_URL", "https://api.anthropic.com")
    data = _post(f"{base}/v1/messages",
                 {"x-api-key": _api_key() or "", "anthropic-version": "2023-06-01"}, {
        "model": model, "max_tokens": 700, "temperature": 0, "system": system,
        "tools": [tool], "tool_choice": {"type": "tool", "name": tool["name"]},
        "messages": [{"role": "user", "content": user}]}, model)
    for block in data.get("content", []):
        if block.get("type") == "tool_use" and block.get("name") == tool["name"]:
            usage = data.get("usage", {})
            return block["input"], {"tokens_in": usage.get("input_tokens", 0),
                                    "tokens_out": usage.get("output_tokens", 0)}
    raise LLMUnavailable(f"no tool_use block in response from {model}")


def _http_call(model: str, system: str, user: str, tool: dict) -> tuple[dict, dict]:
    if not _api_key():
        raise LLMUnavailable(f"no API key for provider {provider()!r}")
    _throttle(model, (len(system) + len(user)) // 3 + 700)     # prompt estimate + completion headroom
    args, usage = (_groq_call if provider() == "groq" else _anthropic_call)(model, system, user, tool)
    _record(model, usage.get("tokens_in", 0) + usage.get("tokens_out", 0))
    return args, usage


def _run(system: str, user: str, tool: dict, validate, transport=None):
    """Try primary then fallback. `validate(tool_input)` returns the cleaned
    result or raises ValueError; an invalid output counts as a model failure."""
    call = transport or _http_call
    last: Exception | None = None
    for model in models():
        try:
            tool_input, usage = call(model, system, user, tool)
            return validate(tool_input), model, usage
        except (LLMUnavailable, ValueError, KeyError, TypeError) as exc:
            last = exc
    raise LLMUnavailable(str(last) if last else "no model available")


def classify(message: str, transport=None):
    """Returns ({"items": [{intent, evidence, confidence}], "intents": [names], "language"}, model, usage).
    Structure/enum validation only; whether to *trust* each item (evidence really in the
    message, high confidence, allowed intent) is decided by the caller."""
    def check(inp: dict) -> dict:
        items = inp["intents"]
        if not isinstance(items, list) or not 1 <= len(items) <= 4:
            raise ValueError(f"invalid intents {items!r}")
        clean = []
        for it in items:
            if isinstance(it, str):                   # tolerate models that return bare enum strings
                it = {"intent": it, "evidence": "", "confidence": "low"}
            if (not isinstance(it, dict) or it.get("intent") not in INTENTS
                    or it.get("confidence") not in ("high", "low")
                    or not isinstance(it.get("evidence", ""), str)):
                raise ValueError(f"invalid intent item {it!r}")
            clean.append({"intent": it["intent"], "evidence": it.get("evidence", "").strip(),
                          "confidence": it["confidence"]})
        lang = inp.get("language", "other")
        return {"items": clean, "intents": list(dict.fromkeys(c["intent"] for c in clean)),
                "language": lang if lang in LANGUAGES else "other"}
    return _run(prompt_text("intent_classifier_v3"),
                f"<customer_message>\n{message}\n</customer_message>",
                INTENT_TOOL, check, transport)


def draft(question: str, language: str, claim_texts: list[str], transport=None):
    """Returns ([{"source_claim": int, "text": str}, ...], model, usage).
    Structural checks only; grounding is re-validated by the caller."""
    def check(inp: dict) -> list[dict]:
        out = inp["claims"]
        if not isinstance(out, list) or not 1 <= len(out) <= 12:
            raise ValueError("bad claim count")
        cleaned = []
        for c in out:
            idx, text = c["source_claim"], c["text"]
            if (not isinstance(idx, int) or isinstance(idx, bool)
                    or not 0 <= idx < len(claim_texts)
                    or not isinstance(text, str) or not text.strip() or len(text) > 600):
                raise ValueError("bad claim entry")
            cleaned.append({"source_claim": idx, "text": text.strip()})
        if {c["source_claim"] for c in cleaned} != set(range(len(claim_texts))):
            raise ValueError("drafter dropped or invented a claim")
        return cleaned
    numbered = "\n".join(f"{i}. {t}" for i, t in enumerate(claim_texts))
    user = (f"language: {language}\n\n<customer_message>\n{question}\n</customer_message>\n\n"
            f"Verified claims:\n{numbered}")
    return _run(prompt_text("answer_drafter_v1"), user, ANSWER_TOOL, check, transport)

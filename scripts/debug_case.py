#!/usr/bin/env python3
"""Show exactly what the LLM and the regex each think, then what the agent does.

  python scripts/debug_case.py CUST-2001 "I would like a higher limit please."
  python scripts/debug_case.py CUST-2001 "..." --first     # force LLM-first mode
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):          # Windows consoles default to cp1252: ₹ / — must not crash
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(ROOT / "src"))
from agent import Agent, llm                          # noqa: E402
from agent.agent import classify_intents              # noqa: E402
from agent.env import load_dotenv                     # noqa: E402

load_dotenv()
args = [a for a in sys.argv[1:] if not a.startswith("--")]
if "--first" in sys.argv:
    os.environ["LLM_INTENT_MODE"] = "first"
if len(args) != 2:
    sys.exit(__doc__)
customer, question = args
print("regex intents :", classify_intents(question))
if llm.available():
    try:
        result, model, usage = llm.classify(question)
        print("LLM raw items  :", result["items"], "| language:", result["language"], "| model:", model, usage)
        from agent.agent import RESCUE_ALLOWED, accept_llm_items
        print("accepted (rescue gate):", accept_llm_items(result["items"], question, RESCUE_ALLOWED))
    except llm.LLMUnavailable as exc:
        print("LLM failed     :", exc)
r = Agent().handle(customer, question)
print("agent intents  :", r.intents, "| mode:", os.environ.get("LLM_INTENT_MODE", "fallback"))
print("behaviour      :", r.behaviour, "| model:", r.model)
print("errors         :", r.errors)
print("answer         :", r.answer)

#!/usr/bin/env python3
"""Check your LLM setup in isolation (does not run the agent).

  python scripts/check_llm.py

Loads .env, then sends one real forced-tool-call per configured model using the
same code the agent uses, and prints either the parsed result or the provider's
own error body. Your key is never printed.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):          # Windows consoles default to cp1252: ₹ / — must not crash
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(ROOT / "src"))
from agent import llm                    # noqa: E402
from agent.env import load_dotenv        # noqa: E402

loaded = load_dotenv()
print("loaded from .env:", ", ".join(loaded) or "(nothing — .env missing or already in environment)")
print("provider:", llm.provider(), "| key present:", bool(llm._api_key()), "| models:", llm.models())
if not llm.available():
    sys.exit("No API key for this provider. Put GROQ_API_KEY=... in .env (see .env.example).")

ok = True
for model in llm.models():
    try:
        out, usage = llm._http_call(model, "Classify the customer's message.", 
                                    "<customer_message>\nwhat is the forex markup?\n</customer_message>",
                                    llm.INTENT_TOOL)
        print(f"\n[OK]   {model}\n       -> {out}  usage={usage}")
    except llm.LLMUnavailable as exc:
        ok = False
        print(f"\n[FAIL] {model}\n       {exc}")
sys.exit(0 if ok else 1)

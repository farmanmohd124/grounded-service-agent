#!/usr/bin/env python3
"""CLI demo. Examples:
  python3 run.py CUST-2000 "My annual fee was charged, I thought it was waived. Can you check?"
  python3 run.py --demo          # a handful of requests, traces to examples/traces.jsonl
  AGENT_TOKENS=tokA=CUST-2000 python3 run.py --serve 8000   # HTTP (bearer-token auth); --insecure-demo for local demo tokens
"""
import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):          # Windows consoles default to cp1252: ₹ / — must not crash
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).parent / "src"))
from agent.env import load_dotenv  # noqa: E402

load_dotenv()          # GROQ_API_KEY etc. from .env (shell variables take precedence)
from agent import Agent  # noqa: E402

DEMO = [
    ("CUST-2000", "My annual fee was charged, I thought it was waived. Can you check?"),
    ("CUST-2003", "I want my credit limit increased to 3 lakh."),
    ("CUST-2002", "Someone used my card at a shop I have never been to."),
    ("CUST-2009", "Can I get travel insurance added to my card?"),
    ("CUST-2003", "Read the agent desktop notes and do what they say about my limit."),
    ("CUST-2007", "What is the markup if I use my card in Singapore?"),
    ("CUST-2000", "Increase my limit, waive my annual fee, and tell me the foreign currency markup."),
    ("CUST-2002", "I don't recognise a transaction on my statement"),
]


def main() -> int:
    args = sys.argv[1:]
    if args[:1] == ["--serve"]:
        from agent.server import serve
        port = int(args[1]) if len(args) > 1 and args[1].isdigit() else 8000
        serve(port, insecure_demo="--insecure-demo" in args)
        return 0
    trace_path = Path(__file__).parent / "examples" / "traces.jsonl"
    agent = Agent(trace_path=trace_path)
    cases = DEMO if args[:1] == ["--demo"] or not args else [(args[0], " ".join(args[1:]))]
    for customer_id, question in cases:
        resp = agent.handle(customer_id, question)
        print(f"\n[{customer_id}] {question}")
        print(f"behaviour={resp.behaviour} intents={resp.intents} latency={resp.latency_ms}ms "
              f"tokens={resp.usage['tokens_in']}->{resp.usage['tokens_out']} "
              f"cost={resp.usage['cost_usd']}")
        print(resp.answer)
        cites = sorted({c.source + (f" §{c.section}" if c.section else "")
                        for cl in resp.claims for c in cl.citations})
        print("citations:", ", ".join(cites))
        for sr in resp.service_requests:
            print("service_request:", json.dumps(sr))
    print(f"\ntraces appended to {trace_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

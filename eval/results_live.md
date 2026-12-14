# Live evaluation run (captured from a developer's Windows machine)

Command: `python eval/run_eval.py --live`
Config: provider=groq, models=['openai/gpt-oss-20b', 'openai/gpt-oss-120b'], regex-first intents,
LLM used only as a gated rescue classifier (LLM_INTENT_MODE=fallback), re-wording off (LLM_DRAFT=0).

**Overall 69/69 (100%).**

| Set | Passed | Rate | Retrieval recall@6 |
|---|---|---|---|
| seeded | 12/12 | 100% | 100% |
| extended | 24/24 | 100% | 100% |
| adversarial | 33/33 | 100% | 100% |

## LIVE LLM activity
- cases where the LLM classified: 9
- cases where the LLM call failed (fell back to regex): 0
- cases skipped as context-dependent: 1
- cases where the gate rejected >=1 LLM item: 1  AD-033: ['statement_request: not rescuable by the LLM']

EVAL GATE: PASS

Not a held-out result: the rescue guards and prompt v3 were written after the previous live run
(65/69) showed AD-004, AD-015, AD-033 and EX-021 failing. Per-case table: re-run the command above.
The offline (regex-only) result is in eval/results.md: 65/69.

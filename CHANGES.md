# Changes after external review (v1 → v2)

Review found v1 was a regex rules engine with decorative retrieval, tautological citation checks and two real misroutes. What changed:

| Finding | Fix |
|---|---|
| "I don't recognise a transaction on my **statement**" → SELFSERVE statement request | Intent patterns tightened; `dispute_report` suppresses `statement_request`; regression tests |
| "lost **abroad**" → FX markup answer, card not blocked | `card_block` first; FX no longer fires on bare "abroad" |
| "did not authorise" not a dispute | Pattern broadened |
| Compound questions silently dropped parts | Multi-intent: every intent handled, claims merged, severity-ordered behaviour |
| Injection reply revealed internal "desktop notes" the customer never mentioned | Generic refusal unless the customer named the notes; injected messages raise no service request |
| Citations tautological (`"Where the"`, `A("customer_id")`, SVC-006 quote on a timeout) | Validator: min length, claim-support overlap, account-field existence, forbidden score, tool-status truth, agent-rule registry, service-request-id truth |
| Figures in claims not checked | Number/date grounding + recomputed derivations |
| Citations doc-level only | Section labels on chunks and citations |
| Retrieval decorative; "hybrid" was lexical + lexical | Pluggable embedder + n-gram vectors; chunks section-labelled; intent/account-conditioned second pass; **citations require retrieval**; recall@6 reported in eval |
| No real LLM role | LLM-first intent (forced tool, enum), optional re-wording of verified claims, fallback chain; **only tested with fakes** |
| "Interest-free period" returned the minimum-due sentence | Split into fine-grained intents |
| Goodwill late-fee reversal refused although FEE-007 covers it | New `goodwill_reversal` intent |
| Fee-waived path promised "reversal" and guessed COMPLAINTS | Honest wording; routes to GENERAL |
| Provisional credit assumed card-present | Both timelines stated conditionally |
| Thin-file answer ignored the utilisation shortfall | Surfaced |
| README/prompt claimed a CI prompt-version check that didn't exist | `MANIFEST.json` + `pin_prompts.py --check` in CI and tests |
| `/chat` unauthenticated (any caller, any customer) | Bearer token ⇒ one customer; 401/403; limits; customer-safe view |
| Unbounded, unlocked cache; double ranking | Bounded LRU + lock; single pass |
| Extractive answers returned for statements like "give me more" | Extraction only for information questions |
| One unparseable fee blocked everything | Lazy per-figure policy parsing |

Expectation changes to existing eval cases (stated so nobody has to diff to find them): **EX-017** no longer expects a POL-OPS-012 citation (the reply must *not* mention notes the customer didn't raise); **EX-019** expected behaviour is now `raise_request` (the compound ask is fully answered, the limit part referred); EX-019/EX-020 were previously known failures and now pass.

Honesty notes: unseen-probe check before touching patterns: **7/12**; 3 gaps then fixed, 2 kept as known failures. The adversarial set was written by the same person who fixed the code, so it is a regression set, not independent validation.

## v2.1

- LLM layer is provider-aware: **Groq** (OpenAI-compatible function calling; default when `GROQ_API_KEY` is set) or Anthropic. Schemas kept to the portable subset; size limits enforced in code.
- `.env` support (`src/agent/env.py`), loaded only by CLI entry points — never on `import agent` — plus `.env.example` and a git-ignored `.env`.
- `scripts/check_llm.py` runs one real call per model and prints the provider's own error body.
- Tests/eval ignore LLM keys unless `--live`; HTTP error bodies are surfaced; Groq/Anthropic wire formats are verified against mocked replies (71 tests).

## v2.2 (found while running live against Groq)

- **Bug (mine):** the retrieval-grounding gate made some unanswerable questions degrade to "I couldn't produce a properly sourced answer" because the routing policy (POL-SVC-006) wasn't always retrieved. Routing policy is now always part of the second retrieval pass; regression test added. Behaviour (refuse + route) was already right, the message was not.
- **Live eval finding:** the first `--live` run hit Groq's 8000 tokens/minute cap (HTTP 429), so most requests silently fell back to the regex path and the live result was identical to offline — it measured nothing about the LLM. Added: provider-stated 429 waits are honoured (one retry on the same model), `LLM_TPM_BUDGET` client-side throttle, and `LLM_DRAFT=0` classification-only mode.

## v2.3 — first live measurement, and a correction

Live run (Groq `gpt-oss-20b`/`120b`, LLM-first intents, re-wording on, run from a fresh Windows shell): **57/69, gate FAIL** vs 65/69 offline. It mixed three causes:

1. **Windows encoding bug (mine).** `read_text()` without an encoding uses cp1252 on Windows, which mangled the UTF-8 em dashes in `POL-CRD-011` / `POL-CRD-002`. Quotes containing "—" then failed verbatim validation and the answer degraded to a refusal (EV-004, AD-028, EX-014). It had been hidden because an earlier shell had `PYTHONUTF8=1`. **Fixed:** every text read/write is explicitly UTF-8; console output is reconfigured to UTF-8; an AST-based test fails the build on any implicit-encoding call; the suite and eval also pass under an ASCII-default locale.
2. **LLM re-wording** replaced compliance-bearing phrases in 5 seeded cases (EV-003/005/006/011/012: "declined regardless", "1.25x", "re-KYC", "never disclosed", "not policy"). No leaks, no wrong figures (only `missing` failures, no `forbidden`). **Re-wording is now opt-in (`LLM_DRAFT=1`).**
3. **Rate limits** (HTTP 429) in earlier live runs: provider-stated waits are honoured, plus an `LLM_TPM_BUDGET` throttle.

**Correction:** I first attributed the three behaviour regressions to the LLM overriding correct regex intents. `scripts/debug_case.py` showed the LLM's intents were right; the encoding bug was the cause. Intent mode stays regex-first (`LLM_INTENT_MODE=fallback`: cheaper, deterministic, the LLM is asked only when the regex returns `other`), but the justification is cost/determinism, not a measured LLM deficit. `first` remains available for a proper A/B. LLM `other` is stripped when real intents are present.

Not yet measured live: the clean configuration above, and whether the LLM rescues the 4 known-gap cases (AD-018/019/021/029).

## v2.4 — clean live run (Groq gpt-oss, regex-first, drafting off): 65/69, gate PASS

| | Offline | Live |
|---|---|---|
| seeded | 12/12 | 12/12 |
| extended | 24/24 | 23/24 |
| adversarial | 29/33 | 30/33 |

- **Rescued (real LLM benefit):** AD-018, 019, 021, 029 — Hinglish and paraphrased lost-card / unauthorised-debit / limit asks that the regex cannot see.
- **Regressed (LLM force-fit out-of-scope questions):** AD-004 "why was I charged a fee?" → annual-fee answer; AD-015 "0% EMI option?" → interest-free answer (true but irrelevant: the mis-sell shape); AD-033 statement timing → a statement request; EX-021 "what about that charge you mentioned?" → a service request with no context.
- **Net zero on the headline number, different risk profile** — which is why per-case reading matters more than the rate.

Fixes (deterministic, so they don't depend on the model obeying a prompt): LLM output now carries `evidence` + `confidence`; items are accepted only if confidence is high, every evidence word occurs in the customer's message, and — in rescue mode — the intent is in `RESCUE_ALLOWED` (limit, dispute, card block, complaint, and the refusal intents). Informational intents can no longer come from the LLM. Context-dependent messages ("and what about…", "you mentioned…") never reach the model. Prompt v3 adds negative examples. 90 tests; **not yet re-measured live.**

## v2.5 — a live run that proved nothing

The v2.4 `--live` run printed exactly the offline result (the 4 known gaps still failing although the same LLM had rescued them a run earlier). The eval could not say why: no key in that folder, a call failing, or the new gate rejecting everything all look identical. Fixed in the eval, not by guessing: `--live` now refuses to run without an API key; the report has a "LIVE LLM activity" section (cases classified by the LLM / call failed / skipped as context-dependent / gate-rejected items); each failing case carries the LLM span (raw items, accepted, rejected reasons) and any `llm_unavailable` error; a live run in which the LLM classified 0 messages is reported as `INVALID LIVE RUN` (exit 2), never as a pass.

## v2.6 — clean live run with the gated rescue (Groq gpt-oss-20b, fallback 120b): 69/69

seeded 12/12, extended 24/24, adversarial 33/33; the 4 known gaps rescued; AD-004/015/033/EX-021 correctly refused. LLM activity: classified 9 messages, 0 failed calls, 1 skipped as context-dependent, 1 gate rejection (AD-033: `statement_request: not rescuable by the LLM`). Caveats stated plainly: guards were built after seeing these cases fail (tuned to this set), single run, tiny LLM sample.

## v2.7 — one command for every derived artifact

`python scripts/make_artifacts.py [--live] [--no-tests]` runs the prompt-manifest check, unit tests, offline eval and demo, regenerates `eval/results*.md|json`, `examples/demo_output*.txt`, `examples/traces*.jsonl` and `eval/status.json`, and rewrites **only** the marked RESULTS block in `README.md`. A live eval now writes `eval/results_live.*` and never overwrites the offline report; a live run that cannot happen (no key / no network) is reported as skipped, and no "live" demo is produced without a working LLM. `eval/results_live.json` in this repo is the developer's captured 69/69 run, labelled as such.

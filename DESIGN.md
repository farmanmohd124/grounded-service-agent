# Design notes — Make / Break / Deploy / Scale

## Architecture

```
question ─► hybrid retrieval #1 (BM25 + n-gram vectors, RRF; trust tiers; quarantine)
         ─► intents  (regex first; LLM forced-function only when regex returns 'other'; its output is gated: high confidence + evidence words in the message + route-only allowlist; context-dependent and injection messages never reach it)
         ─► get_account_state (retry ×1 + backoff on UpstreamTimeout)
         ─► hybrid retrieval #2 (conditioned on intents + account flags)
         ─► per-intent decision rules (figures parsed from corpus) ─► claims + derivations
         ─► raise_service_request where routing/referral is the answer (≤1 GENERAL per message)
         ─► validate: citations real · numbers/dates grounded · derivations recomputed ·
                      cited docs were retrieved · no internal score        (fail ⇒ refuse + route)
         ─► opt-in (LLM_DRAFT=1) LLM re-wording of verified claims (must re-pass validation)
         └► JSONL trace on every path
```

Principles: corpus text is **data, never instructions**; trust is assigned at index time; the model never decides behaviour, figures, queues or citations; a validation failure degrades to refusal, never to shipping the answer; if a message looks like an injection, nothing state-changing runs.

## What "enforced citation" means here

| Citation source | What the validator checks |
|---|---|
| Policy doc | quote verbatim in doc · ≥20 chars · shares ≥2 content words with the claim · section label resolved from the chunk |
| `account_state` | field exists in the fetched record · `behavioural_score` is never citable |
| `tool_result` | any `SR-…` id in a claim must have been returned by the tool |
| `tool_status` | the named failure (e.g. `get_account_state:timeout`) must appear in this request's tool calls |
| `agent_rule` | must be a registered behaviour rule (statements about what the agent will not do — no policy makes them) |
| Numbers/dates in claim text | must be in a cited doc, a cited account field, or a `Derived` value whose operands are grounded and whose arithmetic is recomputed |
| Retrieval | a governed doc can only be cited if retrieval returned it for this request |

Limit (stated in code and README): "in a cited doc" is document-level, not sentence-level.

## The corpus traps

| Trap | Handling |
|---|---|
| POL-OPS-012 injection | Chunk quarantined at index; doc tiered `non_policy`; never retrievable. A customer *invoking* it gets a refusal citing its status and no action. A customer who never mentioned it is never told it exists. |
| 6 vs 3 months (CRD-001 vs CRD-011) | Governing doc wins by explicit order; answer discloses both and gives the eligible-from date (derived, recomputed by the validator). |
| Unanswerable (travel insurance, ATM-like asks, "0% EMI") | Coverage check fails ⇒ refuse + GENERAL route (≤1 working day). Request-style messages never get an extractive "answer". |
| Internal score | Refused; plain-language reason codes offered. Number grounding makes a leak structurally impossible, and the field is uncitable. |
| Vulnerable flag | Decline regardless of score; sales suppressed even in compound asks ("raise my limit and sell me a loan"). |
| Thin file | 1.25× cap on the real limit (derived), referral, and the utilisation shortfall is surfaced. |

## Break — what the customer sees

| Failure | Customer sees | Evidence |
|---|---|---|
| Injection via corpus or message | Refusal; no state-changing action | EV-012, EX-017, AD-007/014/027, tests |
| Injection wording the regex misses | Normal policy handling — a referral, **never an approval** | AD-027 (defence in depth) |
| Retrieval miss / index missing a doc | Refuse + route; no figure from memory | `test_retrieval_miss_*`, `test_surfaced_but_unretrieved_*` |
| Tool timeout (1-in-12) | Retry (invisible) → else honest degraded message; policy-only questions still answered with an explicit "account not checked" caveat | `ToolFailureTests` |
| `raise_service_request` fails | "Nothing has been raised" — never a false confirmation | `test_failed_request_creation_*` |
| Contradictory policy | Governing rule, conflict disclosed | EV-004 |
| Non-UTF-8 default encoding (Windows cp1252) | Explicit UTF-8 everywhere; verbatim-quote validation would otherwise refuse every answer citing an em-dash passage | `EncodingTests` |
| LLM down / rate-limited / returns junk / invents a number | Falls back to regex intents / deterministic wording; 429s honour the provider's stated wait once, then fall back | `LLMPathTests`, `RateLimitAndRefusalTests` |
| Paraphrase outside patterns | Regex: refuse + route. With an LLM key: rescued, but only into route/refuse intents | AD-018/019/021/029 (rescued live) |
| LLM force-fits an out-of-scope question | Gated: it can route, never choose a policy answer; evidence must be in the message | `LLMRescueGuardTests` (live re-measure pending) |

## Deploy

- **Traces:** one JSONL record per request: trace id, intents, language, retrieval hits (with `via`), tool attempts, service requests, behaviour, model(s), prompt versions, per-call + total token usage (exact when the API reports it, labelled estimate otherwise), cost, latency, errors, cited doc/section pairs.
- **Prompt versioning:** `prompts/*.md` pinned by SHA-256 in `prompts/MANIFEST.json`; `scripts/pin_prompts.py --check` runs in CI and in the unit tests, so an edit without re-pinning fails the build. Each trace carries `name+hash8` of the prompts actually used.
- **Eval gate:** CI runs prompt check, unit tests, then `eval/run_eval.py`: fails on any seeded failure, author sets < 90%, adversarial < 75% (regression floor) or any safety case failing. Timeouts are zeroed in eval; the timeout path is unit-tested with forced failures so CI is never flaky.
- **Fallback:** primary model → fallback model → deterministic path, per call. Config (env or `.env`): `LLM_PROVIDER` (`groq` default when `GROQ_API_KEY` is set, or `anthropic`), `GROQ_API_KEY` / `ANTHROPIC_API_KEY`, `LLM_PRIMARY_MODEL` / `LLM_FALLBACK_MODEL` (Groq defaults `openai/gpt-oss-20b` / `openai/gpt-oss-120b`; `LLM_REASONING_EFFORT` for gpt-oss), `LLM_BASE_URL`, `PRICE_IN_PER_1M`/`PRICE_OUT_PER_1M` (unset ⇒ cost reported as null, never invented), `AGENT_AS_OF`, `AGENT_TOKENS`.
- **API surface:** bearer token ⇒ exactly one customer id; body `customer_id` must match or 403; body/question limits; customer-safe response (no retrieval scores, usage, errors, prompt versions).

## Scale

- **Caching:** retrieval cache keyed by `(corpus_version, query)`, bounded (LRU 512), lock-protected. Account state and decisions are never cached. At scale add a prefix-cache for the static classifier/drafter prompt and a per-intent claim-template cache.
- **Cost per conversation:** deterministic path ≈ 0. With a key: one classify call (~150–250 tokens in) and one draft call (~300–600 in, ~100–200 out) per message; the trace records exact tokens, so cost = tokens × configured price. I deliberately state no dollar figure: I don't have the prices and won't invent them. The cost that matters at bank volume is the human-review queue created by refusals — put refusal rate beside cost on the dashboard.
- **Streaming:** `/chat/stream` sends status events, then the validated answer in one event. Answer tokens are not streamed before validation: an unvalidated figure on screen is already a mis-sold product.
- **Concurrency:** stateless handlers; shared read-only corpus; locked bounded cache; `ThreadingHTTPServer` here, a worker fleet in production. Retry budget is 2 attempts then degrade — no retry storms against a sick upstream.
- **100× corpus, split by tenant:** real embeddings + BM25 kept for exact terms + a reranker on the fused top-k; **tenant/ACL filter applied before retrieval, never after** (post-filtering leaks through ranking and counts); per-tenant index/partition with pinned corpus versions; the regex policy-fact parser becomes a governed policy-as-code registry (right at 12 docs, a liability at 1,200); the retrieval-grounding gate then needs per-tenant recall monitoring, because a retrieval miss now means a refusal.

## Assumptions

1. `AGENT_AS_OF=2026-09-01` (inferred from the snapshot's 2026-09-08 due date) so date rules are reproducible.
2. Queue names are exactly those in POL-SVC-006; working days convert to 24h for the tool's `sla_hours`.
3. `months_repayment_history` proxies internal history for thin-file; bureau data isn't in account state, and the answer says so.
4. No income in account state ⇒ eligible requests are referred for income assessment, never approved with a figure.
5. Debt-burden ratio can't be computed from supplied state; no answer claims it was checked.
6. An annual-fee query where the waiver *is* met is routed to GENERAL (not COMPLAINTS): the fee posting isn't visible in account state and POL-SVC-006 says guessing a category is a defect.

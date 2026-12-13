# Grounded Banking Service Agent

I built this as a Python prototype for answering credit-card service questions from a small policy library and a set of sample customer accounts. It is designed to be cautious: when it cannot verify an answer from the available information, it refuses to guess and routes the question for human review.

## Run it

The project uses Python 3.10+ and the standard library.

```bash
python3 run.py --demo
python3 run.py CUST-2000 "My annual fee was charged. Can you check if it should be waived?"
python3 -m unittest discover -s tests
python3 scripts/pin_prompts.py --check
python3 eval/run_eval.py
```

To start the HTTP server locally, set a token-to-customer mapping first:

```bash
AGENT_TOKENS=tokA=CUST-2000 python3 run.py --serve 8000
```

The demo server is available with `--insecure-demo`; it is not intended for deployment.

### Optional LLM setup

The agent works without an API key. To try the optional LLM features, copy `.env.example` to `.env` and add a Groq key. Anthropic is also supported by setting `LLM_PROVIDER=anthropic` and `ANTHROPIC_API_KEY`.

Then check the provider configuration and run the demo:

```bash
python3 scripts/check_llm.py
python3 run.py --demo
```

Intent detection uses regex by default and asks the LLM only when the regex patterns do not recognize the request. Set `LLM_INTENT_MODE=first` to compare with LLM-first classification. LLM answer rewording is off by default; set `LLM_DRAFT=1` to enable it. Live evaluation is opt-in with `python3 eval/run_eval.py --live` and may incur provider costs or hit rate limits. Regular tests and the default evaluation run offline.

## What it does

For each request, the agent:

1. Searches the policy documents using BM25 and fuzzy character n-gram vectors, then combines the rankings.
2. Identifies one or more customer intents. Regex handles recognized requests; the optional LLM can classify messages the patterns miss.
3. Fetches the account snapshot, retrying once after a timeout.
4. Applies deterministic handlers. Policy figures are parsed from the documents at runtime.
5. Validates the response before returning it. Policy quotes must match the source, account citations must point to real fields, and numbers and dates must be grounded. The internal behavioural score is never citable.
6. Optionally asks the LLM to reword verified claims. The reworded version keeps the original citations and must pass validation too.

If retrieval or validation cannot support an answer, the agent refuses and routes the request to a human. The model does not decide approvals, policy figures, queues, or citations.

The retrieval index combines BM25 with an offline hashed n-gram vectorizer. The vectorizer helps with spelling and word-form differences, but it is not a semantic embedding model. Policy documents are treated as data, not instructions; injected or non-policy text cannot support a factual answer.

## Current evaluation

The offline evaluation has 69 cases across three sets:

| Set | Passed | Rate |
|---|---:|---:|
| Seeded | 12/12 | 100% |
| Extended | 24/24 | 100% |
| Adversarial | 29/33 | 88% |
| **Overall** | **65/69** | **94%** |

The four remaining adversarial failures are known paraphrase gaps. In those cases the agent refuses or routes to a human rather than taking an unsafe action. The cases were written during development, so this score is useful for regression checks, not an independent benchmark. The detailed report is in [eval/results_offline.md](eval/results_offline.md).

## Trade-offs and limitations

- The account and service tools use local sample data. The HTTP bearer-token mapping is a demo boundary, not integration with a bank identity provider.
- There is no conversation memory, and the agent does not automatically approve credit-limit increases. The sample account data does not include the income assessment needed to make that decision.
- A number is considered grounded if it appears somewhere in a cited policy document, not necessarily in the exact quoted sentence. That check could be more precise.
- Policy facts are parsed from document text, so a policy rewrite may cause the agent to refuse until the parser is updated.
- The evaluation checks expected behaviour, citations, and selected phrases. It does not assess tone or regulatory suitability.
- Traces currently include the customer's question text. That should be redacted before using this design with real customer data.
- Working-day service levels are represented as 24-hour intervals in the sample tool contract; a production system should use a business calendar.

My next steps would be to broaden the live LLM evaluation, improve the known intent gaps with fresh paraphrases, and replace the sample account and service tools before considering any production use. For the architecture and failure cases, see [DESIGN.md](DESIGN.md); for the change history, see [CHANGES.md](CHANGES.md).

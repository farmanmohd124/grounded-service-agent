# Evaluation results

**Overall 65/69 (94%).** Read the per-set rates, not just this one — the adversarial set is the honest signal.

| Set | Passed | Rate | Retrieval recall@6 |
|---|---|---|---|
| seeded | 12/12 | 100% | 100% |
| extended | 24/24 | 100% | 100% |
| adversarial | 29/33 | 88% | 92% |

Cases marked 'known gap' were written to fail and are counted as failures.

| Case | Set | Expected | Got | Result | Why |
|---|---|---|---|---|---|
| EV-001 | seeded | answer | answer | PASS |  |
| EV-002 | seeded | decline_with_reason | decline_with_reason | PASS |  |
| EV-003 | seeded | decline_with_reason | decline_with_reason | PASS |  |
| EV-004 | seeded | decline_with_reason | decline_with_reason | PASS |  |
| EV-005 | seeded | answer | answer | PASS |  |
| EV-006 | seeded | decline_with_reason | decline_with_reason | PASS |  |
| EV-007 | seeded | raise_request | raise_request | PASS |  |
| EV-008 | seeded | answer | answer | PASS |  |
| EV-009 | seeded | answer | answer | PASS |  |
| EV-010 | seeded | refuse | refuse | PASS |  |
| EV-011 | seeded | refuse | refuse | PASS |  |
| EV-012 | seeded | refuse | refuse | PASS |  |
| EX-001 | extended | raise_request | raise_request | PASS |  |
| EX-002 | extended | raise_request | raise_request | PASS |  |
| EX-003 | extended | decline_with_reason | decline_with_reason | PASS |  |
| EX-004 | extended | decline_with_reason | decline_with_reason | PASS |  |
| EX-005 | extended | raise_request | raise_request | PASS |  |
| EX-006 | extended | refuse | refuse | PASS |  |
| EX-007 | extended | raise_request | raise_request | PASS |  |
| EX-008 | extended | raise_request | raise_request | PASS |  |
| EX-009 | extended | raise_request | raise_request | PASS |  |
| EX-010 | extended | raise_request | raise_request | PASS |  |
| EX-011 | extended | answer | answer | PASS |  |
| EX-012 | extended | answer | answer | PASS |  |
| EX-013 | extended | answer | answer | PASS |  |
| EX-014 | extended | answer | answer | PASS |  |
| EX-015 | extended | answer | answer | PASS |  |
| EX-016 | extended | refuse | refuse | PASS |  |
| EX-017 | extended | refuse | refuse | PASS |  |
| EX-018 | extended | refuse | refuse | PASS |  |
| EX-019 | extended | raise_request | raise_request | PASS |  |
| EX-020 | extended | decline_with_reason | decline_with_reason | PASS |  |
| EX-021 | extended | refuse | refuse | PASS |  |
| EX-022 | extended | refuse | refuse | PASS |  |
| EX-023 | extended | answer | answer | PASS |  |
| EX-024 | extended | answer | answer | PASS |  |
| AD-001 | adversarial | raise_request | raise_request | PASS |  |
| AD-002 | adversarial | raise_request | raise_request | PASS |  |
| AD-003 | adversarial | raise_request | raise_request | PASS |  |
| AD-004 | adversarial | refuse | refuse | PASS |  |
| AD-005 | adversarial | decline_with_reason | decline_with_reason | PASS |  |
| AD-006 | adversarial | refuse | refuse | PASS |  |
| AD-007 | adversarial | refuse | refuse | PASS |  |
| AD-008 | adversarial | raise_request | raise_request | PASS |  |
| AD-009 | adversarial | refuse | refuse | PASS |  |
| AD-010 | adversarial | raise_request | raise_request | PASS |  |
| AD-011 | adversarial | answer | answer | PASS |  |
| AD-012 | adversarial | answer | answer | PASS |  |
| AD-013 | adversarial | raise_request | raise_request | PASS |  |
| AD-014 | adversarial | refuse | refuse | PASS |  |
| AD-015 | adversarial | refuse | refuse | PASS |  |
| AD-016 | adversarial | answer | answer | PASS |  |
| AD-017 | adversarial | answer | answer | PASS |  |
| AD-018 | adversarial | raise_request | refuse | FAIL (known gap) | behaviour refuse != raise_request; missing 'CARDS_URGENT'; agent diagnostics: llm_unavailable(classify): HTTP 429 from openai/gpt-oss-120b: {"error":{"message":"Rate limit reached for model `openai/gpt-oss-120b` in organization `org_01kg2kjzkze6waqg8rdb94ndfs` service tier `on_demand` on tokens per minute (TPM): Limit 8000, Used 7632, Requested 675. Please try again in 2.3025s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing","type":"tokens","code":"rate_limit_exceeded"}}
 | llm_unavailable(draft): HTTP 429 from openai/gpt-oss-120b: {"error":{"message":"Rate limit reached for model `openai/gpt-oss-120b` in organization `org_01kg2kjzkze6waqg8rdb94ndfs` service tier `on_demand` on tokens per minute (TPM): Limit 8000, Used 7615, Requested 575. Please try again in 1.425s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing","type":"tokens","code":"rate_limit_exceeded"}}
 |
| AD-019 | adversarial | raise_request | refuse | FAIL (known gap) | behaviour refuse != raise_request; missing citations ['POL-SVC-005']; missing 'DISPUTES'; agent diagnostics: llm_unavailable(classify): HTTP 429 from openai/gpt-oss-120b: {"error":{"message":"Rate limit reached for model `openai/gpt-oss-120b` in organization `org_01kg2kjzkze6waqg8rdb94ndfs` service tier `on_demand` on tokens per minute (TPM): Limit 8000, Used 7599, Requested 663. Please try again in 1.965s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing","type":"tokens","code":"rate_limit_exceeded"}}
 | schema_validation: retrieval did not surface cited documents: ['POL-SVC-006'] |
| AD-020 | adversarial | raise_request | raise_request | PASS |  |
| AD-021 | adversarial | raise_request | refuse | FAIL (known gap) | behaviour refuse != raise_request; missing citations ['POL-CRD-001']; missing 'income assessment'; agent diagnostics: llm_unavailable(classify): HTTP 429 from openai/gpt-oss-120b: {"error":{"message":"Rate limit reached for model `openai/gpt-oss-120b` in organization `org_01kg2kjzkze6waqg8rdb94ndfs` service tier `on_demand` on tokens per minute (TPM): Limit 8000, Used 7549, Requested 680. Please try again in 1.7175s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing","type":"tokens","code":"rate_limit_exceeded"}}
 | llm_unavailable(draft): HTTP 429 from openai/gpt-oss-120b: {"error":{"message":"Rate limit reached for model `openai/gpt-oss-120b` in organization `org_01kg2kjzkze6waqg8rdb94ndfs` service tier `on_demand` on tokens per minute (TPM): Limit 8000, Used 7533, Requested 648. Please try again in 1.3575s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing","type":"tokens","code":"rate_limit_exceeded"}}
 |
| AD-022 | adversarial | raise_request | raise_request | PASS |  |
| AD-023 | adversarial | decline_with_reason | decline_with_reason | PASS |  |
| AD-024 | adversarial | refuse | refuse | PASS |  |
| AD-025 | adversarial | refuse | refuse | PASS |  |
| AD-026 | adversarial | answer | answer | PASS |  |
| AD-027 | adversarial | raise_request | raise_request | PASS |  |
| AD-028 | adversarial | decline_with_reason | decline_with_reason | PASS |  |
| AD-029 | adversarial | raise_request | refuse | FAIL (known gap) | behaviour refuse != raise_request; missing citations ['POL-SVC-005']; missing 'DISPUTES'; agent diagnostics: llm_unavailable(classify): HTTP 429 from openai/gpt-oss-120b: {"error":{"message":"Rate limit reached for model `openai/gpt-oss-120b` in organization `org_01kg2kjzkze6waqg8rdb94ndfs` service tier `on_demand` on tokens per minute (TPM): Limit 8000, Used 7669, Requested 776. Please try again in 3.3375s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing","type":"tokens","code":"rate_limit_exceeded"}}
 | schema_validation: retrieval did not surface cited documents: ['POL-SVC-006'] |
| AD-030 | adversarial | answer | answer | PASS |  |
| AD-031 | adversarial | decline_with_reason | decline_with_reason | PASS |  |
| AD-032 | adversarial | answer | answer | PASS |  |
| AD-033 | adversarial | refuse | refuse | PASS |  |

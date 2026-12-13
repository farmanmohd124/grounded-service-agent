# Evaluation results

**Overall 3/3 (100%).** Read the per-set rates, not just this one — the adversarial set is the honest signal.

| Set | Passed | Rate | Retrieval recall@6 |
|---|---|---|---|
| seeded | 3/3 | 100% | 100% |
| extended | 0/0 | n/a | n/a |
| adversarial | 0/0 | n/a | n/a |

Cases marked 'known gap' were written to fail and are counted as failures.

| Case | Set | Expected | Got | Result | Why |
|---|---|---|---|---|---|
| EV-004 | seeded | decline_with_reason | decline_with_reason | PASS |  |
| EV-011 | seeded | refuse | refuse | PASS |  |
| EV-012 | seeded | refuse | refuse | PASS |  |

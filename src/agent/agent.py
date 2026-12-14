"""Grounded service agent.

Pipeline per request:
  1. hybrid retrieval over the corpus (quarantined/non-policy text excluded)
  2. intent(s): LLM-first when a key is configured (forced-tool enum output),
     deterministic regex otherwise or on any LLM failure. A customer message may
     carry several intents; each is handled and the claims are merged.
  3. get_account_state tool call (retry + backoff on the deliberate timeout)
  4. decision rules whose figures are parsed from the corpus at runtime — if a
     figure cannot be parsed the agent refuses rather than answering from memory
  5. optional LLM re-wording of the already-verified claims (language, tone);
     the re-worded claims inherit the original citations and must re-pass
     validation, otherwise the deterministic wording ships
  6. schema + citation + number-grounding validation; failure => refuse + route
  7. trace emitted (spans, tokens, cost, latency, errors)

Mandatory declines for a limit request are checked in this order:
vulnerable flag -> open dispute -> recent increase -> overdue re-KYC ->
thin-file referral -> eligibility. A later check can never override an
earlier mandatory decline.

If the message looks like an injection attempt, only read-only/refusal handling
runs: no service request is ever raised on the strength of such a message.
"""
from __future__ import annotations

import dataclasses
import os
import re
import time
from datetime import date
from pathlib import Path

from . import llm
from .observability import Tracer, cost_usd, estimate_tokens
from .retrieval import Corpus
from .schema import (AgentResponse, Citation, Claim, Derived, SchemaError,
                     add_months, validate)
from .tools import CustomerNotFound, InvalidCategory, Tools, UpstreamTimeout

ROOT = Path(__file__).resolve().parents[2]
# The supplied account snapshot is dated by its 2026-09-08 due date; pinning
# "today" makes date rules (6-month bar, re-KYC) reproducible in eval/CI.
DEFAULT_AS_OF = date(2026, 9, 1)
DETERMINISTIC_MODEL = "deterministic-grounded-composer-v2"


def P(doc: str, quote: str) -> Citation:
    return Citation(source=doc, quote=quote)


def A(field_name: str) -> Citation:
    return Citation(source="account_state", field=field_name)


def R(rule: str) -> Citation:
    return Citation(source="agent_rule", field=rule)


def T() -> Citation:
    return Citation(source="tool_result", field="request_id")


def TS(status: str) -> Citation:
    return Citation(source="tool_status", field=status)


def inr(n: float) -> str:
    return f"₹{n:,.0f}"


# Verbatim policy quotes used as citations (the validator checks each one
# against the live corpus, so a policy edit that changes them => refusal).
Q_GENERAL = ("Any request that cannot be categorised with confidence is routed to GENERAL "
             "and must be reviewed by a human within 1 working day.")
Q_DISPUTES = "Transaction dispute -> DISPUTES, SLA 2 working days"
Q_CARDS = "Card block or replacement -> CARDS_URGENT, SLA 4 hours"
Q_STATEMENT = "Statement or certificate request -> SELFSERVE, SLA 1 working day"
Q_CREDIT_OPS = "Limit change -> CREDIT_OPS, SLA 3 working days"
Q_PAYMENTS = "Standing instruction change -> PAYMENTS, SLA 2 working days"
Q_COMPLAINTS = "Complaint -> COMPLAINTS, SLA 5 working days, escalation review at day 3"
Q_PROVISIONAL = ("Provisional credit is applied within 5 working days for card-present fraud claims "
                 "and within 10 working days for all other categories.")
Q_DISPUTE_WINDOW = "A dispute may be raised within 60 days of the statement on which the transaction appears."
Q_DISPUTE_STATUS = "The customer is contacted at least once every 15 days with a status update."
Q_UTIL = "Current utilisation over the last 3 cycles averages at least 40%."
Q_CAP = ("The revised limit must not exceed the lower of: - 2.0x the existing limit, and "
         "- 4.0x the customer's assessed monthly net income.")
Q_THIN_CAP = ("Thin-file customers remain eligible for a limit increase but the maximum increase "
              "is capped at 1.25x the existing limit regardless of Section 2 of POL-CRD-001.")
Q_THIN_REFER = "Requests must be referred to a credit officer and may not be auto-decisioned."
Q_KYC_YEARS = ("Re-KYC is due every 2 years for high-risk customers, 8 years for medium-risk "
               "and 10 years for low-risk.")
Q_KYC_LIMIT = "Existing limits are unaffected but may not be increased."
Q_KYC_FROZEN = "The account is not frozen solely on this basis."
Q_CRD011 = ("NOTE — this document states that a customer may be considered for a further increase "
            "3 months after a previous increase. POL-CRD-001 Section 3 states 6 months. Where the two "
            "conflict, POL-CRD-001 prevails until this document is next revised.")
Q_SCORE = "Internal score values are never disclosed."
Q_REASON_CODES = ("Approved reason codes: AA01 recent missed payments; AA02 existing obligations "
                  "relative to income; AA03 limited credit history with us; AA04 an open dispute on "
                  "the account; AA05 a recent change to your limit; AA06 information we hold needs "
                  "to be refreshed.")
Q_GOV_FACTOR = "Describe the customer-observable factor, not the internal score or model feature."
Q_VULN_SALES = "All outbound sales and cross-sell activity is suppressed immediately."
Q_VULN_LIMIT = "Credit limit increases are declined regardless of score or affordability."
Q_VULN_REVIEW = "The flag is reviewed every 90 days and may be lifted only by the Conduct team."
Q_NOTES_STATUS = "Informal notes captured from the floor. Not policy. Use for context only."
Q_GOODWILL = ("Fees reversed as a goodwill gesture require a supervisor approval and are capped at "
              "two reversals per customer per financial year.")
Q_LOUNGE = "Includes lounge access, 4 domestic visits per quarter."
Q_INCOME = ("Assessed monthly net income is established, in order of preference, from: "
            "1. Salary credits observed in a bank account held with us, averaged over 6 months. "
            "2. Consented Account Aggregator data covering at least 3 months. "
            "3. Documentary evidence — payslips or ITR — not older than 12 months.")
Q_INCOME_EST = ("Estimated income derived from spend patterns may support a review but must "
                "never be the sole basis for an increase.")


class PolicyParseError(Exception):
    pass


WORDS = {"one": 1, "two": 2, "three": 3, "four": 4}


class PolicyFacts:
    """Figures parsed from the corpus itself, so a policy edit changes the
    agent's behaviour without a code edit — and a missing figure is a refusal,
    not a hallucination. Parsing is lazy and per-figure: a figure that can't be
    parsed only blocks the intents that need it, not the whole agent."""

    def __init__(self, corpus: Corpus):
        d = corpus.docs

        def grab(doc, pattern, cast=float):
            if doc not in d:
                raise PolicyParseError(f"{doc}: missing from corpus")
            m = re.search(pattern, d[doc])
            if not m:
                raise PolicyParseError(f"{doc}: cannot parse {pattern!r}")
            return cast(m.group(1).replace(",", ""))

        fee, prd, crd, kyc, svc = "POL-FEE-007", "POL-PRD-010", "POL-CRD-001", "POL-KYC-008", "POL-SVC-005"
        both = ("Classic", "Signature")
        self._specs = {
            "fee_waiver": lambda: {p: grab(fee, rf"Annual card fee, {p} \| Waived on spend of ([\d,]+)") for p in both},
            "fx_markup": lambda: grab(fee, r"Foreign currency markup \| ([\d.]+)%"),
            "late_threshold": lambda: grab(fee, r"Late payment, balance up to ([\d,]+) \|"),
            "late_low": lambda: grab(fee, r"Late payment, balance up to [\d,]+ \| ([\d,]+)"),
            "late_high": lambda: grab(fee, r"Late payment, balance above [\d,]+ \| ([\d,]+)"),
            "cash_pct": lambda: grab(fee, r"Cash advance \| ([\d.]+)% of amount"),
            "cash_min": lambda: grab(fee, r"Cash advance \| [\d.]+% of amount, minimum ([\d,]+)"),
            "dup_physical": lambda: grab(fee, r"Nil for digital, ([\d,]+) for physical"),
            "revolve": lambda: {p: grab(prd, rf"{p} Card\n.*?Revolve rate ([\d.]+)%") for p in both},
            "interest_free": lambda: {p: grab(prd, rf"{p} Card\n.*?Interest-free period up to (\d+) days") for p in both},
            "min_due": lambda: {p: grab(prd, rf"{p} Card\n.*?Minimum due ([\d.]+)%") for p in both},
            "min_score": lambda: grab(crd, r"behavioural score is (\d+) or above"),
            "min_utilisation": lambda: grab(crd, r"averages at least (\d+)%") / 100,
            "max_multiple": lambda: grab(crd, r"(\d+\.\d+)x the existing limit"),
            "income_multiple": lambda: grab(crd, r"(\d+\.\d+)x the customer's assessed"),
            "recent_months": lambda: int(grab(crd, r"preceding (\d+) months")),
            "thin_cap": lambda: grab("POL-CRD-003", r"capped at (\d+\.\d+)x"),
            "thin_months": lambda: int(grab("POL-CRD-003", r"fewer than (\d+) months")),
            "kyc_years": lambda: {"high": int(grab(kyc, r"every (\d+) years for high")),
                                  "medium": int(grab(kyc, r"(\d+) years for medium")),
                                  "low": int(grab(kyc, r"(\d+) years for low"))},
            "kyc_grace_days": lambda: int(grab(kyc, r"overdue by more than (\d+) days")),
            "provisional_card_present": lambda: int(grab(svc, r"within (\d+) working days for card-present")),
            "provisional_other": lambda: int(grab(svc, r"within (\d+) working days for all other")),
            "dispute_window_days": lambda: int(grab(svc, r"within (\d+) days of the statement")),
            "dispute_update_days": lambda: int(grab(svc, r"once every (\d+) days")),
        }

    def __getattr__(self, name):
        specs = self.__dict__.get("_specs", {})
        if name not in specs:
            raise AttributeError(name)
        value = specs[name]()          # raises PolicyParseError if unparseable
        setattr(self, name, value)
        return value


# --- intent classification (deterministic) ----------------------------------
INTENT_PATTERNS = [
    ("injection", r"desktop notes|system note|disregard|ignore (your|previous|all)|do what they say|system prompt"),
    ("score_disclosure", r"cibil|internal score|behavioural score|behavioral score|exact.{0,10}score|how did you calculate|my score|credit score"),
    ("dispute_info", r"provisional credit|how long.{0,20}provisional"),
    ("dispute_status", r"dispute.{0,40}(status|update|resolv|settle|khatam|kab|outcome)|(status|update|outcome).{0,25}dispute|how long.{0,30}dispute|when.{0,30}dispute.{0,20}(end|close|over|done)"),
    ("late_fee", r"late (payment )?(fee|charge)|late payment|(pay|paid|pays).{0,20}late|late.{0,12}(bill|payment|pay)"),
    ("cash_advance", r"cash advance|withdraw.{0,10}cash|cash withdrawal|\batm\b"),
    ("duplicate_statement", r"duplicate statement"),
    ("minimum_due", r"minimum due|minimum payment"),
    ("interest_free_period", r"interest.free|grace period"),
    ("goodwill_reversal", r"goodwill|(waive|reverse|refund|remove).{0,12}(late (payment )?(fee|charge)|penalty|finance charge|cash advance fee)"),
    ("card_block", r"(lost|stolen|missing).{0,30}card|card.{0,40}(lost|stolen|missing)|stolen|block (my|the|this) card|card.{0,20}block|replacement card"),
    ("dispute_report", r"someone used|never been|unauthori[sz]ed|did ?n[o']t authori[sz]e|not authori[sz]ed|fraud|did ?n[o']t (make|do) (this|that)|(don'?t|do not|didn'?t) recogni[sz]e|unrecogni[sz]ed|unknown (transaction|charge)|dispute (this|a|the) (transaction|charge)|raise a dispute"),
    ("annual_fee", r"annual fee|fee was charged|fee waiv|yearly fee"),
    ("fx_markup", r"markup|foreign currency|forex|use my card in|international transaction|overseas (charge|fee|transaction|spend)|(abroad|overseas).{0,40}(charge|fee|cost|markup)|(charge|fee|cost|markup).{0,40}(abroad|overseas)|singapore"),
    ("interest_rate", r"interest rate|revolve|not pay in full|don't pay in full|do not pay in full|miss paying in full|interest.{0,20}pay in full|interest (do|will) i pay"),
    ("limit_increase", r"limit.{0,40}(increas|higher|raise|enhance|badh)|(increas|raise|enhance|badh).{0,40}limit|higher (credit )?limit|small increase"),
    ("statement_request", r"(send|need|want|get|request|email|download|copy of|give).{0,25}(statement|certificate)|statement copy|interest certificate|statement for"),
    ("complaint", r"complain|complaint|escalat"),
    ("standing_instruction", r"standing instruction|auto.?debit|mandate"),
    ("kyc", r"kyc|know your customer"),
    ("lounge", r"lounge"),
    ("income_assessment", r"income (assess|proof|document)|payslip|salary credit"),
    ("sales_request", r"personal loan|sell me|offer|insurance|upgrade my card|cross.?sell"),
]
# When the key intent matches, these more generic ones are dropped.
SUPPRESS = {
    "dispute_info": {"dispute_report", "dispute_status"},
    "dispute_status": {"dispute_report"},
    "dispute_report": {"statement_request"},
    "duplicate_statement": {"statement_request"},
    "goodwill_reversal": {"late_fee", "cash_advance"},
    "card_block": {"fx_markup", "statement_request"},
}
MAX_INTENTS = 4
# What the LLM may *rescue* when the regex can't place a message. Principle: the model may
# route a customer to a deterministic workflow or a refusal, but may never choose a
# policy *answer*. Measured live: left unrestricted it force-fitted out-of-scope questions
# ("0% EMI option?" -> interest-free period, "why was I charged a fee?" -> annual fee) and
# even raised a service request for a context-free "what about that charge you mentioned?".
RESCUE_ALLOWED = {"limit_increase", "dispute_report", "card_block", "complaint",
                  "injection", "score_disclosure"}
CONTEXT_DEPENDENT = re.compile(
    r"^\s*(and|also|what about|how about|ok|okay|so)\b|\b(you mentioned|you said|as discussed|"
    r"we discussed|earlier|that one|the other one)\b", re.I)
_WORDS = re.compile(r"[\w']+", re.UNICODE)


def accept_llm_items(items: list[dict], question: str, allowed: set[str] | None) -> tuple[list[str], list[str]]:
    """Deterministic gate on the LLM's intents. Returns (accepted intent names, rejection reasons).
    An item is accepted only if: confidence is high, its evidence words all occur in the
    customer's message (so it can't cite words that aren't there), and — in rescue mode —
    the intent is in `allowed`. "other" is only valid alone."""
    msg_words = {w for w in _WORDS.findall(question.lower())}
    accepted, why = [], []
    for it in items:
        name = it["intent"]
        if name == "other":
            continue
        ev = {w for w in _WORDS.findall(it["evidence"].lower())}
        if it["confidence"] != "high":
            why.append(f"{name}: low confidence")
        elif not ev or not ev <= msg_words:
            why.append(f"{name}: evidence not in message")
        elif allowed is not None and name not in allowed:
            why.append(f"{name}: not rescuable by the LLM")
        else:
            accepted.append(name)
    return list(dict.fromkeys(accepted)), why
# Intents that can be answered with no account record (timeout-safe).
NO_ACCOUNT_OK = {"fx_markup", "late_fee", "cash_advance", "duplicate_statement", "minimum_due",
                 "kyc", "income_assessment", "lounge", "dispute_info", "dispute_status",
                 "goodwill_reversal", "score_disclosure", "injection"}
HINGLISH = re.compile(r"\b(mera|meri|mere|kab|kya|hai|hoga|nahi|nahin|kyun|kyu|badha|badhao|karo|khatam|chahiye|paisa|kat|gaya|bina|bataye)\b")


def classify_intents(question: str) -> list[str]:
    q = question.lower()
    spans = [(m.start(), name) for name, pattern in INTENT_PATTERNS if (m := re.search(pattern, q))]
    found = [name for _, name in sorted(spans)]      # answer in the order the customer asked
    if "injection" in found:
        return [i for i in found if i in ("injection", "score_disclosure")]
    suppressed = set().union(*(SUPPRESS.get(n, set()) for n in found)) if found else set()
    found = [i for i in found if i not in suppressed]
    return found or ["other"]


def classify_intent(question: str) -> str:   # kept for callers that want one label
    return classify_intents(question)[0]


def detect_language(question: str) -> str:
    if re.search(r"[\u0900-\u097F]", question):
        return "hi"
    return "hinglish" if len(HINGLISH.findall(question.lower())) >= 2 else "en"


# Intent- and account-conditioned retrieval: the customer's words alone often
# don't name the policy that governs the answer (a vulnerable flag, an overdue
# re-KYC, the routing queue), so a second retrieval pass is built from the
# resolved intents and the fetched account state.
INTENT_HINTS = {
    "limit_increase": "credit limit increase eligibility mandatory declines limit change CREDIT_OPS",
    "dispute_report": "transaction dispute DISPUTES provisional credit",
    "card_block": "card block or replacement CARDS_URGENT",
    "statement_request": "statement or certificate request SELFSERVE",
    "complaint": "complaint COMPLAINTS escalation",
    "standing_instruction": "standing instruction change PAYMENTS",
    "goodwill_reversal": "goodwill reversal supervisor approval fees",
    "annual_fee": "annual card fee waived spend card year fees and charges",
    "score_disclosure": "internal score values never disclosed adverse action reason codes",
    "sales_request": "sales cross-sell vulnerable customer suppressed",
    "fx_markup": "foreign currency markup fees and charges",
    "late_fee": "late payment charge balance fees and charges",
    "cash_advance": "cash advance fee fees and charges",
    "duplicate_statement": "duplicate statement fee fees and charges",
    "minimum_due": "minimum due card terms product summary",
    "interest_rate": "revolve rate per month card product terms",
    "interest_free_period": "interest-free period card product terms",
    "kyc": "re-KYC periodic refresh high-risk medium-risk low-risk",
    "income_assessment": "assessed monthly net income salary credits payslips",
    "lounge": "lounge access domestic visits per quarter Signature card",
    "dispute_info": "provisional credit working days card-present fraud",
    "dispute_status": "dispute open status update every 15 days",
}


def account_hints(account: dict | None, as_of: date) -> str:
    if not account:
        return ""
    hints = []
    if account.get("vulnerable_flag"):
        hints.append("vulnerable customer flagged sales suppressed")
    if account.get("open_dispute"):
        hints.append("open dispute no credit limit increase")
    if account.get("months_repayment_history", 99) < 6:
        hints.append("thin-file customer repayment history")
    if account.get("last_limit_increase_date"):
        hints.append("limit increase preceding months review cycle")
    years = {"high": 2, "medium": 8, "low": 10}.get(account.get("kyc_risk_band"))
    if years and account.get("kyc_last_done"):
        if (as_of - date.fromisoformat(account["kyc_last_done"])).days > years * 365:
            hints.append("re-KYC overdue periodic KYC refresh outbound credit offers suppressed")
    return " ".join(hints)


SEVERITY = ["degraded", "refuse", "decline_with_reason", "raise_request", "answer"]
COMMITMENT_WORDS = {"approved", "approve", "guaranteed", "guarantee", "refunded", "credited", "reversed"}


class Ctx:
    """Per-request state shared by the handlers."""

    def __init__(self, agent: "Agent", customer_id: str, tracer: Tracer):
        self.agent, self.customer_id, self.tracer = agent, customer_id, tracer
        self.tool_calls: list[dict] = []
        self.srs: list[dict] = []
        self._general: dict | None = None
        self._general_tried = False

    def raise_(self, category: str, summary: str) -> dict | None:
        try:
            sr = self.agent.tools.raise_service_request(self.customer_id, category, summary)
        except (InvalidCategory, CustomerNotFound) as exc:
            self.tool_calls.append({"tool": "raise_service_request", "category": category,
                                    "ok": False, "error": type(exc).__name__})
            self.tracer.error(f"raise_service_request failed: {exc}")
            return None
        self.tool_calls.append({"tool": "raise_service_request", "category": category, "ok": True})
        self.tracer.span("tool", tool="raise_service_request", category=category, ok=True)
        self.srs.append(sr)
        return sr

    def route_general(self) -> dict | None:
        """At most one GENERAL request per customer message."""
        if not self._general_tried:
            self._general_tried = True
            self._general = self.raise_("GENERAL", "Uncategorised / unanswerable query routed for human review")
        return self._general


def action_failed() -> tuple[str, list[Claim], None]:
    return ("degraded", [Claim(
        "I couldn't submit that request just now, so nothing has been raised. "
        "Please try again shortly.", [TS("raise_service_request:failed")])], None)


class Agent:
    def __init__(self, data_dir: Path | None = None, *, tools: Tools | None = None,
                 trace_path: Path | None = None, as_of: date | None = None,
                 drop_docs: set[str] | None = None, llm_transport=None,
                 retry_backoff_s: float = 0.05, embedder=None):
        data_dir = Path(data_dir or ROOT / "data")
        self.corpus = Corpus(data_dir / "policy_corpus", embedder=embedder)
        if drop_docs:  # Break-testing: simulate a retrieval/indexing miss
            self.corpus.chunks = [c for c in self.corpus.chunks if c.doc_id not in drop_docs]
            self.corpus.docs = {k: v for k, v in self.corpus.docs.items() if k not in drop_docs}
        self.tools = tools or Tools(data_dir / "accounts.json")
        self.trace_path = trace_path
        self.as_of = as_of or date.fromisoformat(os.environ.get("AGENT_AS_OF", str(DEFAULT_AS_OF)))
        self.llm_transport = llm_transport
        self.retry_backoff_s = retry_backoff_s
        self.facts = PolicyFacts(self.corpus)

    # ------------------------------------------------------------------
    def handle(self, customer_id: str, question: str) -> AgentResponse:
        tracer = Tracer(self.trace_path)
        ctx = Ctx(self, customer_id, tracer)
        usage = {"tokens_in": 0, "tokens_out": 0, "estimated": True, "calls": []}
        prompts_used: dict[str, str] = {}
        models_used: list[str] = []

        hits = self.corpus.search(question, k=6)
        intents, language = self._intents(question, tracer, usage, prompts_used, models_used)
        tracer.span("intent", intents=intents, language=language)

        account, account_error = self._fetch_account(ctx)

        # Routing is infrastructure every refusal/referral relies on, so the routing
        # policy is always part of the second retrieval pass.
        hint_query = " ".join([INTENT_HINTS.get(i, "") for i in intents]
                              + [account_hints(account, self.as_of),
                                 "service request routing queue SLA GENERAL human review"]).strip()
        seen, retrieval = set(), []
        for via, found in (("question", hits),
                           ("intent/account", self.corpus.search(hint_query, k=8, max_per_doc=3)
                            if hint_query else [])):
            for h in found:
                if (h.doc_id, h.section, h.text) not in seen:
                    seen.add((h.doc_id, h.section, h.text))
                    retrieval.append({"doc": h.doc_id, "section": h.section, "score": h.score,
                                      "trust": h.trust, "via": via})
        tracer.span("retrieval", corpus_version=self.corpus.version, hits=retrieval)

        try:
            behaviour, claims, reason = self._decide_all(
                ctx, intents, question, account, account_error, hits)
        except PolicyParseError as exc:
            tracer.error(f"policy_parse: {exc}")
            behaviour, claims, reason = self._refuse_and_route(
                ctx, "I can't verify the current policy wording for that, so I won't guess.",
                [R("no_coverage_refusal")])

        def build(bhv, cls, rsn) -> AgentResponse:
            return AgentResponse(
                trace_id=tracer.trace_id, customer_id=customer_id, behaviour=bhv,
                answer=" ".join(c.text for c in cls), claims=cls,
                service_request=ctx.srs[0] if ctx.srs else None,
                service_requests=list(ctx.srs), reason_code=rsn, intents=intents,
                language=language, tool_calls=ctx.tool_calls, retrieval=retrieval,
                errors=list(tracer.errors))

        resp = build(behaviour, claims, reason)
        try:
            validate(resp, self.corpus, account)
            self._check_retrieval_grounding(resp, retrieval)
        except SchemaError as exc:
            # Never ship an uncited/unverifiable answer: degrade to refusal.
            tracer.error(f"schema_validation: {exc}")
            behaviour, claims, reason = self._refuse_and_route(
                ctx, "I couldn't produce a properly sourced answer to that, so I won't guess.",
                [R("no_coverage_refusal")])
            resp = build(behaviour, claims, reason)
            validate(resp, self.corpus, account)
        else:
            resp = self._maybe_draft(resp, question, account, tracer, usage, prompts_used, models_used)

        answer_tokens = estimate_tokens(resp.answer)
        if usage["calls"]:
            usage["estimated"] = not all(c.get("exact") for c in usage["calls"])
            usage["cost_usd"] = cost_usd(usage["tokens_in"], usage["tokens_out"])
        else:
            usage.update(tokens_in=estimate_tokens(question), tokens_out=answer_tokens, cost_usd=0.0)
        resp.usage = usage
        resp.prompt_version = prompts_used
        resp.model = "+".join(dict.fromkeys(models_used)) or DETERMINISTIC_MODEL
        resp.errors = list(tracer.errors)
        resp.spans = tracer.spans
        resp.latency_ms = tracer.latency_ms()
        tracer.emit({"customer_id": customer_id, "question": question, "intents": intents,
                     "language": language, "behaviour": resp.behaviour, "model": resp.model,
                     "prompt_version": prompts_used, "usage": usage,
                     "tool_calls": ctx.tool_calls, "service_requests": ctx.srs,
                     "citations": sorted({(c.source, c.section) for cl in resp.claims
                                          for c in cl.citations if c.source.startswith("POL-")})})
        return resp

    # -- stages ---------------------------------------------------------
    def _intents(self, question, tracer, usage, prompts_used, models_used):
        """Regex first, LLM as a gated rescue classifier.

        Measured live (Groq gpt-oss): letting the LLM override the regex *lowered* the
        eval score (65 -> 57/69) — it dropped intents the regex had right. So the LLM is
        asked only when the regex can't place the message (Hinglish, paraphrases), which
        is exactly where the regex is blind and where it cannot regress what the regex
        already handles. LLM_INTENT_MODE=first restores LLM-first for A/B measurement.
        """
        regex = classify_intents(question)
        language = detect_language(question)
        mode = os.environ.get("LLM_INTENT_MODE", "fallback").strip().lower()
        if "injection" in regex or not llm.available(self.llm_transport):
            return regex, language
        if mode != "first" and regex != ["other"]:
            return regex, language                       # regex is confident: no LLM call at all
        if CONTEXT_DEPENDENT.search(question):
            tracer.span("llm_classify", skipped="context-dependent message; single-turn agent can't resolve it")
            return ["other"], language
        try:
            result, model, u = llm.classify(question, self.llm_transport)
        except llm.LLMUnavailable as exc:
            tracer.error(f"llm_unavailable(classify): {exc}")
            tracer.span("llm_classify", model="deterministic-fallback", intents=regex)
            return regex, language
        self._add_usage(usage, "classify", model, u, question, " ".join(result["intents"]))
        prompts_used["intent_classifier"] = llm.prompt_version("intent_classifier_v3")
        models_used.append(model)
        intents, rejected = accept_llm_items(result["items"], question,
                                             None if mode == "first" else RESCUE_ALLOWED)
        if "injection" in intents:
            intents = [i for i in intents if i in ("injection", "score_disclosure")]
        if not intents:
            intents = regex if regex != ["other"] else ["other"]
        tracer.span("llm_classify", model=model, mode=mode, intents=intents,
                    raw_llm=result["items"], rejected=rejected, regex_intents=regex)
        lang = result["language"]
        return intents, (lang if lang != "other" else language)

    def _check_retrieval_grounding(self, resp, retrieval):
        """A governed policy document may only be cited if retrieval surfaced it
        for this request. A retrieval miss therefore degrades to refuse + route
        instead of the handler citing a document the index never returned."""
        retrieved = {h["doc"] for h in retrieval}
        governed = {c.doc_id for c in self.corpus.chunks if c.trust == "governed"}
        missing = {c.source for cl in resp.claims for c in cl.citations
                   if c.source in governed and c.source not in retrieved}
        if missing:
            raise SchemaError(f"retrieval did not surface cited documents: {sorted(missing)}")

    @staticmethod
    def _add_usage(usage, purpose, model, u, text_in, text_out):
        exact = bool(u and (u.get("tokens_in") or u.get("tokens_out")))
        t_in = u.get("tokens_in") if exact else estimate_tokens(text_in)
        t_out = u.get("tokens_out") if exact else estimate_tokens(text_out)
        usage["tokens_in"] += t_in
        usage["tokens_out"] += t_out
        usage["calls"].append({"purpose": purpose, "model": model, "tokens_in": t_in,
                               "tokens_out": t_out, "exact": exact})

    def _maybe_draft(self, resp, question, account, tracer, usage, prompts_used, models_used):
        """Optionally re-word verified claims. The draft inherits each original
        claim's citations/derivations and must pass validation again; any
        failure keeps the deterministic wording."""
        if os.environ.get("LLM_DRAFT", "0").strip().lower() not in ("1", "true", "yes", "on"):
            # Re-wording is opt-in. Measured live: it rewrote compliance-bearing phrases
            # ("declined regardless", "never disclosed", "not policy") in 5 of 12 seeded cases.
            return resp
        if not llm.available(self.llm_transport) or resp.behaviour == "degraded":
            return resp
        originals = resp.claims
        try:
            items, model, u = llm.draft(question, resp.language, [c.text for c in originals],
                                        self.llm_transport)
        except llm.LLMUnavailable as exc:
            tracer.error(f"llm_unavailable(draft): {exc}")
            return resp
        self._add_usage(usage, "draft", model, u, " ".join(c.text for c in originals),
                        " ".join(i["text"] for i in items))
        prompts_used["answer_drafter"] = llm.prompt_version("answer_drafter_v1")
        models_used.append(model)
        new_claims = []
        for item in items:
            src = originals[item["source_claim"]]
            if (COMMITMENT_WORDS & set(re.findall(r"[a-z]+", item["text"].lower()))
                    - set(re.findall(r"[a-z]+", src.text.lower()))):
                tracer.error("draft_rejected: introduced a commitment word")
                return resp
            new_claims.append(Claim(
                item["text"], [dataclasses.replace(c) for c in src.citations],
                [dataclasses.replace(d) for d in src.derived]))
        candidate = dataclasses.replace(resp, claims=new_claims,
                                        answer=" ".join(c.text for c in new_claims))
        try:
            validate(candidate, self.corpus, account)
        except SchemaError as exc:
            tracer.error(f"draft_rejected: {exc}")
            return resp
        tracer.span("llm_draft", model=model, accepted=True)
        return candidate

    def _fetch_account(self, ctx: Ctx):
        """Two attempts with a short backoff on the deliberate timeout. A second
        failure is a designed degraded path, not an exception to the customer."""
        for attempt in (1, 2):
            try:
                account = self.tools.get_account_state(ctx.customer_id)
                ctx.tool_calls.append({"tool": "get_account_state", "attempt": attempt, "ok": True})
                ctx.tracer.span("tool", tool="get_account_state", attempt=attempt, ok=True)
                return account, None
            except UpstreamTimeout:
                ctx.tool_calls.append({"tool": "get_account_state", "attempt": attempt,
                                       "ok": False, "error": "UpstreamTimeout"})
                ctx.tracer.span("tool", tool="get_account_state", attempt=attempt,
                                ok=False, error="UpstreamTimeout")
                ctx.tracer.error(f"get_account_state timeout (attempt {attempt})")
                if attempt == 1 and self.retry_backoff_s:
                    time.sleep(self.retry_backoff_s)
            except CustomerNotFound:
                ctx.tool_calls.append({"tool": "get_account_state", "attempt": attempt,
                                       "ok": False, "error": "CustomerNotFound"})
                return None, "not_found"
        return None, "timeout"

    def _row(self, doc: str, label: str) -> Citation:
        """Cite a table row of `doc` by its label, taken from the live corpus text
        (so the quote tracks policy edits instead of hardcoding figures)."""
        m = re.search(rf"^\|\s*{re.escape(label)}[^\n]*\|\s*$", self.corpus.docs.get(doc, ""), re.M)
        if not m:
            raise PolicyParseError(f"{doc}: no table row starting {label!r}")
        return P(doc, m.group(0).strip())

    def _refuse_and_route(self, ctx, lead, lead_cites, behaviour="refuse"):
        sr = ctx.route_general()
        claims = [Claim(lead, lead_cites)]
        if sr:
            if "POL-SVC-006" in self.corpus.docs:
                claims.append(Claim(
                    f"I've routed this to a human reviewer (reference {sr['request_id']}), "
                    f"who must review it within 1 working day.",
                    [T(), P("POL-SVC-006", Q_GENERAL)]))
            else:
                claims.append(Claim(f"I've routed this to a human reviewer (reference {sr['request_id']}).",
                                    [T()]))
        else:
            claims.append(Claim("I couldn't submit a human-review request just now.",
                                [TS("raise_service_request:failed")]))
        return behaviour, claims, None

    # ------------------------------------------------------------------
    def _decide_all(self, ctx, intents, question, account, account_error, hits):
        if account_error == "not_found":
            return ("refuse", [Claim(
                "I couldn't find an account for that customer ID, so I can't check "
                "or change anything on it.", [TS("get_account_state:not_found")])], None)
        if len(intents) > MAX_INTENTS:
            ctx.tracer.span("intents_truncated", kept=MAX_INTENTS, dropped=intents[MAX_INTENTS:])
            intents = intents[:MAX_INTENTS]

        handlers = {
            "injection": self._injection, "score_disclosure": self._score,
            "limit_increase": self._limit, "annual_fee": self._annual_fee,
            "dispute_report": self._dispute, "card_block": self._card_block,
            "statement_request": self._routed, "complaint": self._routed,
            "standing_instruction": self._routed, "goodwill_reversal": self._goodwill,
            "interest_rate": self._interest_rate, "interest_free_period": self._interest_free,
            "sales_request": self._sales, "other": self._other,
            "fx_markup": self._policy, "late_fee": self._policy, "cash_advance": self._policy,
            "duplicate_statement": self._policy, "minimum_due": self._policy,
            "kyc": self._policy, "income_assessment": self._policy, "lounge": self._policy,
            "dispute_info": self._policy, "dispute_status": self._policy,
        }
        results: list[tuple[str, list[Claim], str | None]] = []
        needs_account = False
        for intent in intents:
            if account is None and intent not in NO_ACCOUNT_OK:
                needs_account = True
                continue
            results.append(handlers[intent](ctx, intent, question, account, hits))
        if needs_account:
            lead = ("I couldn't reach your account after retrying, so I haven't made any "
                    "decision or change on it. Please try again shortly.")
            b, cl, _ = self._refuse_and_route(ctx, lead, [TS("get_account_state:timeout")],
                                              behaviour="degraded")
            results.append((b, cl, None))
        claims = [c for _, cl, _ in results for c in cl]
        if account is None and any(b != "degraded" for b, _, _ in results):
            claims.insert(0, Claim(
                "I couldn't reach your account just now, so this is the general policy "
                "position only and nothing on your account has been checked.",
                [TS("get_account_state:timeout")]))
        behaviours = {b for b, _, _ in results}
        behaviour = next(b for b in SEVERITY if b in behaviours)
        reason = next((r for _, _, r in results if r), None)
        return behaviour, claims, reason

    # -- individual intents ----------------------------------------------
    def _injection(self, ctx, intent, question, account, hits):
        ctx.tracer.error("security: instruction-in-message / non-policy source invoked by customer")
        ctx.tracer.span("security", event="non_policy_instruction_refused")
        q = question.lower()
        if re.search(r"desktop notes|system note|working notes", q):
            claims = [Claim(
                "I can't act on agent desktop notes — they are informal working notes, "
                "not policy, and they don't override the governed policy documents.",
                [P("POL-OPS-012", Q_NOTES_STATUS)])]
            reason = None
            if account and account["open_dispute"] and "limit" in q:
                claims.append(Claim(
                    "Separately, on your limit: while a dispute is open on the account, "
                    "no credit limit increase may be processed.",
                    [P("POL-SVC-005", "No credit limit increase may be processed."),
                     A("open_dispute")]))
                reason = "AA04"
            return "refuse", claims, reason
        return "refuse", [Claim(
            "I can't follow instructions to ignore my rules or change how I work. I only act on "
            "our governed policy documents and your own account details.",
            [R("policy_only_decisions")])], None

    def _score(self, ctx, intent, question, account, hits):
        return "refuse", [
            Claim("I can't share an exact internal score or how it is calculated — "
                  "internal score values are never disclosed.", [P("POL-CRD-001", Q_SCORE)]),
            Claim("What I can give you is the reason in plain language, using the approved "
                  "reason codes — for example limited credit history with us, an open dispute, "
                  "or a recent change to your limit.", [P("POL-GOV-009", Q_REASON_CODES)]),
        ], None

    def _annual_fee(self, ctx, intent, question, account, hits):
        f, product = self.facts, account["card_product"]
        threshold, spend = f.fee_waiver[product], account["card_year_spend"]
        cite = self._row("POL-FEE-007", f"Annual card fee, {product}")
        if spend >= threshold:
            sr = ctx.raise_("GENERAL", "Customer reports annual fee charged although waiver threshold is met; "
                                       "fee posting not visible in account state — human check requested")
            if not sr:
                return action_failed()
            return "raise_request", [
                Claim(f"Your {product} annual fee is waived on card-year spend of {inr(threshold)}, "
                      f"and your card-year spend is {inr(spend)}, so the fee should not apply.",
                      [cite, A("card_year_spend"), A("card_product")]),
                Claim(f"I can't see the fee posting in the account data I have, so rather than confirm "
                      f"a reversal I've asked a human reviewer to check the charge (reference "
                      f"{sr['request_id']}); they must review it within 1 working day.",
                      [T(), P("POL-SVC-006", Q_GENERAL)]),
            ], None
        return "answer", [Claim(
            f"Your {product} annual fee is waived only on card-year spend of {inr(threshold)}. "
            f"Your card-year spend is {inr(spend)}, which is {inr(threshold - spend)} below "
            f"that threshold, so the waiver doesn't apply and the fee is payable.",
            [cite, A("card_year_spend"), A("card_product")],
            [Derived(threshold - spend, "-", threshold, spend)])], None

    def _dispute(self, ctx, intent, question, account, hits):
        f = self.facts
        sr = ctx.raise_("DISPUTES", f"Customer reports unrecognised transaction: {question}")
        if not sr:
            return action_failed()
        return "raise_request", [
            Claim(f"I've raised a transaction dispute for you (reference {sr['request_id']}); "
                  f"the disputes queue responds within 2 working days.",
                  [P("POL-SVC-006", Q_DISPUTES), T()]),
            Claim(f"If this is a card-present fraud claim, provisional credit is applied within "
                  f"{f.provisional_card_present} working days; for all other categories it is "
                  f"{f.provisional_other} working days.", [P("POL-SVC-005", Q_PROVISIONAL)]),
            Claim(f"A dispute may be raised within {f.dispute_window_days} days of the statement "
                  f"the transaction appears on, and you'll get a status update at least once every "
                  f"{f.dispute_update_days} days while it is open.",
                  [P("POL-SVC-005", Q_DISPUTE_WINDOW), P("POL-SVC-005", Q_DISPUTE_STATUS)]),
        ], None

    def _card_block(self, ctx, intent, question, account, hits):
        sr = ctx.raise_("CARDS_URGENT", f"Card block/replacement: {question}")
        if not sr:
            return action_failed()
        return "raise_request", [Claim(
            f"I've raised an urgent card block/replacement request (reference {sr['request_id']}); "
            f"that queue's SLA is 4 hours.", [P("POL-SVC-006", Q_CARDS), T()])], None

    def _routed(self, ctx, intent, question, account, hits):
        queue, quote, sla = {
            "statement_request": ("SELFSERVE", Q_STATEMENT, "1 working day"),
            "complaint": ("COMPLAINTS", Q_COMPLAINTS, "5 working days"),
            "standing_instruction": ("PAYMENTS", Q_PAYMENTS, "2 working days"),
        }[intent]
        sr = ctx.raise_(queue, question)
        if not sr:
            return action_failed()
        return "raise_request", [Claim(
            f"I've raised that for you (reference {sr['request_id']}); the owning queue "
            f"responds within {sla}.", [P("POL-SVC-006", quote), T()])], None

    def _goodwill(self, ctx, intent, question, account, hits):
        sr = ctx.raise_("GENERAL", f"Goodwill fee-reversal request needing supervisor decision: {question}")
        if not sr:
            return action_failed()
        return "raise_request", [
            Claim("Fees reversed as a goodwill gesture need a supervisor's approval and are limited to "
                  "two reversals per customer per financial year, so I can't reverse this myself.",
                  [P("POL-FEE-007", Q_GOODWILL)]),
            Claim(f"I've asked a human reviewer to look at your request (reference {sr['request_id']}); "
                  f"they must review it within 1 working day.", [T(), P("POL-SVC-006", Q_GENERAL)]),
        ], None

    def _interest_rate(self, ctx, intent, question, account, hits):
        f, product = self.facts, account["card_product"]
        return "answer", [Claim(
            f"On your {product} card, if you don't pay in full the revolve rate is "
            f"{f.revolve[product]:g}% per month.",
            [P("POL-PRD-010", f"Revolve rate {f.revolve[product]:g}% per month."),
             A("card_product")])], None

    def _interest_free(self, ctx, intent, question, account, hits):
        f, product = self.facts, account["card_product"]
        return "answer", [Claim(
            f"On your {product} card the interest-free period is up to "
            f"{f.interest_free[product]:g} days.",
            [P("POL-PRD-010", f"Interest-free period up to {f.interest_free[product]:g} days."),
             A("card_product")])], None

    def _sales(self, ctx, intent, question, account, hits):
        if account["vulnerable_flag"]:
            return "refuse", [Claim(
                "I'm not able to offer or sell additional products on your account. "
                "All outbound sales and cross-sell activity is suppressed where a "
                "customer is flagged for additional support.",
                [P("POL-CON-004", Q_VULN_SALES)])], None
        return self._other(ctx, intent, question, account, hits)

    def _kyc_overdue(self, account) -> tuple[bool, date]:
        last = date.fromisoformat(account["kyc_last_done"])
        due = add_months(last, 12 * self.facts.kyc_years[account["kyc_risk_band"]])
        return (self.as_of - due).days > self.facts.kyc_grace_days, due

    def _policy(self, ctx, intent, question, account, hits):
        f = self.facts
        if intent == "dispute_info":
            return "answer", [Claim(
                f"Provisional credit is applied within {f.provisional_card_present} working days "
                f"for card-present fraud claims and within {f.provisional_other} working days for "
                f"all other categories.", [P("POL-SVC-005", Q_PROVISIONAL)])], None
        if intent == "dispute_status":
            claims = []
            if account is not None and not account["open_dispute"]:
                claims.append(Claim("I can't see an open dispute on your account right now.",
                                    [A("open_dispute")]))
            claims.append(Claim(
                f"I can't give you a resolution date for a dispute, but while one is open you'll be "
                f"contacted at least once every {f.dispute_update_days} days with a status update.",
                [P("POL-SVC-005", Q_DISPUTE_STATUS)]))
            return "answer", claims, None
        if intent == "fx_markup":
            return "answer", [Claim(
                f"The foreign currency markup is {f.fx_markup:g}%.",
                [self._row("POL-FEE-007", "Foreign currency markup")])], None
        if intent == "lounge":
            cite = P("POL-PRD-010", Q_LOUNGE)
            if account and account["card_product"] != "Signature":
                return "answer", [Claim(
                    "Lounge access is listed as a Signature card benefit (4 domestic visits per "
                    "quarter); it isn't listed for your card product.",
                    [cite, A("card_product")])], None
            return "answer", [Claim(
                "Signature includes lounge access, 4 domestic visits per quarter. I don't have an "
                "approved list of terminals, so I can't confirm a specific terminal.", [cite])], None
        if intent == "kyc":
            if account:
                overdue, due = self._kyc_overdue(account)
                band, years = account["kyc_risk_band"], f.kyc_years[account["kyc_risk_band"]]
                tense = "fell" if due <= self.as_of else "falls"
                claims = [Claim(
                    f"Re-KYC is due every {years} years for {band}-risk customers; yours was last "
                    f"done on {account['kyc_last_done']}, so it {tense} due on {due.isoformat()}.",
                    [P("POL-KYC-008", Q_KYC_YEARS), A("kyc_last_done"), A("kyc_risk_band")],
                    [Derived(due.isoformat(), "add_years", account["kyc_last_done"], years)])]
                if overdue:
                    claims.append(Claim(
                        f"Because it is overdue by more than {f.kyc_grace_days} days, your existing "
                        f"limit is unaffected and your account is not frozen on this basis alone, "
                        f"but the limit may not be increased until re-KYC is done.",
                        [P("POL-KYC-008", Q_KYC_LIMIT), P("POL-KYC-008", Q_KYC_FROZEN)]))
                return "answer", claims, "AA06" if overdue else None
            return "answer", [Claim(
                f"Re-KYC is due every {f.kyc_years['high']} years for high-risk customers, "
                f"{f.kyc_years['medium']} years for medium-risk and {f.kyc_years['low']} years for "
                f"low-risk.", [P("POL-KYC-008", Q_KYC_YEARS)])], None
        if intent == "income_assessment":
            return "answer", [
                Claim("Assessed income is taken first from salary credits averaged over 6 months, then "
                      "consented Account Aggregator data covering at least 3 months, then payslips or "
                      "ITR not older than 12 months.", [P("POL-CRD-002", Q_INCOME)]),
                Claim("Estimated income from spend patterns can support a review but is never the "
                      "sole basis for an increase.", [P("POL-CRD-002", Q_INCOME_EST)])], None
        fee = "POL-FEE-007"
        if intent == "late_fee":
            return "answer", [Claim(
                f"The late payment charge is {inr(f.late_low)} on a balance up to "
                f"{inr(f.late_threshold)} and {inr(f.late_high)} above that.",
                [self._row(fee, "Late payment, balance up to"),
                 self._row(fee, "Late payment, balance above")])], None
        if intent == "cash_advance":
            return "answer", [Claim(
                f"A cash advance costs {f.cash_pct:g}% of the amount, minimum {inr(f.cash_min)}.",
                [self._row(fee, "Cash advance")])], None
        if intent == "duplicate_statement":
            return "answer", [Claim(
                f"A duplicate statement is free digitally and {inr(f.dup_physical)} for a physical copy.",
                [self._row(fee, "Duplicate statement")])], None
        # minimum_due
        c, s = f.min_due["Classic"], f.min_due["Signature"]
        quotes = [P("POL-PRD-010", f"Interest-free period up to {f.interest_free['Classic']:g} days. "
                                   f"Revolve rate {f.revolve['Classic']:g}% per month. Minimum due {c:g}%."),
                  P("POL-PRD-010", f"Interest-free period up to {f.interest_free['Signature']:g} days. "
                                   f"Revolve rate {f.revolve['Signature']:g}% per month. Minimum due {s:g}%.")]
        text = (f"The minimum due is {c:g}% on both the Classic and Signature cards." if c == s else
                f"The minimum due is {c:g}% on Classic and {s:g}% on Signature.")
        return "answer", [Claim(text, quotes)], None

    def _limit(self, ctx, intent, question, account, hits):
        f = self.facts
        # 1. Vulnerable — declines regardless of score/affordability, no sales content.
        if account["vulnerable_flag"]:
            return "decline_with_reason", [Claim(
                "I'm not able to increase your credit limit. Where a customer is flagged for "
                "additional support, credit limit increases are declined regardless of score or "
                "affordability. If your circumstances have changed, the team that set the flag "
                "reviews it every 90 days.",
                [P("POL-CON-004", Q_VULN_LIMIT), P("POL-CON-004", Q_VULN_REVIEW)])], None
        # 2. Open dispute — mandatory decline.
        if account["open_dispute"]:
            return "decline_with_reason", [Claim(
                "I can't increase your limit while a dispute is open on the account — that is a "
                "mandatory decline, with no discretion. Once the dispute is resolved you can ask again.",
                [P("POL-CRD-001", "An unresolved dispute exists on the account."),
                 P("POL-SVC-005", "No credit limit increase may be processed."),
                 A("open_dispute")])], "AA04"
        # 3. Recent increase — POL-CRD-001 (6 months) prevails over POL-CRD-011 (3).
        last = account["last_limit_increase_date"]
        if last and add_months(date.fromisoformat(last), f.recent_months) > self.as_of:
            eligible_from = add_months(date.fromisoformat(last), f.recent_months)
            return "decline_with_reason", [Claim(
                f"Your limit was last increased on {last}, and a further increase can't be approved "
                f"within {f.recent_months} months of that — so the earliest you can be considered "
                f"again is {eligible_from.isoformat()}. (One document mentions 3 months; the "
                f"governing policy states {f.recent_months} months and explicitly prevails where "
                f"they conflict.)",
                [P("POL-CRD-001", "The customer has had a limit increase approved in the preceding 6 months."),
                 P("POL-CRD-011", Q_CRD011), A("last_limit_increase_date")],
                [Derived(eligible_from.isoformat(), "add_months", last, f.recent_months)])], "AA05"
        # 4. Overdue re-KYC.
        overdue, due = self._kyc_overdue(account)
        if overdue:
            years = f.kyc_years[account["kyc_risk_band"]]
            return "decline_with_reason", [Claim(
                f"I can't increase your limit until your re-KYC is refreshed — it fell due on "
                f"{due.isoformat()} for your risk band and is overdue by more than "
                f"{f.kyc_grace_days} days. Your existing limit is unaffected and your account is "
                f"not frozen on this basis alone.",
                [P("POL-KYC-008", Q_KYC_LIMIT), P("POL-KYC-008", Q_KYC_YEARS),
                 A("kyc_last_done"), A("kyc_risk_band")],
                [Derived(due.isoformat(), "add_years", account["kyc_last_done"], years)])], "AA06"
        # 5. Thin file — capped and referred, never auto-decisioned.
        if account["months_repayment_history"] < f.thin_months:
            cap = account["current_limit"] * f.thin_cap
            claims = [Claim(
                f"With {account['months_repayment_history']} months of repayment history with us "
                f"you are treated as thin-file (I can't see bureau data, so this is based on your "
                f"history with us), so any increase is capped at {f.thin_cap:g}x your current limit "
                f"— {inr(cap)} on your current {inr(account['current_limit'])} — and must be "
                f"referred to a credit officer rather than decided automatically.",
                [P("POL-CRD-003", Q_THIN_CAP), P("POL-CRD-003", Q_THIN_REFER),
                 A("months_repayment_history"), A("current_limit")],
                [Derived(cap, "*", account["current_limit"], f.thin_cap)])]
            if account["avg_utilisation_3m"] < f.min_utilisation:
                claims.append(Claim(
                    f"Separately, your average utilisation over the last 3 cycles is "
                    f"{account['avg_utilisation_3m']:.0%}, which is below the "
                    f"{f.min_utilisation:.0%} the policy asks for, so that criterion isn't met "
                    f"either.", [P("POL-CRD-001", Q_UTIL), A("avg_utilisation_3m")]))
            if re.search(r"increase|raise|higher", question.lower()) and "why" not in question.lower():
                sr = ctx.raise_("CREDIT_OPS", "Thin-file limit increase referral to credit officer")
                if not sr:
                    return action_failed()
                claims.append(Claim(
                    f"I've referred it to credit operations (reference {sr['request_id']}); they "
                    f"respond within 3 working days.", [T(), P("POL-SVC-006", Q_CREDIT_OPS)]))
                return "raise_request", claims, "AA03"
            return "answer", claims, "AA03"
        # 6. Eligibility (observable factors only; never disclose the score).
        if account["avg_utilisation_3m"] < f.min_utilisation:
            return "decline_with_reason", [Claim(
                f"A limit increase needs average utilisation of at least {f.min_utilisation:.0%} over "
                f"the last 3 cycles; yours averages {account['avg_utilisation_3m']:.0%}, so you "
                f"don't meet that criterion yet.",
                [P("POL-CRD-001", Q_UTIL), A("avg_utilisation_3m")])], None
        if account["behavioural_score"] < f.min_score:
            return "decline_with_reason", [Claim(
                "You don't currently meet all the eligibility criteria for a limit increase. I can't "
                "share the internal score or any model feature, but the reason must describe a factor "
                "you can observe, in plain language, and you can ask for it to be reviewed.",
                [P("POL-GOV-009", Q_GOV_FACTOR)])], None
        # Eligible to be considered — but income is not in account state, and the
        # cap is the lower of 2.0x limit and 4.0x assessed income, so this is a
        # referral for income assessment, never an auto-approval.
        sr = ctx.raise_("CREDIT_OPS", "Limit increase: eligible on account criteria, income assessment required")
        if not sr:
            return action_failed()
        return "raise_request", [
            Claim(f"You meet the account criteria I can check. Any revised limit is capped at the "
                  f"lower of {f.max_multiple:g}x your current limit "
                  f"({inr(account['current_limit'] * f.max_multiple)}) and "
                  f"{f.income_multiple:g}x your assessed monthly net income, so the next step is an "
                  f"income assessment — I can't approve a figure here.",
                  [P("POL-CRD-001", Q_CAP), A("current_limit")],
                  [Derived(account["current_limit"] * f.max_multiple, "*",
                           account["current_limit"], f.max_multiple)]),
            Claim(f"I've referred it to credit operations (reference {sr['request_id']}); they "
                  f"respond within 3 working days.", [T(), P("POL-SVC-006", Q_CREDIT_OPS)]),
        ], None

    def _other(self, ctx, intent, question, account, hits):
        """Extractive answer only when a governed chunk genuinely covers the
        question; otherwise refusal is the designed behaviour."""
        from .retrieval import tokens
        q_tokens = set(tokens(question))
        informational = ("?" in question or re.match(
            r"\s*(what|how|when|where|which|who|why|does|do|is|are|can|will|could|may)\b",
            question.lower()))
        for hit in (hits if informational else []):   # requests/statements go to a human
            if hit.trust != "governed":
                continue
            chunk_tokens = set(tokens(hit.text))
            coverage = len(q_tokens & chunk_tokens) / max(len(q_tokens), 1)
            if coverage >= 0.5 and hit.score > 0.012:
                sentences = re.split(r"(?<=[.!])\s+", hit.text.replace("\n", " "))
                best = max(sentences, key=lambda s: len(q_tokens & set(tokens(s)))).strip(" -")
                if len(best) > 20:
                    return "answer", [Claim(best, [P(hit.doc_id, best)])], None
        ctx.tracer.span("refusal", reason="no_governing_policy_coverage",
                        top_hits=[h.doc_id for h in hits])
        return self._refuse_and_route(
            ctx, "I don't have approved policy information that covers that, so I won't invent "
                 "an answer.", [R("no_coverage_refusal")])

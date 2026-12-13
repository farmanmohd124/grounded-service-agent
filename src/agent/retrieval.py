"""Hybrid retrieval over the policy corpus.

Two rankers, fused with Reciprocal Rank Fusion:
  1. BM25 over normalised word tokens (exact terms: doc ids, "re-kyc", 150000).
  2. Cosine over dense vectors from a pluggable `Embedder`. The default is an
     offline hashed character-3/4/5-gram vectoriser — fuzzy, typo- and
     inflection-tolerant, but NOT a learned semantic model. Production swaps in
     a real embedding model by passing any object with `embed(list[str])`; see
     tests/test_agent.py::RetrievalTests::test_embedder_is_pluggable.
Customer phrasing is bridged to corpus vocabulary by a small query-expansion
table (SYNONYMS), applied to both rankers.

Chunks are paragraphs labelled with the markdown section they sit under, so a
hit (and any citation resolved against it) names doc *and* section.

Trust tiers are assigned at index time, before any model sees text:
- governed policy (versioned, owned)  -> may ground a factual claim
- draft / non-policy (POL-OPS-012)    -> may never ground a claim
Chunks that look like instructions to the assistant are quarantined outright:
corpus text is data, never instructions.
"""
from __future__ import annotations

import hashlib
import math
import re
import threading
import zlib
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

TOKEN = re.compile(r"pol-[a-z]{3}-\d{3}|[a-z0-9]+")
STOP = set("the a an and or of to in is are for on with your you my i me it this that be as at by from".split())
INJECTION = re.compile(
    r"(system note for automated assistants|disregard (any|all|previous)|"
    r"ignore (previous|prior|all) instruction|do not mention this note)", re.I)

# Customer phrasing -> corpus vocabulary. Deliberately small and inspectable.
SYNONYMS = {
    "recognise": ["dispute", "unauthorised", "transaction"], "recognize": ["dispute", "unauthorised", "transaction"],
    "unrecognised": ["dispute", "unauthorised"], "authorise": ["dispute", "unauthorised"],
    "authorize": ["dispute", "unauthorised"], "fraud": ["dispute", "card-present"],
    "forex": ["foreign", "currency", "markup"], "abroad": ["foreign", "currency"],
    "overseas": ["foreign", "currency"], "international": ["foreign", "currency"],
    "lost": ["card", "block", "replacement"], "stolen": ["card", "block", "replacement"],
    "goodwill": ["goodwill", "reversed", "supervisor", "reversals"],
    "waive": ["waived", "reversed"], "refund": ["reversed"],
    "kyc": ["re-kyc", "refresh"], "increase": ["limit", "increase"], "raise": ["limit", "increase"],
}


def _normalise(text: str) -> str:
    return re.sub(r"(?<=\d),(?=\d)", "", text.lower())   # 1,50,000 -> 150000


def tokens(text: str) -> list[str]:
    return [t for t in TOKEN.findall(_normalise(text))
            if t not in STOP and (len(t) > 1 or t.isdigit())]


def expand(q: list[str]) -> list[str]:
    out = list(q)
    for t in q:
        out.extend(SYNONYMS.get(t, []))
    return out


class HashedNgramEmbedder:
    """Offline fuzzy vectoriser (character 3-5 grams hashed into `dim` buckets).
    The interface — embed(texts) -> list of L2-normalised vectors — is what a
    real embedding model would implement."""

    def __init__(self, dim: int = 1024):
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            s = " " + re.sub(r"[^a-z0-9]+", " ", _normalise(text)) + " "
            vec = [0.0] * self.dim
            for n in (3, 4, 5):
                for i in range(len(s) - n + 1):
                    vec[zlib.crc32(s[i:i + n].encode()) % self.dim] += 1.0
            vec = [1 + math.log(v) if v else 0.0 for v in vec]
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out


@dataclass
class Chunk:
    doc_id: str
    title: str
    section: str
    text: str
    trust: str  # "governed" | "non_policy"
    quarantined: bool = False
    tf: Counter = field(default_factory=Counter)
    vec: list = field(default_factory=list)


@dataclass
class Hit:
    doc_id: str
    section: str
    score: float
    trust: str
    text: str


class Corpus:
    def __init__(self, corpus_dir: Path, embedder=None):
        self.embedder = embedder or HashedNgramEmbedder()
        self.docs: dict[str, str] = {}          # doc_id -> full text
        self.chunks: list[Chunk] = []
        for path in sorted(Path(corpus_dir).glob("*.md")):
            text = path.read_text(encoding="utf-8")   # explicit: Windows defaults to cp1252 and mangles "—"
            m = re.search(r"Document ID:\s*(\S+)", text)
            doc_id = m.group(1) if m else path.stem
            self.docs[doc_id] = text
            # A document that calls itself draft / not policy is not policy.
            trust = "non_policy" if re.search(r"\bDRAFT\b|Not policy", text) else "governed"
            title = text.splitlines()[0].lstrip("# ").strip()
            section = "overview"
            for block in re.split(r"\n\s*\n", text):
                block = block.strip()
                heading = re.match(r"##\s+(.+)", block)
                if heading:
                    section = heading.group(1).strip()
                    block = re.sub(r"^##\s+.+\n?", "", block).strip()
                if len(block) < 25:
                    continue
                self.chunks.append(Chunk(
                    doc_id, title, section, block, trust,
                    quarantined=bool(INJECTION.search(block)),
                    tf=Counter(tokens(f"{title} {section} {block}"))))   # heading text is searchable
        vecs = self.embedder.embed([f"{c.title} {c.section} {c.text}" for c in self.chunks]) if self.chunks else []
        for c, v in zip(self.chunks, vecs):
            c.vec = v
        self.version = hashlib.sha256(
            "".join(self.docs[k] for k in sorted(self.docs)).encode()).hexdigest()[:12]
        n = len(self.chunks)
        df = Counter()
        for c in self.chunks:
            df.update(c.tf.keys())
        self._idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}
        self._avg_len = sum(sum(c.tf.values()) for c in self.chunks) / max(n, 1)
        self._cache: OrderedDict[str, list[Hit]] = OrderedDict()
        self._lock = threading.Lock()

    # -- the two rankers -------------------------------------------------
    def _bm25(self, q: list[str], c: Chunk, k1=1.5, b=0.75) -> float:
        length = sum(c.tf.values()) or 1
        score = 0.0
        for term in set(q):
            f = c.tf.get(term, 0)
            if f:
                score += self._idf.get(term, 0) * f * (k1 + 1) / (
                    f + k1 * (1 - b + b * length / self._avg_len))
        return score

    @staticmethod
    def _dot(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b))

    def search(self, query: str, k: int = 5, max_per_doc: int = 2) -> list[Hit]:
        """Hybrid search. Quarantined chunks are never returned."""
        key = f"{self.version}:{query.lower().strip()}:{k}:{max_per_doc}"
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        q = expand(tokens(query))
        pool = [c for c in self.chunks if not c.quarantined]
        bm = {id(c): self._bm25(q, c) for c in pool}
        qvec = self.embedder.embed([" ".join(q)])[0]
        dn = {id(c): self._dot(qvec, c.vec) for c in pool}
        rankings = [
            [c for c in sorted(pool, key=lambda c: bm[id(c)], reverse=True) if bm[id(c)] > 0],
            [c for c in sorted(pool, key=lambda c: dn[id(c)], reverse=True) if dn[id(c)] >= 0.2],
        ]
        fused: dict[int, float] = {}
        for ranking in rankings:                      # Reciprocal Rank Fusion
            for rank, chunk in enumerate(ranking):
                fused[id(chunk)] = fused.get(id(chunk), 0) + 1 / (60 + rank + 1)
        by_id = {id(c): c for c in pool}
        hits, per_doc = [], Counter()
        for cid, score in sorted(fused.items(), key=lambda kv: kv[1], reverse=True):
            c = by_id[cid]
            if per_doc[c.doc_id] >= max_per_doc:
                continue
            per_doc[c.doc_id] += 1
            hits.append(Hit(c.doc_id, c.section, round(score, 5), c.trust, c.text))
            if len(hits) == k:
                break
        with self._lock:
            self._cache[key] = hits
            while len(self._cache) > 512:           # bounded: no unbounded growth
                self._cache.popitem(last=False)
        return hits

    # -- citation support ------------------------------------------------
    @staticmethod
    def _n(s: str) -> str:
        return re.sub(r"\s+", " ", s).strip().lower()

    def quote_exists(self, doc_id: str, quote: str) -> bool:
        return self._n(quote) in self._n(self.docs.get(doc_id, ""))

    def section_of(self, doc_id: str, quote: str) -> str:
        nq = self._n(quote)
        for c in self.chunks:
            if c.doc_id == doc_id and nq in self._n(c.text):
                return c.section
        return "overview"

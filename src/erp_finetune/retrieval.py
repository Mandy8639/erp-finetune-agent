"""Retrieval strategies, compared head-to-head (context engineering).

Three strategies over the same governed corpus:

- ``keyword`` — exact-token overlap. No synonym handling: a record
  that phrases a concept in its synonym form is invisible to it.
- ``vector`` — a deterministic hash embedding (256 dims, one hashed
  coordinate per token, sign from the hash). Tokens are expanded
  through a small synonym map first, so "invoice" also matches
  "billing". This is a deterministic stub, not a
  learned embedding model — it is labelled as such everywhere it is
  shown. No model call, $0.00.
- ``hybrid`` — reciprocal rank fusion (k=60) of the keyword and
  vector rank lists.

``recall_at_k`` measures a strategy against an authored relevant set
(the frozen eval's clean cases carry one). The eval runner reports
recall@5 and recall@10 per strategy over the 12 clean cases, so the
head-to-head is a measured table, not a claim.
"""

from __future__ import annotations

import hashlib
import math
import re

STRATEGIES = ("keyword", "vector", "hybrid")

STOPWORDS = frozenset(
    """
    a an the and or of to in on for with is was are were be been by at
    from as it its this that these those what how which who when where
    did do does not no yes if then than so such per via over under
    about into after before between through during each every any all
    more most other some one two three four five six seven eight nine ten
    """.split()
)

# Canonical term -> synonym tokens. Expansion is bidirectional: a query
# for "invoice" also matches records that say "billing", and vice versa.
SYNONYMS: dict[str, set[str]] = {
    "invoice": {"billing"},
    "billing": {"invoice"},
    "quote": {"pricing"},
    "pricing": {"quote"},
    "forecast": {"projection", "prediction"},
    "projection": {"forecast"},
    "prediction": {"forecast"},
    "demand": {"forecast"},
    "margin": {"profit", "markup"},
    "profit": {"margin"},
    "markup": {"margin"},
    "order": {"purchase"},
    "purchase": {"order"},
    "close": {"reconciliation", "reconcile"},
    "reconciliation": {"close"},
    "reconcile": {"close"},
    "extract": {"parse", "capture"},
    "parse": {"extract"},
    "fulfilment": {"delivery"},
    "delivery": {"fulfilment"},
    "triage": {"routing"},
    "routing": {"triage"},
    "refund": {"returns"},
    "returns": {"refund"},
}

TOKEN_RE = re.compile(r"[a-z0-9]+")
EMBEDDING_DIM = 256
RRF_K = 60


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens, stopwords removed."""
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


def expand_tokens(tokens: list[str]) -> set[str]:
    """A token set plus every synonym of every token in it."""
    expanded = set(tokens)
    for token in tokens:
        expanded |= SYNONYMS.get(token, set())
    return expanded


def keyword_score(query_tokens: set[str], doc_tokens: set[str]) -> int:
    """Exact-token overlap count (no synonym handling)."""
    return len(query_tokens & doc_tokens)


def _hash_token(token: str) -> tuple[int, int]:
    """Deterministic (coordinate, sign) for one token."""
    digest = int(hashlib.md5(token.encode("utf-8")).hexdigest()[:8], 16)
    return digest % EMBEDDING_DIM, 1 if (digest >> 8) % 2 == 0 else -1


def embed(tokens: set[str]) -> list[float]:
    """Deterministic 256-dim hash embedding of a token set, L2-normalised."""
    vector = [0.0] * EMBEDDING_DIM
    for token in tokens:
        index, sign = _hash_token(token)
        vector[index] += float(sign)
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        return vector
    return [v / norm for v in vector]


def cosine(left: list[float], right: list[float]) -> float:
    """Cosine similarity of two L2-normalised vectors."""
    return sum(a * b for a, b in zip(left, right))


def rank_keyword(query: str, records: list[dict]) -> list[tuple[dict, float]]:
    """Rank records by exact-token overlap (desc), id as tiebreak."""
    query_tokens = set(tokenize(query))
    scored = []
    for record in records:
        doc_tokens = set(tokenize(record["name"] + " " + record["description"]))
        scored.append((record, float(keyword_score(query_tokens, doc_tokens))))
    scored.sort(key=lambda item: (-item[1], item[0]["id"]))
    return scored


def rank_vector(query: str, records: list[dict]) -> list[tuple[dict, float]]:
    """Rank records by cosine over synonym-expanded hash embeddings."""
    query_vector = embed(expand_tokens(tokenize(query)))
    scored = []
    for record in records:
        doc_tokens = expand_tokens(tokenize(record["name"] + " " + record["description"]))
        scored.append((record, cosine(query_vector, embed(doc_tokens))))
    scored.sort(key=lambda item: (-item[1], item[0]["id"]))
    return scored


def rank_hybrid(query: str, records: list[dict]) -> list[tuple[dict, float]]:
    """Reciprocal rank fusion (k=60) of the keyword and vector ranks."""
    keyword_ranks = {r["id"]: i + 1 for i, (r, _) in enumerate(rank_keyword(query, records))}
    vector_ranks = {r["id"]: i + 1 for i, (r, _) in enumerate(rank_vector(query, records))}
    fused = []
    for record in records:
        score = 1.0 / (RRF_K + keyword_ranks[record["id"]]) + 1.0 / (
            RRF_K + vector_ranks[record["id"]]
        )
        fused.append((record, score))
    fused.sort(key=lambda item: (-item[1], item[0]["id"]))
    return fused


_RANKERS = {
    "keyword": rank_keyword,
    "vector": rank_vector,
    "hybrid": rank_hybrid,
}


def search_all(query: str, strategy: str, records: list[dict]) -> list[tuple[dict, float]]:
    """Full ranked list for one strategy. Raises on an unknown strategy."""
    if strategy not in _RANKERS:
        raise ValueError(f"unknown retrieval strategy: {strategy!r}")
    return _RANKERS[strategy](query, records)


def recall_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> float:
    """Recall@k: fraction of the relevant set inside the top-k retrieved."""
    if not relevant_ids:
        return 1.0
    top = set(retrieved_ids[:k])
    hits = sum(1 for record_id in relevant_ids if record_id in top)
    return hits / len(relevant_ids)


def compare_strategies(
    query: str,
    relevant_ids: list[str],
    records: list[dict],
    k_values: tuple[int, ...] = (5, 10),
) -> dict[str, dict[str, float]]:
    """Recall@k per strategy for one query and its authored relevant set."""
    comparison: dict[str, dict[str, float]] = {}
    for strategy in STRATEGIES:
        ranked = search_all(query, strategy, records)
        ids = [record["id"] for record, _ in ranked]
        comparison[strategy] = {
            f"recall@{k}": round(recall_at_k(ids, relevant_ids, k), 4) for k in k_values
        }
    return comparison

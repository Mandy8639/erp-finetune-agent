"""Retrieval tests: keyword, vector, hybrid, and the recall measure."""

from __future__ import annotations

from erp_finetune.inventory import ASSETS
from erp_finetune.retrieval import (
    compare_strategies,
    recall_at_k,
    search_all,
    tokenize,
)


def test_tokenize_drops_stopwords_and_short_tokens():
    tokens = tokenize("What is the quote turnaround time?")
    assert "what" not in tokens
    assert "is" not in tokens
    assert "the" not in tokens
    assert "quote" in tokens
    assert "turnaround" in tokens
    assert "time" in tokens


def test_keyword_finds_a_canonical_record_first():
    ranked = search_all("What is the quote turnaround time for orders?", "keyword", ASSETS)
    assert ranked[0][0]["id"] == "RN-SA-01"
    assert ranked[0][1] >= 3  # quote (x2 in name+description), orders


def test_keyword_misses_a_synonym_form_record():
    ranked = search_all("What is the quote?", "keyword", ASSETS)
    ids = [r["id"] for r, _ in ranked[:10]]
    assert "RN-SA-06" not in ids  # the record says "pricing", not "quote"
    assert ranked[0][0]["id"] == "CS-SA-01"


def test_vector_finds_a_synonym_form_record():
    ranked = search_all("What is the quote?", "vector", ASSETS)
    ids = [r["id"] for r, _ in ranked[:10]]
    assert "RN-SA-06" in ids
    ranked = search_all("What is the forecast?", "vector", ASSETS)
    ids = [r["id"] for r, _ in ranked[:10]]
    assert "RN-OP-02" in ids


def test_hybrid_returns_every_record_once():
    ranked = search_all("What is the quote?", "hybrid", ASSETS)
    ids = [r["id"] for r, _ in ranked]
    assert len(ids) == len(ASSETS) == 105
    assert len(set(ids)) == 105
    scores = [score for _, score in ranked]
    assert scores == sorted(scores, reverse=True)


def test_recall_at_k():
    assert recall_at_k(["A", "B", "C"], ["A"], 1) == 1.0
    assert recall_at_k(["A", "B", "C"], ["D"], 3) == 0.0
    assert recall_at_k(["A", "B", "C"], ["A", "D"], 3) == 0.5
    assert recall_at_k([], [], 5) == 1.0  # empty relevant set is vacuous


def test_compare_strategies_reports_all_three():
    comparison = compare_strategies("What is the quote turnaround time?", ["RN-SA-01"], ASSETS)
    assert set(comparison) == {"keyword", "vector", "hybrid"}
    for strategy in comparison:
        assert comparison[strategy] == {"recall@5": 1.0, "recall@10": 1.0}

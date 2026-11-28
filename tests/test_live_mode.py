"""Live-mode tests: the Anthropic path refuses unless every safeguard holds."""

from __future__ import annotations

import json
from datetime import date

import pytest

from erp_finetune.reasoner import DAILY_CAP_USD, PRICED_MODELS, LiveReasoner, SpendTracker
from tests.conftest import record


def _case():
    return {
        "id": "EF-TL",
        "category": "clean",
        "request_text": "What is the quote turnaround time?",
        "requester_id": "REQ-01",
        "requester_name": "Priya Nair",
        "domain": "sales",
        "freshness_target_days": 7,
        "records": [record("RN-SA-01"), record("AP-SA")],
        "notes": [],
        "claims": [],
    }


def test_live_refuses_without_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    reasoner = LiveReasoner()
    with pytest.raises(RuntimeError, match="no ANTHROPIC_API_KEY"):
        reasoner.decide(_case(), [])


def test_live_refuses_unknown_model(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    reasoner = LiveReasoner(model="gpt-4o")
    with pytest.raises(RuntimeError, match="not in the priced-model table"):
        reasoner.decide(_case(), [])


def test_priced_models_table():
    assert PRICED_MODELS["claude-haiku-4-5"]["input_usd_per_mtok"] == 1.00
    assert PRICED_MODELS["claude-haiku-4-5"]["output_usd_per_mtok"] == 5.00
    assert DAILY_CAP_USD == 1.00


def test_spend_tracker_roundtrip(tmp_path):
    path = tmp_path / "spend.json"
    tracker = SpendTracker(str(path))
    assert tracker.today_spent() == 0.0
    total = tracker.record(0.25)
    assert total == 0.25
    assert tracker.today_spent() == 0.25
    # A ledger from another day does not count.
    path.write_text(json.dumps({"date": "2020-01-01", "spent_usd": 0.99}), encoding="utf-8")
    assert tracker.today_spent() == 0.0


def test_live_refuses_when_daily_cap_reached(monkeypatch, tmp_path):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    path = tmp_path / "spend.json"
    path.write_text(
        json.dumps({"date": date.today().isoformat(), "spent_usd": 1.00}),
        encoding="utf-8",
    )
    reasoner = LiveReasoner(spend_path=str(path))
    with pytest.raises(RuntimeError, match="daily cap"):
        reasoner.decide(_case(), [])


def test_live_model_parse_accepts_each_decision():
    for word in ("PROPOSE", "HOLD", "PAUSE", "BLOCK"):
        assert LiveReasoner._parse(f"the answer is {word.lower()}") == word
    with pytest.raises(RuntimeError, match="unparseable"):
        LiveReasoner._parse("maybe")

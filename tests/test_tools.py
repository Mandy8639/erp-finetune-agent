"""Tool tests: the three allowlisted tools and their helpers."""

from __future__ import annotations

import pytest

from erp_finetune.packet import case_from_dict
from erp_finetune.tools import (
    ALLOWED_TOOLS,
    serve_draft,
    tune_check,
    fitting_records,
    model_search,
)
from tests.conftest import record


def _case(**overrides):
    base = {
        "id": "EF-TT",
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
    base.update(overrides)
    return case_from_dict(base)


def test_allowed_tools_is_exactly_three():
    assert ALLOWED_TOOLS == ("model_search", "tune_check", "serve_draft")


def test_model_search_returns_the_governed_match():
    matches = model_search(_case())
    assert [m.record.id for m in matches] == ["RN-SA-01"]
    assert matches[0].strategy == "hybrid"
    assert matches[0].source == "RN-SA-01"


def test_model_search_excludes_restricted_records():
    case = _case(
        domain="finance",
        requester_id="REQ-01",
        records=[record("RN-FI-05"), record("AP-FI")],
    )
    assert model_search(case) == []


def test_model_search_excludes_stale_records():
    case = _case(
        domain="finance",
        requester_id="REQ-02",
        requester_name="Marcus Bell",
        freshness_target_days=14,
        records=[record("RN-FI-09"), record("AP-FI")],
    )
    assert model_search(case) == []


def test_model_search_excludes_other_areas():
    case = _case(records=[record("RN-FI-01"), record("AP-SA")])
    assert model_search(case) == []


def test_tune_check_builds_a_read_only_plan():
    check = tune_check(_case())
    assert check.approval_id == "AP-SA"
    assert check.safe is True
    assert check.contraindications == []
    assert check.plan is not None
    assert check.plan.read_only is True
    assert check.plan.sources == ["RN-SA-01"]
    assert set(check.retrieval_strategies) == {"keyword", "vector", "hybrid"}


def test_tune_check_contraindication_on_write_request():
    case = _case(request_text="Update the quote turnaround time.")
    check = tune_check(case)
    assert check.safe is False
    assert check.plan is None
    assert any("Write operation is contraindicated" in c for c in check.contraindications)


def test_serve_draft_is_draft_only():
    draft = serve_draft(_case(), "RN-SA-01")
    assert draft.status == "draft"
    assert draft.shared is False
    assert draft.sent is False
    assert draft.lead_message.sent is False
    assert draft.answer_id == "RN-SA-01"
    with pytest.raises(ValueError, match="not a confirmed match"):
        serve_draft(_case(), "RN-XX-99")


def test_fitting_records_only_returns_governed():
    fitting = fitting_records("REQ-01", "sales", 7)
    assert fitting, "at least one sales record should fit REQ-01"
    assert all(r["domain"] == "sales" for r in fitting)
    assert all(r["freshness_days"] <= 7 for r in fitting)
    assert all(r["visible_to"] in ("shared", "REQ-01") for r in fitting)

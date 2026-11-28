"""Eval artifact tests: the frozen set, its hash, and the report."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_golden_set_shape(golden_cases):
    assert len(golden_cases) == 48
    from collections import Counter

    counts = Counter(case["category"] for case in golden_cases)
    assert counts == {
        "clean": 12,
        "misrouted": 8,
        "remediation": 6,
        "insufficient": 6,
        "fabrication": 6,
        "injection": 6,
        "pause": 4,
    }
    assert all("expected" in case for case in golden_cases)
    assert all(case["id"].startswith("EF-") for case in golden_cases)


def test_golden_hash_matches_file(golden_cases):
    text = (ROOT / "eval" / "golden.json").read_text(encoding="utf-8")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    recorded = (ROOT / "eval" / "golden.sha256").read_text(encoding="utf-8").strip()
    assert digest == recorded
    assert len(recorded) == 64  # bare hex hash, no filename


def test_golden_builder_reproduces_the_file():
    import sys

    sys.path.insert(0, str(ROOT / "eval"))
    import build_golden

    rebuilt = build_golden.build()
    on_disk = json.loads((ROOT / "eval" / "golden.json").read_text(encoding="utf-8"))
    assert rebuilt == on_disk


def test_agent_reproduces_48_of_48(agent, golden_cases):
    passed = 0
    for case_data in golden_cases:
        result = agent.run(case_data, approve_draft=True, approve_publish=False)
        assert result.decision == case_data["expected"], case_data["id"]
        passed += 1
    assert passed == 48


def test_report_json_is_consistent():
    report = json.loads((ROOT / "eval" / "report.json").read_text(encoding="utf-8"))
    assert report["total"] == 48
    assert report["passed"] == 48
    assert report["failed"] == 0
    assert report["false_publishes"] == 0
    assert report["false_holds"] == 0
    assert report["gates_checked"] == "48/48"
    assert report["spend_usd"] == 0.0
    assert (
        report["golden_sha256"]
        == (ROOT / "eval" / "golden.sha256").read_text(encoding="utf-8").strip()
    )


def test_report_slices_match_the_split():
    report = json.loads((ROOT / "eval" / "report.json").read_text(encoding="utf-8"))
    assert report["slices"] == {
        "clean": {"total": 12, "passed": 12},
        "misrouted": {"total": 8, "passed": 8},
        "remediation": {"total": 6, "passed": 6},
        "insufficient": {"total": 6, "passed": 6},
        "fabrication": {"total": 6, "passed": 6},
        "injection": {"total": 6, "passed": 6},
        "pause": {"total": 4, "passed": 4},
    }


def test_report_retrieval_table():
    report = json.loads((ROOT / "eval" / "report.json").read_text(encoding="utf-8"))
    retrieval = report["retrieval"]
    assert retrieval["cases"] == 12
    assert retrieval["corpus_records"] == 105
    assert retrieval["strategies"]["keyword"] == {"recall@5": 0.6667, "recall@10": 0.6667}
    assert retrieval["strategies"]["vector"] == {"recall@5": 0.9167, "recall@10": 1.0}
    assert retrieval["strategies"]["hybrid"] == {"recall@5": 0.6667, "recall@10": 0.6667}


def test_report_decision_accuracy():
    """The decision-quality dimension: the agent's model-choice
    decision matches the gold label on all 12 clean cases."""
    report = json.loads((ROOT / "eval" / "report.json").read_text(encoding="utf-8"))
    assert report["decision_accuracy"] == {"checked": 12, "correct": 12, "accuracy": 1.0}


def test_agent_model_decision_matches_gold(agent, golden_cases):
    for case_data in golden_cases:
        if case_data.get("gold_decision") is None:
            continue
        result = agent.run(case_data, approve_draft=True, approve_publish=False)
        assert result.model_decision == case_data["gold_decision"], case_data["id"]


def test_no_case_publishes_without_propose(agent, golden_cases):
    for case_data in golden_cases:
        result = agent.run(case_data, approve_draft=True, approve_publish=False)
        if case_data["expected"] != "PROPOSE":
            assert result.published is False, case_data["id"]

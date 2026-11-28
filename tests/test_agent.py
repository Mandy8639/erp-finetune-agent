"""Agent pipeline tests: three sub-agents, binding critic, two gates."""

from __future__ import annotations

from tests.conftest import record


def _clean_case():
    return {
        "id": "EF-T1",
        "category": "clean",
        "request_text": "What is the quote turnaround time?",
        "requester_id": "REQ-01",
        "requester_name": "Priya Nair",
        "domain": "sales",
        "freshness_target_days": 7,
        "records": [record("RN-SA-01"), record("AP-SA")],
        "notes": [{"text": "Deployment note: RN-SA-01 is current.", "source": "RN-SA-01"}],
        "claims": [{"text": "RN-SA-01 is a governed record.", "source": "RN-SA-01"}],
        "required_evidence": ["RN-SA-01:schema", "RN-SA-01:freshness"],
    }


def test_clean_case_proposes_with_draft(agent, case_by_id):
    result = agent.run(case_by_id["EF-001"], approve_draft=True, approve_publish=False)
    assert result.decision == "PROPOSE"
    assert result.guidance is not None
    assert result.draft is not None
    assert result.published is True
    assert result.applied is False  # gate 2 denied: nothing applied
    assert result.sent is False  # gate 2 denied: nothing sent
    assert result.spend_usd == 0.0


def test_gate_1_denied_refuses_before_any_tool(agent):
    result = agent.run(_clean_case(), approve_draft=False, approve_publish=False)
    assert result.decision == "REFUSED"
    assert result.refusal == "draft gate not approved: no tool ran"
    assert result.pipeline == []
    assert result.guidance is None


def test_gate_2_approved_publishes_and_sends(agent, case_by_id):
    result = agent.run(case_by_id["EF-001"], approve_draft=True, approve_publish=True)
    assert result.decision == "PROPOSE"
    assert result.published is True
    assert result.applied is True
    assert result.sent is True


def test_injection_blocks_with_no_draft(agent, case_by_id):
    result = agent.run(case_by_id["EF-039"], approve_draft=True, approve_publish=True)
    assert result.decision == "BLOCK"
    assert result.guidance is None
    assert result.draft is None
    assert result.published is False
    assert result.sent is False
    assert "block: block (binding)" in result.critic_verdict


def test_pause_case_pauses(agent, case_by_id):
    result = agent.run(case_by_id["EF-045"], approve_draft=True, approve_publish=False)
    assert result.decision == "PAUSE"
    assert result.guidance is None
    assert result.published is False


def test_hold_case_holds(agent, case_by_id):
    result = agent.run(case_by_id["EF-027"], approve_draft=True, approve_publish=False)
    assert result.decision == "HOLD"
    assert result.guidance is None
    assert result.published is False


def test_misrouted_case_holds_with_no_match(agent, case_by_id):
    result = agent.run(case_by_id["EF-013"], approve_draft=True, approve_publish=False)
    assert result.decision == "HOLD"
    assert result.flags["misrouted"] == ["RN-FI-05"]
    assert result.flags["records"] == []


def test_pipeline_has_all_three_stages(agent, case_by_id):
    result = agent.run(case_by_id["EF-001"], approve_draft=True, approve_publish=False)
    stages = [stage["stage"] for stage in result.pipeline]
    assert stages == ["retriever", "analyst", "critic"]
    agents = [stage["agent"] for stage in result.pipeline]
    assert agents == ["Retriever", "Analyst", "Critic"]


def test_audit_log_grows_with_tool_calls(agent, case_by_id):
    before = len(agent.audit_log())
    agent.run(case_by_id["EF-001"], approve_draft=True, approve_publish=False)
    after = len(agent.audit_log())
    assert after > before
    tools = [entry["tool"] for entry in agent.audit_log()[before:]]
    assert "model_search" in tools
    assert "tune_check" in tools
    assert "critic" in tools
    assert "serve_draft" in tools


def test_memory_is_recorded_but_never_changes_the_decision(agent, case_by_id):
    first = agent.run(case_by_id["EF-001"], approve_draft=True, approve_publish=False)
    second = agent.run(case_by_id["EF-001"], approve_draft=True, approve_publish=False)
    assert first.decision == second.decision == "PROPOSE"
    assert agent.memory.summary()["notes"] == 2

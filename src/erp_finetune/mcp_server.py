"""MCP stdio server for the erp-finetune agent.

Exactly three tools, all read-only or draft-only:

- ``model_search`` — governed capability notes, daily summaries,
  papers and code the requester may see, best first, for the case's
  area only. ``strategy`` picks the retrieval ranking: ``hybrid``
  (default), ``keyword`` or ``vector``.
- ``tune_check`` — the approval chain, fit-gap, risk, approvals,
  the model-choice decision (frontier prompt vs open-weight vs
  fine-tune, simulated), and a Pydantic-validated structured serving
  plan plus the head-to-head retrieval-strategy comparison. Checks only.
- ``serve_draft`` — a serving plan draft with the decision, the
  cost / latency / quality triple, evidence, trace summary, and
  monitoring and pause playbook for a human deployment lead to
  approve. Draft only.

Run: ``python -m erp_finetune.mcp_server`` (after ``pip install -e .``).
"""

from __future__ import annotations

from fastmcp import FastMCP

from erp_finetune.tools import (
    model_search as _model_search,
    read_case,
    serve_draft as _serve_draft,
    tune_check as _tune_check,
)

mcp = FastMCP(name="erp-finetune-agent")


@mcp.tool()
def model_search(case: dict, strategy: str = "hybrid") -> dict:
    """Governed capability records the requester may see, best first, for
    the case's area only. Each match cites the record id it came from
    and the retrieval strategy that surfaced it."""
    parsed = read_case(case)
    matches = _model_search(parsed, strategy=strategy)
    return {
        "case_id": parsed.id,
        "strategy": strategy,
        "matches": [
            {
                "record_id": match.record.id,
                "name": match.record.name,
                "kind": match.record.kind,
                "domain": match.record.domain,
                "stage": match.record.facts.get("stage"),
                "eval_score_pct": match.record.facts.get("eval_score_pct"),
                "accuracy_pct": match.record.facts.get("accuracy_pct"),
                "gold_decision": match.record.facts.get("gold_decision"),
                "freshness_days": match.record.freshness_days,
                "score": match.score,
                "source": match.source,
            }
            for match in matches
        ],
    }


@mcp.tool()
def tune_check(case: dict) -> dict:
    """The approval chain, fit-gap, risk, approvals, the model-choice
    decision, and a Pydantic-validated structured serving plan plus the
    head-to-head retrieval-strategy comparison. Checks only: it changes
    no system and sends nothing."""
    parsed = read_case(case)
    check = _tune_check(parsed)
    decision = check.decision
    return {
        "case_id": parsed.id,
        "approval_id": check.approval_id,
        "approval_name": check.approval_name,
        "contraindications": check.contraindications,
        "safe": check.safe,
        "plan": check.plan.model_dump() if check.plan is not None else None,
        "decision": (
            {
                "recommendation": decision.recommendation,
                "eval_delta_pts": decision.eval_delta_pts,
                "cost_per_point_usd": decision.cost_per_point_usd,
                "training_examples": decision.training_examples,
                "rationale": decision.rationale,
            }
            if decision is not None
            else None
        ),
        "retrieval_strategies": check.retrieval_strategies,
    }


@mcp.tool()
def serve_draft(case: dict, record_id: str) -> dict:
    """Draft a serving plan with the decision, the cost / latency /
    quality triple, evidence, trace summary, and monitoring and pause
    playbook for one matching capability. Draft only: it publishes no
    serving plan, applies no production change, rolls nothing back,
    and messages no deployment lead."""
    parsed = read_case(case)
    draft = _serve_draft(parsed, record_id)
    decision = draft.decision
    return {
        "case_id": parsed.id,
        "record_id": draft.answer_id,
        "domain": draft.domain,
        "requester_id": draft.requester_id,
        "summary": draft.summary,
        "plan": draft.plan.model_dump() if draft.plan is not None else None,
        "decision": (
            {
                "recommendation": decision.recommendation,
                "eval_delta_pts": decision.eval_delta_pts,
                "cost_per_point_usd": decision.cost_per_point_usd,
                "training_examples": decision.training_examples,
                "rationale": decision.rationale,
            }
            if decision is not None
            else None
        ),
        "serving_options": draft.serving_options,
        "approval_id": draft.approval_id,
        "steps": draft.steps,
        "retrieval_strategies": draft.retrieval_strategies,
        "lead_message": {
            "to_lead": draft.lead_message.to_lead,
            "to_requester_id": draft.lead_message.to_requester_id,
            "purpose": draft.lead_message.purpose,
            "subject": draft.lead_message.subject,
            "body": draft.lead_message.body,
            "sent": draft.lead_message.sent,
        },
        "status": draft.status,
        "shared": draft.shared,
        "sent": draft.sent,
    }


if __name__ == "__main__":
    mcp.run()

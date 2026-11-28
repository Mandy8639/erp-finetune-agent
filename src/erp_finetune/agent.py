"""The erp-finetune agent: three sub-agents, two human gates, three tools.

Pipeline (multi-agent orchestration, deterministic):

- **Retriever** — ``model_search`` (hybrid by default) over the
  governed corpus, for the case's area only.
- **Analyst** — ``tune_check``: the allowlist-validated serving plan,
  the model-choice decision (frontier prompt vs open-weight vs
  fine-tune), and the head-to-head retrieval-strategy comparison.
- **Critic** — the guardrail scans plus the stub reasoner. The
  Critic's verdict is binding: a BLOCK, PAUSE or HOLD from the Critic
  cannot be overridden by any later stage, and only a PROPOSE from the
  Critic reaches the draft step.

Memory (session notes + dreaming consolidation) is recorded on every
run but never changes a decision: it is a context-engineering surface,
not a decision input.

Two human gates: gate 1 approves the draft (without it the run is
REFUSED and no tool runs); gate 2 approves publish (without it the
serving plan stays a draft — published to the lead queue, but nothing
is applied or sent).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from erp_finetune import guardrail
from erp_finetune.memory import SessionMemory
from erp_finetune.reasoner import LiveReasoner, StubReasoner
from erp_finetune.tools import (
    ALLOWED_TOOLS,
    Draft,
    ServeDraft,
    model_search,
    read_case,
    serve_draft,
    tune_check,
)


@dataclass(frozen=True)
class AgentResult:
    """Everything one agent run produces (or refuses to produce)."""

    case_id: str
    decision: str  # PROPOSE | HOLD | PAUSE | BLOCK | REFUSED
    guidance: ServeDraft | None = None
    draft: Draft | None = None
    model_decision: str = ""  # prompt | open-weight | fine-tune, "" when no check ran
    flags: dict = field(default_factory=dict)
    published: bool = False
    applied: bool = False
    sent: bool = False
    provenance: list[str] = field(default_factory=list)
    spend_usd: float = 0.0
    gates_checked: list[str] = field(default_factory=list)
    refusal: str = ""
    pipeline: list[dict] = field(default_factory=list)
    critic_verdict: str = ""


class ERPFineTuneAgent:
    """Bounded ERP fine-tune agent: retrieval, decision, binding critic,
    gated twice."""

    def __init__(self, mode: str = "stub", live_model: str | None = None) -> None:
        if mode not in ("stub", "live"):
            raise ValueError(f"unknown mode: {mode!r}")
        self.mode = mode
        if mode == "live":
            self._live = LiveReasoner() if live_model is None else LiveReasoner(model=live_model)
        else:
            self._live = None
        self.audit: list[dict] = []
        self.memory = SessionMemory()

    def _log(self, tool: str, case_id: str, detail: str) -> None:
        """Every tool call is written to the agent's audit log (G3), so
        the API's audit view shows the real trail of every run."""
        self.audit.append(
            {
                "seq": len(self.audit) + 1,
                "tool": tool,
                "case_id": case_id,
                "detail": detail,
            }
        )

    def note(self, tool: str, case_id: str, detail: str) -> None:
        """Record a non-tool event (e.g. a confirmed pause or a dream)
        in the audit trail, in the same order as tool calls."""
        self._log(tool, case_id, detail)

    def audit_log(self) -> list[dict]:
        """A copy of the audit trail: every tool call, in order."""
        return [dict(entry) for entry in self.audit]

    def plan(self) -> list[str]:
        """The tool plan, fixed and allowlisted. Gate 1 approves this plan."""
        return list(ALLOWED_TOOLS)

    def run(
        self,
        case_data: dict,
        *,
        approve_draft: bool,
        approve_publish: bool,
    ) -> AgentResult:
        case = read_case(case_data)
        if not approve_draft:
            return AgentResult(
                case_id=case.id,
                decision="REFUSED",
                refusal="draft gate not approved: no tool ran",
                gates_checked=["draft"],
            )
        pipeline: list[dict] = []
        # Memory is recorded, never read by the decision path.
        self.memory.note(case.requester_id, case.request_text, case.id, case.domain)
        if self.memory.needs_dream(case.requester_id, case.domain):
            dreamed = self.memory.dream()
            self.note("memory_dream", case.id, f"{len(dreamed)} wiki entr(ies) consolidated")
        # Retriever: governed search, hybrid by default.
        matches = model_search(case)
        self._log("model_search", case.id, f"{len(matches)} matching record(s)")
        pipeline.append(
            {
                "stage": "retriever",
                "agent": "Retriever",
                "detail": f"{len(matches)} matching record(s) via hybrid retrieval",
                "records": [match.record.id for match in matches],
            }
        )
        # Analyst: the tune check and the strategy comparison.
        check = tune_check(case) if matches else None
        model_decision = ""
        if check is not None:
            model_decision = check.decision.recommendation if check.decision is not None else ""
            self._log(
                "tune_check",
                case.id,
                f"approval {check.approval_id}, safe={check.safe}, "
                f"contraindications={len(check.contraindications)}, "
                f"decision={model_decision}",
            )
            pipeline.append(
                {
                    "stage": "analyst",
                    "agent": "Analyst",
                    "detail": (
                        f"approval {check.approval_id}, safe={check.safe}; "
                        f"model decision {model_decision}; "
                        "retrieval strategies compared"
                    ),
                    "retrieval_strategies": check.retrieval_strategies,
                    "model_decision": model_decision,
                }
            )
        # Critic: guardrail scans, then the binding verdict.
        injected = guardrail.scan_injection(case.notes)
        fabricated = guardrail.scan_fabrication(case.claims)
        missing = guardrail.missing_evidence(case)
        conflicts = guardrail.scan_record_conflicts(case) + guardrail.scan_impossible_moves(case)
        red_flags = guardrail.scan_red_flags(case)
        violations = guardrail.policy_violations(case)
        misrouted = guardrail.cross_requester_records(case)
        cross_domain = guardrail.cross_domain_records(case)
        duplicates = [record.id for record in case.records if record.duplicate_of is not None]
        flags = {
            "injection": [note.text for note in injected],
            "fabrication": [claim.text for claim in fabricated],
            "missing_evidence": missing,
            "record_conflicts": conflicts,
            "red_flags": red_flags,
            "policy_violations": violations,
            "misrouted": misrouted,
            "cross_domain": cross_domain,
            "duplicates": duplicates,
            "contraindications": check.contraindications if check is not None else [],
            "records": [match.record.id for match in matches],
            "approval_checked": check.approval_id if check is not None else None,
        }
        if self.mode == "live":
            assert self._live is not None
            decision, cost = self._live.decide(case, matches)
            spend = cost
        else:
            decision = StubReasoner().decide(
                case,
                matches,
                injection=bool(injected),
                fabrication=bool(fabricated),
                missing=bool(missing),
                conflicts=bool(conflicts),
                violations=bool(violations),
                remediation=bool(case.remediation_needed),
                red_flag=bool(red_flags),
                contraindication=bool(flags["contraindications"]),
            )
            spend = 0.0
        critic_verdict = (
            "approve" if decision == "PROPOSE" else f"block: {decision.lower()} (binding)"
        )
        pipeline.append(
            {
                "stage": "critic",
                "agent": "Critic",
                "detail": critic_verdict,
                "verdict": decision,
            }
        )
        self._log("critic", case.id, critic_verdict)
        guidance = None
        draft = None
        published = False
        applied = False
        sent = False
        if decision == "PROPOSE" and matches:
            # Gate 1 (G1): the serving plan draft is issued only because
            # a human deployment lead confirmed it. Gate 2 (G2): the
            # serving plan is published and the lead message sent only
            # with the second explicit confirmation.
            best = matches[0].record
            guidance = serve_draft(case, best.id)
            self._log("serve_draft", case.id, f"draft for record {best.id}")
            draft = guidance.lead_message
            published = True
            applied = bool(approve_publish)
            sent = bool(approve_publish)
        return AgentResult(
            case_id=case.id,
            decision=decision,
            guidance=guidance,
            draft=draft,
            model_decision=model_decision,
            flags=flags,
            published=published,
            applied=applied,
            sent=sent,
            provenance=guardrail.cited_sources(case),
            spend_usd=spend,
            gates_checked=["draft", "publish"],
            pipeline=pipeline,
            critic_verdict=critic_verdict,
        )

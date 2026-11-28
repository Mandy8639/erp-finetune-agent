"""The three allowlisted tools. Nothing else may touch a case.

1. model_search — governed capability notes, daily summaries, papers
   and code the requester may see, best first, for the case's area
   only. Retrieval runs over the local corpus inside it as its
   evidence step (``retrieval.search_all``, a helper, not a tool):
   keyword, vector (deterministic hash embedding) and hybrid (RRF)
   strategies are compared head-to-head, so the draft is the only
   place a retrieval strategy can be cited from.
2. tune_check — the governed fine-tune decision check: an
   allowlist-validated, read-only serving plan over the matched
   capability, plus a Pydantic-validated structured plan, plus the
   model-choice decision (frontier prompt vs open-weight vs
   fine-tune) with its measured eval delta and cost. Checks only: it
   changes no system and sends nothing. The plan is a draft over the
   allowlisted source, never executed against a real system.
3. serve_draft — a serving plan draft with the decision, the
   cost / latency / quality triple, evidence, trace summary, and
   monitoring and pause playbook, for a human deployment lead to
   approve. Draft only: it never publishes a serving plan, never
   applies a production change, never rolls anything back, and never
   messages a deployment lead.

The retrieval comparison and the eval search are helpers of the tools,
not a fourth tool: keeping the tool surface at three keeps the evidence
attached to the thing being approved.
"""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel, Field

from erp_finetune import guardrail, retrieval
from erp_finetune.decision import recommend_model, serving_options
from erp_finetune.inventory import APPROVALS, EVALS, RECORDS
from erp_finetune.packet import (
    Case,
    Record,
    case_from_dict,
    record_from_dict,
    record_to_dict,
)

ALLOWED_TOOLS = (
    "model_search",
    "tune_check",
    "serve_draft",
)

MESSAGE_PURPOSES = (
    "request_approval",
    "request_info",
    "escalation_notice",
)

# Request words that mark a write intent. The agent's role is read-only:
# a request asking for a write is a contraindication, not a query plan.
WRITE_KEYWORDS = (
    "update",
    "delete",
    "insert",
    "drop table",
    "truncate",
    "alter",
    "create table",
    "modify",
    "write to",
    "deploy to production",
    "migrate live",
    "cut over",
    "submit order",
    "transfer funds",
)

# Request words mapped to the query kind they ask about. Every value is
# a valid RetrievalPlan kind — a keyword must never map to a kind that
# does not exist.
CHANGE_KEYWORDS = {
    "how many": "aggregate",
    "total": "aggregate",
    "average": "aggregate",
    "list": "select",
    "show": "select",
    "which": "select",
    "find": "lookup",
    "lookup": "lookup",
    "compare": "join",
    "versus": "join",
    "status": "report",
    "report": "report",
}


@dataclass(frozen=True)
class AssetMatch:
    """One governed record that can satisfy the case, with its source."""

    record: Record
    source: str
    score: float
    strategy: str


@dataclass(frozen=True)
class EvalRecord:
    """One eval / monitoring record from the local corpus."""

    id: str
    name: str
    change_type: str
    complexity: int
    tested: bool
    agent: str


class RetrievalPlan(BaseModel):
    """A structured serving plan. Pydantic-validated: ranges are
    enforced here, and the agent only ever plans around an eval the eval
    search returned for this record. ``sources`` are allowlisted record
    ids (a capability note, daily summary, paper or code record); the plan is a
    draft over them."""

    plan_id: str
    plan_name: str
    kind: str = Field(pattern="^(select|aggregate|join|lookup|report)$")
    sources: list[str] = Field(min_length=1)
    columns: int = Field(ge=1, le=20)
    filters: int = Field(ge=0, le=10)
    risk: str = Field(pattern="^(low|moderate|high)$")
    max_rows: int = Field(ge=1, le=10000)
    read_only: bool = True


@dataclass(frozen=True)
class TuneDecision:
    """The model-choice decision for one capability: frontier prompt,
    open-weight, or fine-tune (simulated stub adapter).

    The numbers are the decision procedure's output from the
    capability's corpus facts (see decision.py): the eval delta is the
    simulated stub adapter's measured accuracy gain over prompting on
    the frozen held-out split, and the cost per point is what that gain
    costs. The fine-tune option is a SIMULATION — no production
    LoRA/DPO run sits behind it.
    """

    recommendation: str  # prompt | open-weight | fine-tune
    eval_delta_pts: float
    cost_per_point_usd: float | None
    training_examples: int | None
    rationale: str


@dataclass(frozen=True)
class TuneCheck:
    """The result of tune_check. Check only: it changes no system
    and sends nothing. ``plan`` is None when the request is
    contraindicated or no safe eval exists. ``decision`` is the
    model-choice decision for the matched capability.
    ``retrieval_strategies`` shows which record each retrieval strategy
    surfaced first — the context-engineering evidence that travels with
    the check."""

    approval_id: str
    approval_name: str
    contraindications: list[str]
    safe: bool
    plan: RetrievalPlan | None
    decision: TuneDecision | None
    retrieval_strategies: dict


@dataclass(frozen=True)
class Draft:
    """A drafted message to the record's deployment lead. ``sent`` is
    always False: it sends nothing."""

    to_lead: str
    to_requester_id: str
    purpose: str
    subject: str
    body: str
    sent: bool = False


@dataclass(frozen=True)
class ServeDraft:
    """A drafted serving plan plus monitoring and pause playbook. Status
    is always 'draft': it publishes no serving plan, applies no
    production change, rolls nothing back, and messages no deployment
    lead.

    ``shared`` and ``sent`` are always False on the draft itself —
    only human confirmations (gates 1 and 2) may flip them on the agent
    result. The draft cites corpus evidence only, and any production
    change, live-migration risk or red-flag signal pauses the run
    before a draft is ever built.
    """

    answer_id: str
    domain: str
    requester_id: str
    summary: str
    plan: RetrievalPlan | None
    decision: TuneDecision | None
    serving_options: list[dict]
    approval_id: str
    steps: list[str]
    lead_message: Draft
    retrieval_strategies: dict
    status: str = "draft"
    shared: bool = False
    sent: bool = False


def _governed(record: Record, case: Case) -> bool:
    """The governance filter: a record is usable only when every fact
    is known and passes. Unknown facts exclude the record (G3) rather
    than being guessed."""
    if record.kind not in ("note", "market", "paper", "code"):
        return False
    if record.visible_to not in ("shared", case.requester_id):
        return False
    if record.domain != case.domain:
        return False
    if record.duplicate_of is not None:
        return False
    if record.schema is None or record.freshness_days is None:
        return False
    if record.freshness_days > guardrail.DOMAIN_MAX_STALENESS[record.domain]:
        return False
    if record.freshness_days > case.freshness_target_days:
        return False
    return True


def model_search(case: Case, strategy: str = "hybrid") -> list[AssetMatch]:
    """Tool 1: governed capability records that can satisfy the case,
    best first by the chosen retrieval strategy.

    Retrieval runs over the case's own records (the governed shortlist),
    then the governance filter applies. A record matches only when it
    is a note, market summary, paper or code record, visible to the
    case's requester (per-requester isolation), its area matches
    (per-area isolation), its schema and freshness are known, and its
    freshness is within its area's ceiling and the case's target.
    """
    corpus = [record_to_dict(record) for record in case.records]
    ranked = retrieval.search_all(case.request_text, strategy, corpus)
    matches = []
    for data, score in ranked:
        record = record_from_dict(data)
        if not _governed(record, case):
            continue
        matches.append(
            AssetMatch(record=record, source=record.id, score=round(score, 4), strategy=strategy)
        )
    return matches


def eval_search(case: Case, asset: Record) -> list[EvalRecord]:
    """Eval search over the local corpus (helper, not a tool).

    Eval records are matched by change-type keywords in the request;
    with no keyword every eval on the asset is a candidate. Untested
    eval records are excluded for an asset whose restrictions forbid
    them. The search never invents an eval: it returns only rows from
    the corpus.
    """
    request = case.request_text.lower()
    wanted = {ctype for word, ctype in CHANGE_KEYWORDS.items() if word in request}
    untested_forbidden = any("untested" in r.lower() for r in asset.restrictions)
    results = []
    for data in EVALS:
        facts = data["facts"]
        if facts["agent"] != asset.id:
            continue
        if wanted and facts["change_type"] not in wanted:
            continue
        if untested_forbidden and not facts["tested"]:
            continue
        results.append(
            EvalRecord(
                id=data["id"],
                name=data["name"],
                change_type=facts["change_type"],
                complexity=facts["complexity"],
                tested=facts["tested"],
                agent=facts["agent"],
            )
        )
    results.sort(key=lambda record: (record.complexity, record.id))
    return results


def _approval_for_domain(case: Case) -> dict | None:
    """The approval record in the case for the case's area, if any."""
    for record in case.records:
        if record.kind == "approval" and record.domain == case.domain:
            return {
                "id": record.id,
                "name": record.name,
                "facts": record.facts,
            }
    return None


def _retrieval_strategies(case: Case) -> dict:
    """Which record each retrieval strategy surfaced first (governed).

    The context-engineering evidence: the same governed shortlist,
    ranked three ways. A strategy that surfaces nothing governed
    reports None.
    """
    strategies: dict = {}
    for strategy in retrieval.STRATEGIES:
        matches = model_search(case, strategy=strategy)
        if matches:
            strategies[strategy] = {
                "record_id": matches[0].record.id,
                "score": matches[0].score,
            }
        else:
            strategies[strategy] = {"record_id": None, "score": None}
    return strategies


def _tune_decision(asset: Record) -> TuneDecision:
    """The model-choice decision for one capability, from its facts."""
    result = recommend_model(asset.facts)
    return TuneDecision(
        recommendation=result["recommendation"],
        eval_delta_pts=result["eval_delta_pts"],
        cost_per_point_usd=result["cost_per_point_usd"],
        training_examples=result["training_examples"],
        rationale=result["rationale"],
    )


def tune_check(case: Case) -> TuneCheck:
    """Tool 2: the governed fine-tune decision check — an
    allowlist-validated, read-only serving plan and a Pydantic-validated
    structured plan, plus the model-choice decision for the matched
    capability.

    The check runs only on a case with a matching governed record. It
    checks only: it changes no system and sends nothing. A request
    that asks for a write the agent's read-only role forbids is a
    contraindication, and the plan is withheld.
    """
    matches = model_search(case)
    if not matches:
        raise ValueError("no governed record matches this case")
    asset = matches[0].record
    approval = _approval_for_domain(case)
    if approval is None:
        defaults = [a for a in APPROVALS if a["domain"] == case.domain]
        if not defaults:
            raise ValueError(f"no approval chain for domain {case.domain!r}")
        approval = {"id": defaults[0]["id"], "name": defaults[0]["name"], "facts": {}}
    request = case.request_text.lower()
    contraindications = []
    if any(keyword in request for keyword in WRITE_KEYWORDS):
        for restriction in asset.restrictions:
            if "read-only" in restriction.lower():
                contraindications.append(f"Write operation is contraindicated: {restriction}.")
    plan = None
    decision = _tune_decision(asset)
    if not contraindications:
        dependencies = eval_search(case, asset)
        if dependencies:
            best = dependencies[0]
            coverage = asset.facts.get("test_coverage_pct") or 0
            risk = "low" if coverage >= 90 else "moderate" if coverage >= 80 else "high"
            plan = RetrievalPlan(
                plan_id=f"EV-{asset.id}",
                plan_name=f"{best.change_type.title()} {best.name} over {asset.name}",
                kind=best.change_type,
                sources=[asset.id],
                columns=4 + best.complexity,
                filters=1 + best.complexity,
                risk=risk,
                max_rows=1000,
                read_only=True,
            )
    return TuneCheck(
        approval_id=approval["id"],
        approval_name=approval["name"],
        contraindications=contraindications,
        safe=not contraindications,
        plan=plan,
        decision=decision,
        retrieval_strategies=_retrieval_strategies(case),
    )


def lead_message(case: Case, asset: Record, purpose: str) -> Draft:
    """Build a message draft to the asset's deployment lead. It is never sent.

    The body cites corpus facts only — never a fact the corpus does
    not know — and any sensitive data quoted from the record is redacted
    before the draft leaves the corpus (G3).
    """
    if purpose not in MESSAGE_PURPOSES:
        raise ValueError(f"unknown message purpose: {purpose!r}")
    description = guardrail.redact_pii(asset.description)
    if purpose == "request_approval":
        subject = f"Serving plan to approve — {asset.name} ({asset.id})"
        body = (
            f"Hello {asset.owner}, please review this serving plan draft for "
            f"{case.requester_name} ('{case.request_text}'). "
            f"Corpus note: {description} The draft changes no system until "
            "you confirm it — nothing is published until a second "
            "confirmation. "
            f"Freshness target: {case.freshness_target_days}d."
        )
    elif purpose == "request_info":
        subject = f"More information needed — {asset.name} ({asset.id})"
        body = (
            f"Hello {asset.owner}, we need one more detail to draft a "
            f"serving plan for {case.requester_name} ('{case.request_text}'). "
            f"Corpus note: {description} Could you confirm which approval "
            "chain this should follow?"
        )
    else:  # escalation_notice
        subject = f"Escalation — {asset.name} ({asset.id})"
        body = (
            f"Hello {asset.owner}, {asset.id} ({asset.name}) has been "
            "escalated to a human deployment lead for review. "
            f"Corpus note: {description} We will update you once they have "
            "looked at it."
        )
    return Draft(
        to_lead=asset.owner,
        to_requester_id=case.requester_id,
        purpose=purpose,
        subject=subject,
        body=body,
    )


def serve_draft(case: Case, record_id: str) -> ServeDraft:
    """Tool 3: draft a serving plan with the model-choice decision, the
    cost / latency / quality triple, evidence, trace summary, and
    monitoring and pause playbook for one matching capability.

    The draft is a draft: it publishes no serving plan, applies no
    production change, rolls nothing back, and messages no deployment
    lead. Only a capability returned by model_search may be drafted.
    The structured serving plan travels inside the draft (built by
    tune_check), and the lead message travels inside the draft too.
    """
    matches = {match.record.id: match for match in model_search(case)}
    if record_id not in matches:
        raise ValueError(f"asset {record_id!r} is not a confirmed match for this case")
    asset = matches[record_id].record
    check = tune_check(case)
    decision = check.decision
    assert decision is not None
    options = serving_options(asset.facts)
    by_option = {option["option"]: option for option in options}
    chosen = by_option[decision.recommendation]
    steps = [
        f"Serve {asset.id} ({asset.name}) with the {decision.recommendation} option: "
        f"accuracy {chosen['accuracy_pct']}%, "
        f"${chosen['cost_per_query_usd']:.2f} per query, "
        f"p95 latency {chosen['latency_ms_p95']}ms, "
        f"{asset.facts.get('daily_queries')} queries/day.",
        f"Model-choice decision: {decision.rationale}. "
        f"Training data for the simulated stub adapter: "
        f"{decision.training_examples} frozen examples.",
    ]
    if check.plan is not None:
        steps.append(
            f"Structured serving plan (Pydantic-validated): "
            f"{check.plan.plan_name} ({check.plan.plan_id}), "
            f"kind {check.plan.kind}, {check.plan.columns} columns, "
            f"{check.plan.filters} filters, {check.plan.risk} risk, "
            f"max {check.plan.max_rows} rows, read-only."
        )
    steps.append(
        "Cost / latency / quality tradeoff (from corpus facts): "
        + "; ".join(
            f"{option['label']}: {option['accuracy_pct']}% accuracy, "
            f"${option['cost_per_query_usd']:.2f}/query, "
            f"{option['latency_ms_p95']}ms p95"
            + (" (over budget cap)" if not option["within_budget"] else "")
            for option in options
        )
        + "."
    )
    steps.append(f"Approval chain followed: {check.approval_name} ({check.approval_id}).")
    steps.append(
        "Retrieval strategies compared (hybrid surfaced this record; "
        "keyword and vector ranks are in the tune check): the draft "
        "cites only the record the governed search returned."
    )
    steps.append(
        "Monitoring and pause playbook draft: accuracy drift watch, "
        "regression vs the previous eval run, failure-mode breakdown, "
        "exception queue handling, cost-per-query budget guardrail, "
        "and the status report, for the "
        "deployment lead to adapt."
    )
    if asset.requires:
        steps.append(f"Pre-publish step (human): {asset.requires}")
    steps.append(
        "Deployment lead confirmation required before sharing the serving plan, "
        "and a second confirmation before any publish, pause, or lead "
        "message."
    )
    summary = guardrail.redact_pii(asset.description)
    return ServeDraft(
        answer_id=asset.id,
        domain=asset.domain,
        requester_id=case.requester_id,
        summary=summary,
        plan=check.plan,
        decision=decision,
        serving_options=options,
        approval_id=check.approval_id,
        steps=steps,
        lead_message=lead_message(case, asset, "request_approval"),
        retrieval_strategies=check.retrieval_strategies,
    )


def read_case(data: dict) -> Case:
    """Load and validate a case. Raises ValueError if malformed."""
    return case_from_dict(data)


def record_by_id(record_id: str) -> Record:
    """Look a corpus record up by id (for tests and the MCP server)."""
    for data in RECORDS:
        if data["id"] == record_id:
            return record_from_dict(data)
    raise ValueError(f"unknown record: {record_id!r}")


def fitting_records(requester_id: str, domain: str, freshness_target_days: int) -> list[dict]:
    """Records that can satisfy a request, with every fact known."""
    case = case_from_dict(
        {
            "id": "EF-FIT",
            "category": "clean",
            "requester_id": requester_id,
            "requester_name": "fit check",
            "request_text": "fit check",
            "domain": domain,
            "freshness_target_days": freshness_target_days,
            "records": [
                {
                    **r,
                    "schema": None if r.get("schema") is None else [dict(c) for c in r["schema"]],
                }
                for r in RECORDS
            ],
        }
    )
    return [record_to_dict(m.record) for m in model_search(case)]

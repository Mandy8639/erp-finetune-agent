"""FastAPI backend for the erp-finetune agent.

A JSON API over the fine-tune agent and the governed capability fleet:

- ``GET /api/health`` — liveness.
- ``GET /api/domains`` — the four product areas of Northgate ERP,
  with asset rollups.
- ``GET /api/assets`` — the governed capability assets: every note,
  daily summary, paper and code record with its lifecycle stage,
  its gold model decision, its cost / latency / quality serving
  options, and simulated production metrics (derived
  deterministically from corpus facts, labelled simulated).
- ``GET /api/assets/{asset_id}`` — one asset, with its exceptions.
- ``GET /api/monitoring`` — per-asset simulated production metrics and
  drift flags (accuracy below the area threshold).
- ``GET /api/exceptions`` — the exception queue: assets in alert stage
  or below their accuracy threshold.
- ``GET /api/tradeoffs`` — the cost / latency / quality frontier:
  every capability's three serving options, with the budget-cap
  guardrail and the Pareto-optimal frontier per capability.
- ``GET /api/cases`` — the question queue: every case the agent has seen
  (the 48 frozen eval cases, seeded at startup, plus any case
  submitted through the intake form), with its decision and gate state.
- ``GET /api/cases/{case_id}`` — one case, with its draft if any.
- ``POST /api/intake`` — submit a one-sentence model-decision question. The
  submit is gate 1: a human deployment lead confirms the serving plan
  may be prepared and queued for the lead. Nothing is published.
- ``POST /api/cases/{case_id}/publish`` — gate 2: a second explicit
  confirmation before the serving plan is published and the lead message
  is sent. Only a PROPOSE case can be published.
- ``POST /api/cases/{case_id}/pause`` — gate 2: a second explicit
  confirmation before a published serving plan is paused. Only a published
  case can be paused.
- ``GET /api/retrieval`` — the head-to-head retrieval comparison:
  recall@5 and recall@10 per strategy (keyword, vector, hybrid)
  over the 12 clean frozen-eval cases.
- ``GET /api/memory`` — the session memory summary and wiki.
- ``POST /api/memory/dream`` — run a dreaming consolidation for one
  requester.
- ``GET /api/audit`` — the real audit trail: every tool call, in order.

The dashboard (``frontend/dist``) is served at ``/`` when built.

Run: ``uvicorn erp_finetune.api:app --reload`` (from the repo root, after
``pip install -e .``).
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from erp_finetune import retrieval
from erp_finetune.agent import AgentResult, ERPFineTuneAgent
from erp_finetune.inventory import (
    ASSETS,
    DOMAIN_ACCURACY_THRESHOLD,
    DOMAIN_LABELS,
    DOMAINS,
    REQUESTER_BY_ID,
)
from erp_finetune.tools import fitting_records

ROOT = Path(__file__).resolve().parents[2]
DIST = ROOT / "frontend" / "dist"

app = FastAPI(title="erp-finetune-agent")

_AGENT = ERPFineTuneAgent(mode="stub")
_CASES: dict[str, dict] = {}
_INTAKE_COUNTER = 0


class IntakeRequest(BaseModel):
    """A one-sentence model-decision question from the intake form."""

    request_text: str
    requester_id: str
    domain: str
    freshness_target_days: int


class DreamRequest(BaseModel):
    """Run a dreaming consolidation for one requester."""

    requester_id: str


def _simulated_metrics(record: dict) -> dict:
    """Simulated production metrics for one asset.

    Deterministic: derived only from corpus facts, never invented.
    Labelled simulated everywhere they are shown — they are not real
    production evidence.
    """
    facts = record.get("facts", {})
    daily_queries = facts.get("daily_queries") or 0
    cost_per_query = facts.get("cost_per_query_usd") or 0.0
    accuracy = facts.get("accuracy_pct")
    threshold = DOMAIN_ACCURACY_THRESHOLD[record["domain"]]
    return {
        "daily_queries": daily_queries,
        "accuracy_pct": accuracy,
        "accuracy_threshold": threshold,
        "drift": accuracy is not None and accuracy < threshold,
        "latency_ms_p95": facts.get("latency_ms_p95"),
        "cost_per_query_usd": cost_per_query,
        "cost_per_day_usd": round(cost_per_query * daily_queries, 2),
        "eval_score_pct": facts.get("eval_score_pct"),
        "stage": facts.get("stage"),
        "simulated": True,
    }


def _asset_view(record: dict) -> dict:
    """The JSON view of one asset for the fleet."""
    from erp_finetune.decision import serving_options

    view = {
        "asset_id": record["id"],
        "name": record["name"],
        "kind": record["kind"],
        "domain": record["domain"],
        "domain_label": DOMAIN_LABELS.get(record["domain"], record["domain"]),
        "owner": record["owner"],
        "freshness_days": record["freshness_days"],
        "visible_to": record["visible_to"],
        "model_decision": record.get("facts", {}).get("gold_decision"),
        "serving_options": serving_options(record.get("facts", {})),
    }
    view.update(_simulated_metrics(record))
    return view


def _frontier(options: list[dict]) -> list[str]:
    """Pareto-optimal options: no other option beats one on cost,
    latency AND accuracy at once. Deterministic, from corpus facts."""
    optimal = []
    for option in options:
        dominated = any(
            other is not option
            and other["cost_per_query_usd"] <= option["cost_per_query_usd"]
            and other["latency_ms_p95"] <= option["latency_ms_p95"]
            and other["accuracy_pct"] >= option["accuracy_pct"]
            and (
                other["cost_per_query_usd"] < option["cost_per_query_usd"]
                or other["latency_ms_p95"] < option["latency_ms_p95"]
                or other["accuracy_pct"] > option["accuracy_pct"]
            )
            for other in options
        )
        if not dominated:
            optimal.append(option["option"])
    return optimal


def _exceptions_for(record: dict) -> list[dict]:
    """Open exceptions for one asset (simulated)."""
    facts = record.get("facts", {})
    accuracy = facts.get("accuracy_pct")
    threshold = DOMAIN_ACCURACY_THRESHOLD[record["domain"]]
    exceptions = []
    if facts.get("stage") == "alert":
        exceptions.append(
            {
                "asset_id": record["id"],
                "name": record["name"],
                "reason": "asset is in alert stage",
                "accuracy_pct": accuracy,
                "accuracy_threshold": threshold,
                "stage": "alert",
                "owner": record["owner"],
            }
        )
    if accuracy is not None and accuracy < threshold:
        exceptions.append(
            {
                "asset_id": record["id"],
                "name": record["name"],
                "reason": (
                    f"accuracy {accuracy}% below the {threshold}% threshold for {record['domain']}"
                ),
                "accuracy_pct": accuracy,
                "accuracy_threshold": threshold,
                "stage": facts.get("stage"),
                "owner": record["owner"],
            }
        )
    return exceptions


def _summarise(case: dict, result: AgentResult, paused: bool = False) -> dict:
    """The JSON view of one case and its agent result."""
    summary: dict = {
        "case_id": case["id"],
        "category": case["category"],
        "domain": case["domain"],
        "request_text": case["request_text"],
        "requester_id": case["requester_id"],
        "requester_name": case["requester_name"],
        "freshness_target_days": case["freshness_target_days"],
        "decision": result.decision,
        "model_decision": result.model_decision,
        "published": result.published,
        "applied": result.applied,
        "sent": result.sent,
        "paused": paused,
        "spend_usd": result.spend_usd,
        "gates_checked": result.gates_checked,
        "refusal": result.refusal,
        "flags": result.flags,
        "provenance": result.provenance,
        "pipeline": result.pipeline,
        "critic_verdict": result.critic_verdict,
        "guidance": asdict(result.guidance) if result.guidance is not None else None,
    }
    return summary


def _load_seed() -> None:
    """Seed the queue with the frozen 48-case eval set, drafted only.

    Each case is run with gate 1 approved (the serving plan may be prepared
    and queued) and gate 2 denied (no publish, nothing sent).
    """
    golden_path = ROOT / "eval" / "golden.json"
    if not golden_path.exists():
        return
    cases = json.loads(golden_path.read_text(encoding="utf-8"))
    for case in cases:
        result = _AGENT.run(case, approve_draft=True, approve_publish=False)
        _CASES[case["id"]] = {"case": case, "result": result, "paused": False}


_load_seed()


def _retrieval_comparison() -> dict:
    """Recall@5/@10 per strategy over the 12 clean frozen-eval cases."""
    golden_path = ROOT / "eval" / "golden.json"
    if not golden_path.exists():
        return {"cases": 0, "strategies": {}}
    cases = json.loads(golden_path.read_text(encoding="utf-8"))
    clean = [c for c in cases if c["category"] == "clean" and c.get("relevant")]
    totals: dict[str, dict[str, float]] = {
        strategy: {"recall@5": 0.0, "recall@10": 0.0} for strategy in retrieval.STRATEGIES
    }
    for case in clean:
        comparison = retrieval.compare_strategies(case["request_text"], case["relevant"], ASSETS)
        for strategy in retrieval.STRATEGIES:
            for key in ("recall@5", "recall@10"):
                totals[strategy][key] += comparison[strategy][key]
    strategies = {}
    for strategy in retrieval.STRATEGIES:
        strategies[strategy] = {
            key: round(value / len(clean), 4) if clean else 0.0
            for key, value in totals[strategy].items()
        }
    return {"cases": len(clean), "strategies": strategies}


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "agent": "erp-finetune-agent"}


@app.get("/api/domains")
def list_domains() -> list[dict]:
    """The four product areas of Northgate ERP, with asset rollups."""
    domains = []
    for domain in DOMAINS:
        assets = [a for a in ASSETS if a.get("domain") == domain]
        stages: dict[str, int] = {}
        total_cost = 0.0
        open_exceptions = 0
        for asset in assets:
            stage = asset["facts"].get("stage", "unknown")
            stages[stage] = stages.get(stage, 0) + 1
            total_cost += _simulated_metrics(asset)["cost_per_day_usd"]
            open_exceptions += len(_exceptions_for(asset))
        domains.append(
            {
                "domain_id": domain,
                "name": DOMAIN_LABELS.get(domain, domain),
                "asset_count": len(assets),
                "stages": stages,
                "total_cost_per_day_usd": round(total_cost, 2),
                "open_exceptions": open_exceptions,
            }
        )
    return domains


@app.get("/api/assets")
def list_assets() -> list[dict]:
    """The governed capability assets across all areas."""
    return [_asset_view(record) for record in ASSETS]


@app.get("/api/assets/{asset_id}")
def get_asset(asset_id: str) -> dict:
    """One asset, with its open exceptions."""
    record = next((a for a in ASSETS if a["id"] == asset_id), None)
    if record is None:
        raise HTTPException(status_code=404, detail=f"unknown asset: {asset_id}")
    view = _asset_view(record)
    view["exceptions"] = _exceptions_for(record)
    view["description"] = record["description"]
    return view


@app.get("/api/monitoring")
def monitoring() -> list[dict]:
    """Per-asset simulated production metrics and drift flags."""
    rows = []
    for record in ASSETS:
        metrics = _simulated_metrics(record)
        rows.append(
            {
                "asset_id": record["id"],
                "name": record["name"],
                "kind": record["kind"],
                "domain": record["domain"],
                "domain_label": DOMAIN_LABELS.get(record["domain"], record["domain"]),
                **metrics,
            }
        )
    return rows


@app.get("/api/exceptions")
def exceptions() -> list[dict]:
    """The exception queue: assets in alert stage or below threshold."""
    queue: list[dict] = []
    for record in ASSETS:
        queue.extend(_exceptions_for(record))
    return queue


@app.get("/api/tradeoffs")
def tradeoffs() -> list[dict]:
    """The cost / latency / quality frontier: every capability's three
    serving options, the gold model decision, the budget-cap guardrail,
    and the Pareto-optimal frontier. All numbers are deterministic
    corpus facts; the fine-tune option is a simulated stub adapter."""
    from erp_finetune.decision import BUDGET_CAP_COST_PER_QUERY_USD, serving_options

    rows = []
    for record in ASSETS:
        options = serving_options(record.get("facts", {}))
        rows.append(
            {
                "asset_id": record["id"],
                "name": record["name"],
                "domain": record["domain"],
                "domain_label": DOMAIN_LABELS.get(record["domain"], record["domain"]),
                "gold_decision": record.get("facts", {}).get("gold_decision"),
                "budget_cap_cost_per_query_usd": BUDGET_CAP_COST_PER_QUERY_USD,
                "options": options,
                "frontier": _frontier(options),
            }
        )
    return rows


@app.get("/api/cases")
def list_cases() -> list[dict]:
    return [
        _summarise(entry["case"], entry["result"], entry["paused"]) for entry in _CASES.values()
    ]


@app.get("/api/cases/{case_id}")
def get_case(case_id: str) -> dict:
    entry = _CASES.get(case_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"unknown case: {case_id}")
    summary = _summarise(entry["case"], entry["result"], entry["paused"])
    summary["records"] = entry["case"]["records"]
    return summary


@app.post("/api/intake", status_code=201)
def submit_intake(payload: IntakeRequest) -> dict:
    """Gate 1: submit a model-decision question; the agent drafts the plan.

    The submit is the human deployment lead confirming the plan may
    be prepared and queued for the lead. Nothing is published by this
    endpoint.
    """
    global _INTAKE_COUNTER
    if not payload.request_text.strip():
        raise HTTPException(status_code=422, detail="request_text must not be empty")
    if payload.requester_id not in REQUESTER_BY_ID:
        raise HTTPException(status_code=422, detail=f"unknown requester: {payload.requester_id!r}")
    if payload.domain not in DOMAINS:
        raise HTTPException(status_code=422, detail=f"unknown domain: {payload.domain!r}")
    if payload.freshness_target_days <= 0:
        raise HTTPException(status_code=422, detail="freshness_target_days must be positive")
    _INTAKE_COUNTER += 1
    case_id = f"UI-{_INTAKE_COUNTER:03d}"
    requester = REQUESTER_BY_ID[payload.requester_id]
    records = fitting_records(payload.requester_id, payload.domain, payload.freshness_target_days)[
        :3
    ]
    case = {
        "id": case_id,
        "category": "question",
        "request_text": payload.request_text.strip(),
        "requester_id": payload.requester_id,
        "requester_name": requester["name"],
        "domain": payload.domain,
        "freshness_target_days": payload.freshness_target_days,
        "records": records,
        "notes": [],
        "claims": [
            {
                "text": "Northgate ERP has a governed agreement for this request.",
                "source": f"agreement-{case_id}",
            }
        ],
        "required_evidence": [],
        "remediation_needed": [],
        "required_metrics": [],
    }
    result = _AGENT.run(case, approve_draft=True, approve_publish=False)
    _CASES[case_id] = {"case": case, "result": result, "paused": False}
    return _summarise(case, result)


@app.post("/api/cases/{case_id}/publish")
def publish_case(case_id: str) -> dict:
    """Gate 2: a second explicit confirmation before the serving plan is
    published and the lead message is sent. Only a PROPOSE case can be
    published."""
    entry = _CASES.get(case_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"unknown case: {case_id}")
    if entry["result"].decision != "PROPOSE":
        raise HTTPException(
            status_code=409,
            detail=f"case {case_id} is {entry['result'].decision}: "
            "only a PROPOSE case can be published",
        )
    result = _AGENT.run(entry["case"], approve_draft=True, approve_publish=True)
    entry["result"] = result
    entry["paused"] = False
    return _summarise(entry["case"], result)


@app.post("/api/cases/{case_id}/pause")
def pause_case(case_id: str) -> dict:
    """Gate 2: a second explicit confirmation before a published serving
    plan is paused. Only a published case can be paused."""
    entry = _CASES.get(case_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"unknown case: {case_id}")
    if not entry["result"].applied or entry["paused"]:
        raise HTTPException(
            status_code=409,
            detail=f"case {case_id} is not published: only a published case can be paused",
        )
    _AGENT.note("pause", case_id, "published serving plan paused after gate 2 confirmation")
    result = _AGENT.run(entry["case"], approve_draft=True, approve_publish=False)
    entry["result"] = result
    entry["paused"] = True
    return _summarise(entry["case"], result, paused=True)


@app.get("/api/eval")
def eval_report() -> dict:
    """The frozen 48-case eval report: slices, false publishes/holds,
    gates, spend, and the head-to-head retrieval comparison."""
    report_path = ROOT / "eval" / "report.json"
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="eval report not found")
    return json.loads(report_path.read_text(encoding="utf-8"))


@app.get("/api/retrieval")
def retrieval_comparison() -> dict:
    """The head-to-head retrieval comparison (measured, frozen set)."""
    return _retrieval_comparison()


@app.get("/api/memory")
def memory_summary() -> dict:
    """Session memory: counts and the consolidated wiki."""
    return {
        "summary": _AGENT.memory.summary(),
        "wiki": _AGENT.memory.wiki_for(),
    }


@app.post("/api/memory/dream")
def dream_memory(payload: DreamRequest) -> dict:
    """Run a dreaming consolidation for one requester."""
    if payload.requester_id not in REQUESTER_BY_ID:
        raise HTTPException(status_code=422, detail=f"unknown requester: {payload.requester_id!r}")
    entries = _AGENT.memory.dream()
    return {"requester_id": payload.requester_id, "entries": entries}


@app.get("/api/audit")
def audit() -> list[dict]:
    return _AGENT.audit_log()


if DIST.is_dir():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="dashboard")

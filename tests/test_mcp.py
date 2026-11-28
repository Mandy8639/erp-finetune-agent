"""MCP tests: exactly three tools, server name, draft-only behaviour."""

from __future__ import annotations

import asyncio

import pytest

from erp_finetune import mcp_server
from erp_finetune.mcp_server import serve_draft, tune_check, model_search
from tests.conftest import record


def _case():
    return {
        "id": "EF-TM",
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


def test_server_has_exactly_three_tools():
    from fastmcp import Client

    async def _list():
        async with Client(mcp_server.mcp) as client:
            return await client.list_tools()

    tools = asyncio.run(_list())
    names = sorted(tool.name for tool in tools)
    assert names == ["model_search", "serve_draft", "tune_check"]


def test_server_name():
    assert mcp_server.mcp.name == "erp-finetune-agent"


def test_model_search_tool_returns_governed_matches():
    result = model_search(_case())
    assert result["case_id"] == "EF-TM"
    assert result["strategy"] == "hybrid"
    assert [m["record_id"] for m in result["matches"]] == ["RN-SA-01"]
    assert result["matches"][0]["source"] == "RN-SA-01"


def test_model_search_tool_strategy_kwarg():
    result = model_search(_case(), strategy="keyword")
    assert result["strategy"] == "keyword"
    assert [m["record_id"] for m in result["matches"]] == ["RN-SA-01"]


def test_tune_check_tool_returns_plan_and_strategies():
    result = tune_check(_case())
    assert result["approval_id"] == "AP-SA"
    assert result["safe"] is True
    assert result["contraindications"] == []
    assert result["plan"] is not None
    assert result["plan"]["read_only"] is True
    assert set(result["retrieval_strategies"]) == {"keyword", "vector", "hybrid"}


def test_serve_draft_tool_is_draft_only():
    result = serve_draft(_case(), "RN-SA-01")
    assert result["status"] == "draft"
    assert result["shared"] is False
    assert result["sent"] is False
    assert result["lead_message"]["sent"] is False
    assert "quote turnaround" in result["summary"]
    with pytest.raises(ValueError, match="not a confirmed match"):
        serve_draft(_case(), "RN-XX-99")

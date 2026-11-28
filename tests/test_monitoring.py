"""Monitoring tests: simulated production metrics, drift, exceptions, memory, audit."""

from __future__ import annotations


def test_monitoring_rows_are_simulated_and_labelled(client):
    response = client.get("/api/monitoring")
    assert response.status_code == 200
    rows = response.json()
    assert len(rows) == 105
    assert all(row["simulated"] is True for row in rows)
    assert all(isinstance(row["drift"], bool) for row in rows)
    first = next(row for row in rows if row["asset_id"] == "RN-SA-01")
    assert first["accuracy_threshold"] == 90
    assert first["cost_per_day_usd"] == round(
        first["cost_per_query_usd"] * first["daily_queries"], 2
    )


def test_drift_flags_below_threshold_assets(client):
    rows = client.get("/api/monitoring").json()
    drifted = [row for row in rows if row["drift"]]
    assert drifted, "at least one asset should be below its area threshold"
    for row in drifted:
        assert row["accuracy_pct"] < row["accuracy_threshold"]


def test_exceptions_queue(client):
    response = client.get("/api/exceptions")
    assert response.status_code == 200
    queue = response.json()
    assert queue, "the exception queue should not be empty on the synthetic corpus"
    assert all("reason" in entry for entry in queue)
    assert all("accuracy_threshold" in entry for entry in queue)


def test_domain_rollups_sum_to_assets(client):
    domains = client.get("/api/domains").json()
    assert sum(d["asset_count"] for d in domains) == 105
    sales = next(d for d in domains if d["domain_id"] == "sales")
    assert sales["asset_count"] == 27
    assert sales["total_cost_per_day_usd"] > 0


def test_memory_summary_and_dream(client):
    summary = client.get("/api/memory").json()
    # 48 seeded cases, plus any intake runs other tests made: at least 48.
    assert summary["summary"]["notes"] >= 48
    assert summary["summary"]["requesters"] == 4
    dreamed = client.post("/api/memory/dream", json={"requester_id": "REQ-01"})
    assert dreamed.status_code == 200
    assert isinstance(dreamed.json()["entries"], list)
    assert client.post("/api/memory/dream", json={"requester_id": "REQ-99"}).status_code == 422


def test_audit_trail_is_real(client):
    audit = client.get("/api/audit").json()
    assert audit, "the seeded 48 cases should have left tool calls behind"
    tools = {entry["tool"] for entry in audit}
    assert {"model_search", "tune_check", "critic", "serve_draft"} <= tools
    assert [entry["seq"] for entry in audit] == list(range(1, len(audit) + 1))

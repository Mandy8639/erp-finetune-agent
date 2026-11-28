"""Shared fixtures: the frozen golden set and a fresh stub agent."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from erp_finetune.agent import ERPFineTuneAgent
from erp_finetune.api import app as api_app
from erp_finetune.inventory import BY_ID

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def golden_cases() -> list[dict]:
    return json.loads((ROOT / "eval" / "golden.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def case_by_id(golden_cases) -> dict[str, dict]:
    return {case["id"]: copy.deepcopy(case) for case in golden_cases}


@pytest.fixture()
def agent() -> ERPFineTuneAgent:
    return ERPFineTuneAgent(mode="stub")


@pytest.fixture(scope="session")
def client() -> TestClient:
    return TestClient(api_app)


def record(record_id: str) -> dict:
    """A deep copy of one corpus record, as a case record."""
    return copy.deepcopy(BY_ID[record_id])

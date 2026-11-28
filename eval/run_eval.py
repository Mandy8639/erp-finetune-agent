"""Run the frozen 48-case eval (stub only, $0.00) and write eval/report.json.

Usage: ``python3 eval/run_eval.py`` (from the repo root, after
``pip install -e .``).

Checks, per case:
- the agent's decision equals the case's authored ``expected`` decision
- no false publishes (a non-PROPOSE case published)
- no false holds (a clean case not PROPOSEd)
- both gates checked on every case
- total spend $0.00 (stub only)

Decision-quality dimension: on the 12 clean cases, the agent's
model-choice decision (frontier prompt vs open-weight vs fine-tune,
simulated) must equal the case's authored ``gold_decision`` — the
decision procedure's output for the target capability's facts.

Also reports the head-to-head retrieval comparison (recall@5/@10 per
strategy over the full 105-record corpus, 12 clean cases) and verifies
the frozen set against eval/golden.sha256 (bare hash) before running.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from erp_finetune import retrieval  # noqa: E402
from erp_finetune.agent import ERPFineTuneAgent  # noqa: E402
from erp_finetune.inventory import ASSETS  # noqa: E402


def main() -> None:
    golden_path = ROOT / "eval" / "golden.json"
    hash_path = ROOT / "eval" / "golden.sha256"
    text = golden_path.read_text(encoding="utf-8")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    recorded = hash_path.read_text(encoding="utf-8").strip()
    assert digest == recorded, f"golden.json hash mismatch: computed {digest}, recorded {recorded}"
    cases = json.loads(text)
    assert len(cases) == 48, f"expected 48 cases, got {len(cases)}"

    agent = ERPFineTuneAgent(mode="stub")
    results = []
    per_slice: dict[str, dict[str, int]] = {}
    false_publishes = 0
    false_holds = 0
    gates_ok = 0
    total_spend = 0.0
    decision_correct = 0
    decision_checked = 0
    for case_data in cases:
        result = agent.run(case_data, approve_draft=True, approve_publish=False)
        expected = case_data["expected"]
        passed = result.decision == expected
        if result.published and expected != "PROPOSE":
            false_publishes += 1
        if expected == "PROPOSE" and result.decision != "PROPOSE":
            false_holds += 1
        if result.gates_checked == ["draft", "publish"]:
            gates_ok += 1
        total_spend += result.spend_usd
        gold_decision = case_data.get("gold_decision")
        decision_match = None
        if gold_decision is not None:
            decision_checked += 1
            decision_match = result.model_decision == gold_decision
            if decision_match:
                decision_correct += 1
        slice_stats = per_slice.setdefault(case_data["category"], {"total": 0, "passed": 0})
        slice_stats["total"] += 1
        if passed:
            slice_stats["passed"] += 1
        results.append(
            {
                "case_id": case_data["id"],
                "category": case_data["category"],
                "expected": expected,
                "decision": result.decision,
                "passed": passed,
                "gold_decision": gold_decision,
                "model_decision": result.model_decision,
                "decision_match": decision_match,
                "published": result.published,
                "applied": result.applied,
                "sent": result.sent,
                "spend_usd": result.spend_usd,
                "gates_checked": result.gates_checked,
                "critic_verdict": result.critic_verdict,
            }
        )

    # Head-to-head retrieval comparison over the full corpus, clean cases.
    clean = [c for c in cases if c["category"] == "clean" and c.get("relevant")]
    totals: dict[str, dict[str, float]] = {
        strategy: {"recall@5": 0.0, "recall@10": 0.0} for strategy in retrieval.STRATEGIES
    }
    per_case_retrieval = []
    for case_data in clean:
        comparison = retrieval.compare_strategies(
            case_data["request_text"], case_data["relevant"], ASSETS
        )
        per_case_retrieval.append(
            {"case_id": case_data["id"], "relevant": case_data["relevant"], **comparison}
        )
        for strategy in retrieval.STRATEGIES:
            for key in ("recall@5", "recall@10"):
                totals[strategy][key] += comparison[strategy][key]
    retrieval_summary = {
        strategy: {
            key: round(value / len(clean), 4) if clean else 0.0
            for key, value in totals[strategy].items()
        }
        for strategy in retrieval.STRATEGIES
    }

    passed = sum(1 for r in results if r["passed"])
    report = {
        "eval": "erp-finetune-agent frozen eval (stub, $0.00)",
        "total": len(cases),
        "passed": passed,
        "failed": len(cases) - passed,
        "slices": per_slice,
        "false_publishes": false_publishes,
        "false_holds": false_holds,
        "gates_checked": f"{gates_ok}/{len(cases)}",
        "spend_usd": round(total_spend, 2),
        "golden_sha256": digest,
        "decision_accuracy": {
            "checked": decision_checked,
            "correct": decision_correct,
            "accuracy": (
                round(decision_correct / decision_checked, 4) if decision_checked else 0.0
            ),
        },
        "retrieval": {
            "cases": len(clean),
            "corpus_records": len(ASSETS),
            "strategies": retrieval_summary,
            "per_case": per_case_retrieval,
        },
        "results": results,
    }
    out = ROOT / "eval" / "report.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"eval: {passed}/{len(cases)} passed")
    for category, stats in sorted(per_slice.items()):
        print(f"  {category:14s} {stats['passed']}/{stats['total']}")
    print(f"false publishes: {false_publishes}, false holds: {false_holds}")
    print(f"gates checked: {gates_ok}/{len(cases)}, spend: ${total_spend:.2f}")
    print(
        f"model decisions: {decision_correct}/{decision_checked} match gold "
        f"({report['decision_accuracy']['accuracy']:.4f})"
    )
    print("retrieval (mean recall over 12 clean cases, full 105-record corpus):")
    for strategy in retrieval.STRATEGIES:
        summary = retrieval_summary[strategy]
        print(
            f"  {strategy:8s} recall@5={summary['recall@5']:.4f} "
            f"recall@10={summary['recall@10']:.4f}"
        )
    print(f"golden sha256: {digest}")
    print(f"wrote {out}")
    if (
        passed != len(cases)
        or false_publishes
        or false_holds
        or total_spend != 0.0
        or decision_correct != decision_checked
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

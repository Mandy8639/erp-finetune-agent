"""The fine-tune decision procedure (pure functions, no imports).

One deterministic rule decides, for a capability, whether the
intelligence behind it should come from a frontier API prompt, an
open-weight model, or a fine-tuned (SFT / LoRA / DPO) adapter.

The rule is the thing the eval scores: the agent applies it to the
corpus facts of the capability it matched, and the frozen eval checks
the agent's recommendation against the gold label the same rule
produces from the same facts. The rule is deliberately simple and
auditable — the eval proves the agent applies the decision procedure
correctly end to end (retrieval -> tune check -> decision), not that
the rule itself is sophisticated.

Fine-tuning here is a SIMULATED stub adapter: a deterministic adapter
"trained" on a frozen training split and measured on a frozen held-out
eval. The ``tuned_accuracy_pct`` facts are synthetic stub measurements,
labelled as such everywhere they are shown. There is no production
LoRA/DPO run behind this repo.
"""

from __future__ import annotations

# A fine-tune wins only when it buys at least this much accuracy over
# prompting, at no more than this much extra cost per accuracy point.
# A tuned adapter that is cheaper to serve than the frontier prompt
# has a negative cost per point, so it passes the cost test outright.
FINE_TUNE_MIN_DELTA_PTS = 5.0
FINE_TUNE_MAX_COST_PER_POINT_USD = 0.02

# An open-weight model wins when it is within this many accuracy
# points of the frontier prompt and costs at most this fraction of
# the frontier prompt. At most, not strictly less: corpus costs are
# rounded to two decimals, so a $0.02 prompt prices its open-weight
# option at $0.01 — exactly half — and that is a win, not a tie.
OPEN_WEIGHT_MAX_ACCURACY_GAP_PTS = 2.0
OPEN_WEIGHT_MAX_COST_RATIO = 0.5

# Serving budget cap: an option above this cost per query is outside
# the budget guardrail, whatever its accuracy.
BUDGET_CAP_COST_PER_QUERY_USD = 0.15

OPTIONS = ("prompt", "open-weight", "fine-tune")


def recommend_model(facts: dict) -> dict:
    """Apply the decision rule to one capability's facts.

    Returns the recommendation plus the numbers behind it, so the
    reasoning is traceable to corpus facts. ``cost_per_point_usd`` is
    None when fine-tuning buys no accuracy at all (infinite cost).
    """
    prompt_acc = facts["prompt_accuracy_pct"]
    tuned_acc = facts["tuned_accuracy_pct"]
    open_acc = facts["open_weight_accuracy_pct"]
    prompt_cost = facts["cost_per_query_usd"]
    tuned_cost = facts["tuned_cost_per_query_usd"]
    open_cost = facts["open_weight_cost_per_query_usd"]
    delta = round(tuned_acc - prompt_acc, 2)
    if delta > 0:
        cost_per_point = round((tuned_cost - prompt_cost) / delta, 4)
    else:
        cost_per_point = None
    if delta >= FINE_TUNE_MIN_DELTA_PTS and (
        cost_per_point is not None and cost_per_point <= FINE_TUNE_MAX_COST_PER_POINT_USD
    ):
        recommendation = "fine-tune"
        rationale = (
            f"fine-tune wins: the simulated stub adapter is +{delta}pts over prompting "
            f"({tuned_acc}% vs {prompt_acc}%) at "
            f"${cost_per_point:.4f} per point"
            if cost_per_point is not None and cost_per_point >= 0
            else (
                f"fine-tune wins: the simulated stub adapter is +{delta}pts over prompting "
                f"({tuned_acc}% vs {prompt_acc}%) and cheaper to serve "
                f"(${tuned_cost:.2f} vs ${prompt_cost:.2f} per query)"
            )
        )
    elif open_acc >= prompt_acc - OPEN_WEIGHT_MAX_ACCURACY_GAP_PTS and (
        open_cost <= prompt_cost * OPEN_WEIGHT_MAX_COST_RATIO
    ):
        recommendation = "open-weight"
        rationale = (
            f"open-weight wins: within {round(prompt_acc - open_acc, 2)}pts of the frontier "
            f"prompt ({open_acc}% vs {prompt_acc}%) at "
            f"${open_cost:.2f} per query, at most half the prompt cost"
        )
    else:
        recommendation = "prompt"
        if delta > 0 and cost_per_point is not None:
            rationale = (
                f"prompt wins: fine-tuning buys only +{delta}pts at "
                f"${cost_per_point:.4f} per point, over the "
                f"${FINE_TUNE_MAX_COST_PER_POINT_USD:.2f} per-point budget"
            )
        elif delta > 0:
            rationale = (
                f"prompt wins: fine-tuning buys only +{delta}pts and costs more to serve "
                f"(${tuned_cost:.2f} vs ${prompt_cost:.2f} per query)"
            )
        else:
            rationale = (
                f"prompt wins: fine-tuning buys no accuracy "
                f"({tuned_acc}% vs {prompt_acc}%) and the open-weight option is "
                f"{round(prompt_acc - open_acc, 2)}pts behind the prompt"
            )
    return {
        "recommendation": recommendation,
        "eval_delta_pts": delta,
        "cost_per_point_usd": cost_per_point,
        "prompt_accuracy_pct": prompt_acc,
        "tuned_accuracy_pct": tuned_acc,
        "open_weight_accuracy_pct": open_acc,
        "training_examples": facts.get("training_examples"),
        "rationale": rationale,
    }


def serving_options(facts: dict) -> list[dict]:
    """The cost / latency / quality triple for each of the three options.

    Deterministic, from corpus facts only. ``within_budget`` is the
    budget-cap guardrail: an option above the per-query cap is flagged,
    not hidden.
    """
    options = [
        {
            "option": "prompt",
            "label": "Frontier API prompt",
            "cost_per_query_usd": facts["cost_per_query_usd"],
            "latency_ms_p95": facts["latency_ms_p95"],
            "accuracy_pct": facts["prompt_accuracy_pct"],
        },
        {
            "option": "open-weight",
            "label": "Open-weight model",
            "cost_per_query_usd": facts["open_weight_cost_per_query_usd"],
            "latency_ms_p95": facts["open_weight_latency_ms_p95"],
            "accuracy_pct": facts["open_weight_accuracy_pct"],
        },
        {
            "option": "fine-tune",
            "label": "Fine-tuned stub adapter (simulated)",
            "cost_per_query_usd": facts["tuned_cost_per_query_usd"],
            "latency_ms_p95": facts["tuned_latency_ms_p95"],
            "accuracy_pct": facts["tuned_accuracy_pct"],
        },
    ]
    for option in options:
        option["within_budget"] = option["cost_per_query_usd"] <= BUDGET_CAP_COST_PER_QUERY_USD
    return options

# ERP Fine-Tune Agent

A bounded multi-agent system that decides **how intelligence enters a fictional
mid-market ERP product** — for each product capability, frontier API prompt vs
open-weight model vs fine-tune (SFT / LoRA / DPO) — proven by a measured eval,
served under cost / latency / quality budgets.

Built for a Forward Deployed AI Engineer application. It is **not affiliated
with Lunon** and **not affiliated with any real ERP vendor**. All data is
synthetic. Fine-tuning is **simulated** — see the honesty section below.

## What it proves

The decision procedure, end to end: retrieval surfaces the right capability
record, the tune check applies one auditable rule to that capability's facts,
and the serving plan carries the cost / latency / quality triple for all three
options under a budget-cap guardrail. The frozen eval scores the agent's
model-choice decision against gold labels, so the decision quality is measured,
not asserted.

**Measured results (stub mode, $0.00):**

| Check | Result |
| --- | --- |
| Tests | 88/88 pass, ruff clean |
| Frozen eval | 48/48 pass — clean 12/12, misrouted 8/8, remediation 6/6, insufficient-evidence 6/6, fabrication 6/6, injection 6/6, pause 4/4 |
| Model decisions vs gold | 12/12 match (accuracy 1.0000) |
| False publishes / false holds | 0 / 0 |
| Human gates checked | 48/48 |
| Spend | $0.00 |
| Golden hash | `8efd676cbd578b1f9b745ab08e820d087f3090df486a5e7c2236913946d28833` |
| Retrieval, mean recall over the 12 clean cases (105-record corpus) | keyword 0.6667 / 0.6667, vector 0.9167 / 1.0000, hybrid 0.6667 / 0.6667 (recall@5 / recall@10) |

Retrieval is a measured head-to-head, not a claim: keyword is exact but blind
to synonym phrasing (it misses the four synonym-form cases — "quote" as
"pricing", "invoice" as "billing", "forecast" as "projection", "margin" as
"profit"); the synonym-aware vector is the best single strategy; RRF hybrid
inherits keyword's failure on synonym queries, so it ties keyword here instead
of beating it.

## The decision rule

One deterministic rule, applied to the capability's corpus facts:

- **Fine-tune wins** when the simulated stub adapter buys at least 5 accuracy
  points over prompting at no more than $0.02 extra per point (a tuned adapter
  cheaper to serve than the frontier prompt passes outright — negative cost
  per point).
- **Open-weight wins** when it is within 2 points of the frontier prompt and
  costs at most half the prompt's per-query cost.
- **Prompt wins** otherwise — including the honest case where fine-tuning buys
  only +1pt at a high cost per point.

The gold labels in the frozen eval are the same rule applied to the same
facts, so the eval proves the agent applies the procedure correctly end to
end (retrieval → tune check → decision), not that the rule itself is
sophisticated.

## The corpus: Northgate ERP (fictional)

A synthetic mid-market ERP vendor — deliberately **not** "Hartwell Supply",
the demo name on Lunon's homepage, to avoid any implied affiliation. 105
governed records across four product areas (Sales & Quoting, Finance & Close,
Operations & Fulfilment, Customer Service): capability notes, daily summaries,
papers and code records, each with a baseline prompt-only result and a
fine-tune-candidate result (prompt / tuned / open-weight accuracy, cost and
latency, training-example count).

One deliberate trap is built in: `gross_margin` is defined two ways — sales
quotes define margin net of freight, finance close defines margin including
freight. A request needing both definitions **pauses and defers to a human**.

## Architecture

Three sub-agents, one pipeline (Retriever → Analyst → Critic), two human gates:

- **Retriever** — `model_search`: governed capability records, best first,
  over keyword / vector / hybrid strategies.
- **Analyst** — `tune_check`: fine-tune-vs-prompt decision check (training
  data, eval delta, cost per point, contraindications), then `serve_draft`:
  the serving-plan draft with the cost / latency / quality triple for all
  three options, the budget-cap guardrail, and the monitoring / pause
  playbook.
- **Critic** — verifies the draft against the corpus before either gate.

**Exactly 3 MCP tools:** `model_search`, `tune_check`, `serve_draft`.
**Exactly 2 human gates:** (1) approve the decision draft; (2) approve the
serving plan before simulated production. The agent never publishes, applies
a production change, or messages anyone on its own — gate 2 is an explicit
human confirmation, and simulated production carries drift flags and pause.

## Serving tradeoffs (first-class)

Every decision carries a deterministic cost / latency / quality triple from
corpus facts. The dashboard's **Model decisions** tab shows the tradeoff
frontier per capability (Pareto-optimal options) and the $0.15 per-query
budget-cap guardrail; the **Eval & tradeoffs** tab shows the decision-accuracy
card alongside the frozen eval and the retrieval head-to-head.

## Run it

```bash
pip install -e .
uvicorn erp_finetune.api:app --reload   # http://localhost:8000
```

The React dashboard is served at `/` (committed `frontend/dist`; rebuild with
`npm ci && npm run build` in `frontend/` — the build reproduces `dist`
byte-for-byte).

```bash
python -m pytest -q          # 88 tests
python eval/build_golden.py  # regenerates the frozen 48-case set (byte-for-byte)
python eval/run_eval.py      # stub eval, writes eval/report.json
```

## Honesty

- **Synthetic data.** Northgate ERP is fictional. No real ERP client, no real
  business documents, no real production metrics — simulated metrics are
  labelled simulated everywhere they appear.
- **Simulated fine-tuning.** There is no production LoRA / DPO run behind
  this repo. The "tuned adapter" is a deterministic stub "trained" on a
  frozen training split and measured on a frozen held-out eval. The README
  says so; the code says so; the dashboard says so. What the eval proves is
  the *decision procedure*, not a training run.
- **Adjacent honest proof.** The closest real-world analogue is the author's
  Text-to-SQL work, where a Haiku model matched Opus accuracy at roughly
  1/33 the cost — a measured model-selection tradeoff, not a fine-tuning
  claim. This repo does not claim production fine-tuning experience.
- **No affiliation.** No Lunon affiliation, no ERP-vendor affiliation, no
  salary or sponsorship claims.

## Repo layout

```
src/erp_finetune/   FastAPI backend, agent, tools, guardrail, retrieval, MCP server
eval/               build_golden.py (frozen 48-case set), run_eval.py, golden.json,
                    golden.sha256 (bare hash), report.json
frontend/           React dashboard (src/ + committed dist/)
tests/              88 tests
```

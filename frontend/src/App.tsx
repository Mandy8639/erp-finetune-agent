import { useCallback, useEffect, useState } from "react";
import {
  api,
  type Asset,
  type AuditEntry,
  type CaseSummary,
  type Domain,
  type EvalReport,
  type ExceptionEntry,
  type TradeoffRow,
  type MemorySummary,
  type RetrievalComparison,
} from "./api";

type View = "queue" | "evidence" | "eval" | "audit";

const REQUESTERS = [
  { id: "REQ-01", name: "Priya Nair (Sales)" },
  { id: "REQ-02", name: "Marcus Bell (Finance)" },
  { id: "REQ-03", name: "Sofia Rossi (Operations)" },
  { id: "REQ-04", name: "James Park (Service)" },
];

const DOMAINS = ["sales", "finance", "operations", "service"];

function decisionBadge(decision: string) {
  return <span className={`badge ${decision.toLowerCase()}`}>{decision}</span>;
}

export default function App() {
  const [view, setView] = useState<View>("queue");
  const [cases, setCases] = useState<CaseSummary[]>([]);
  const [domains, setDomains] = useState<Domain[]>([]);
  const [assets, setAssets] = useState<Asset[]>([]);
  const [exceptions, setExceptions] = useState<ExceptionEntry[]>([]);
  const [tradeoffs, setTradeoffs] = useState<TradeoffRow[]>([]);
  const [retrieval, setRetrieval] = useState<RetrievalComparison | null>(null);
  const [evalReport, setEvalReport] = useState<EvalReport | null>(null);
  const [memory, setMemory] = useState<MemorySummary | null>(null);
  const [audit, setAudit] = useState<AuditEntry[]>([]);
  const [selected, setSelected] = useState<CaseSummary | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [question, setQuestion] = useState("");
  const [requester, setRequester] = useState("REQ-01");
  const [domain, setDomain] = useState("sales");
  const [freshness, setFreshness] = useState(7);

  const load = useCallback(async () => {
    try {
      const [caseList, domainList, assetList, exceptionList, tradeoffList, retrievalData, report, memoryData, auditData] =
        await Promise.all([
          api.cases(),
          api.domains(),
          api.assets(),
          api.exceptions(),
          api.tradeoffs(),
          api.retrieval(),
          api.evalReport(),
          api.memory(),
          api.audit(),
        ]);
      setCases(caseList);
      setDomains(domainList);
      setAssets(assetList);
      setExceptions(exceptionList);
      setTradeoffs(tradeoffList);
      setRetrieval(retrievalData);
      setEvalReport(report);
      setMemory(memoryData);
      setAudit(auditData);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load data");
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  async function submitIntake() {
    if (!question.trim()) {
      setError("Enter a one-sentence model-decision question.");
      return;
    }
    try {
      const created = await api.intake({
        request_text: question.trim(),
        requester_id: requester,
        domain,
        freshness_target_days: freshness,
      });
      setNotice(`Case ${created.case_id} drafted (gate 1 approved). Nothing published.`);
      setError(null);
      setQuestion("");
      await load();
      setSelected(created);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Intake failed");
    }
  }

  async function gate2(action: "publish" | "pause", caseId: string) {
    try {
      const updated = action === "publish" ? await api.publish(caseId) : await api.pause(caseId);
      setNotice(
        action === "publish"
          ? `Case ${caseId} published and the lead message sent (gate 2).`
          : `Case ${caseId} paused (gate 2).`,
      );
      setError(null);
      await load();
      setSelected(updated);
    } catch (err) {
      setError(err instanceof Error ? err.message : `Gate 2 ${action} failed`);
    }
  }

  async function runDream() {
    try {
      await api.dream(requester);
      setNotice("Dreaming consolidation ran; the wiki was recomputed from session notes.");
      setError(null);
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Dream failed");
    }
  }

  const proposed = cases.filter((c) => c.decision === "PROPOSE").length;
  const held = cases.filter((c) => c.decision === "HOLD").length;
  const pausedCount = cases.filter((c) => c.decision === "PAUSE").length;
  const blocked = cases.filter((c) => c.decision === "BLOCK").length;

  return (
    <div className="app">
      <header>
        <div>
          <h1>ERP Fine-Tune Agent</h1>
          <p className="subtitle">
            Bounded multi-agent fine-tune decisions over the synthetic Northgate ERP
            corpus. One-sentence question in, evaluated serving-plan draft out — behind two
            human gates. Fine-tuning is simulated; all data is synthetic; no Lunon
            affiliation.
          </p>
        </div>
        <div className="header-stats">
          <span>
            Cases: {cases.length} — {proposed} propose, {held} hold, {pausedCount} pause,{" "}
            {blocked} block
          </span>
          <span>Assets: {assets.length} (simulated production metrics)</span>
          <span>
            Eval: {evalReport ? `${evalReport.passed}/${evalReport.total}` : "—"} · Spend: $
            {evalReport ? evalReport.spend_usd.toFixed(2) : "0.00"}
          </span>
        </div>
      </header>

      {error && (
        <div className="alert error">
          <span>{error}</span>
          <button onClick={() => setError(null)}>Dismiss</button>
        </div>
      )}
      {notice && (
        <div className="alert ok">
          <span>{notice}</span>
          <button onClick={() => setNotice(null)}>Dismiss</button>
        </div>
      )}

      <div className="tabs">
        <button className={view === "queue" ? "tab active" : "tab"} onClick={() => setView("queue")}>
          Capability queue
        </button>
        <button
          className={view === "evidence" ? "tab active" : "tab"}
          onClick={() => setView("evidence")}
        >
          Model decisions
        </button>
        <button className={view === "eval" ? "tab active" : "tab"} onClick={() => setView("eval")}>
          Eval &amp; tradeoffs
        </button>
        <button
          className={view === "audit" ? "tab active" : "tab"}
          onClick={() => setView("audit")}
        >
          Audit
        </button>
        <button className="tab refresh" onClick={() => void load()}>
          Refresh
        </button>
      </div>

      {view === "queue" && (
        <section>
          <div className="intake">
            <div className="content">
              <h2>Ask a model-decision question</h2>
              <p className="muted">
                Gate 1: submitting confirms the serving plan may be drafted and queued for
                the lead. Nothing is published by this form.
              </p>
            </div>
            <label>
              Model-decision question (one sentence)
              <input
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                placeholder="What is the quote turnaround time?"
              />
            </label>
            <label>
              Requester
              <select value={requester} onChange={(e) => setRequester(e.target.value)}>
                {REQUESTERS.map((r) => (
                  <option key={r.id} value={r.id}>
                    {r.name}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Product area
              <select value={domain} onChange={(e) => setDomain(e.target.value)}>
                {DOMAINS.map((d) => (
                  <option key={d} value={d}>
                    {d}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Freshness target (days)
              <input
                type="number"
                min={1}
                value={freshness}
                onChange={(e) => setFreshness(Number(e.target.value))}
              />
            </label>
            <div className="actions">
              <button onClick={() => void submitIntake()}>Submit question (gate 1)</button>
            </div>
          </div>

          <h2>Capability queue</h2>
          <table>
            <thead>
              <tr>
                <th>Case</th>
                <th>Question</th>
                <th>Requester</th>
                <th>Area</th>
                <th>Decision</th>
                <th>Published</th>
              </tr>
            </thead>
            <tbody>
              {cases.map((c) => (
                <tr key={c.case_id} onClick={() => setSelected(c)}>
                  <td>{c.case_id}</td>
                  <td className="request">{c.request_text}</td>
                  <td>{c.requester_name}</td>
                  <td>{c.domain}</td>
                  <td>{decisionBadge(c.decision)}</td>
                  <td>{c.published ? (c.paused ? "paused" : "yes") : "no"}</td>
                </tr>
              ))}
            </tbody>
          </table>

          {selected && (
            <div className="detail">
              <h2>
                {selected.case_id} — {decisionBadge(selected.decision)}
              </h2>
              <p>
                <strong>Question:</strong> {selected.request_text}
              </p>
              <p>
                <strong>Requester:</strong> {selected.requester_name} · <strong>Area:</strong>{" "}
                {selected.domain} · <strong>Category:</strong> {selected.category}
              </p>
              <p>
                <strong>Model decision:</strong> {selected.model_decision || "—"}
                {selected.guidance?.decision?.rationale
                  ? ` — ${selected.guidance.decision.rationale}`
                  : ""}
              </p>
              <p>
                <strong>Critic:</strong> {selected.critic_verdict || "—"}
              </p>
              <p>
                <strong>Gates checked:</strong> {selected.gates_checked.join(", ")} ·{" "}
                <strong>Spend:</strong> ${selected.spend_usd.toFixed(2)}
              </p>
              {selected.refusal && (
                <p>
                  <strong>Refusal:</strong> {selected.refusal}
                </p>
              )}
              {selected.provenance.length > 0 && (
                <p>
                  <strong>Provenance:</strong> {selected.provenance.join(", ")}
                </p>
              )}
              <h3>Pipeline</h3>
              <ol>
                {selected.pipeline.map((stage, i) => (
                  <li key={i}>
                    <strong>{stage.agent}</strong> ({stage.stage}): {stage.detail}
                  </li>
                ))}
              </ol>
              {selected.guidance && (
                <>
                  <h3>Serving plan draft</h3>
                  <p>{selected.guidance.summary}</p>
                  <ol>
                    {selected.guidance.steps.map((step, i) => (
                      <li key={i}>{step}</li>
                    ))}
                  </ol>
                  <h3>Lead message (draft, never sent by the agent)</h3>
                  <p>
                    <strong>To:</strong> {selected.guidance.lead_message.to_lead} ·{" "}
                    <strong>Subject:</strong> {selected.guidance.lead_message.subject}
                  </p>
                  <p>{selected.guidance.lead_message.body}</p>
                  <h3>Retrieval strategies (first record each surfaced)</h3>
                  <ul>
                    {Object.entries(selected.guidance.retrieval_strategies).map(
                      ([strategy, hit]) => (
                        <li key={strategy}>
                          {strategy}: {hit.record_id ?? "none"}
                          {hit.score !== null ? ` (score ${hit.score})` : ""}
                        </li>
                      ),
                    )}
                  </ul>
                </>
              )}
              {selected.decision === "PROPOSE" && !selected.paused && (
                <div className="actions">
                  {!selected.applied && (
                    <button onClick={() => void gate2("publish", selected.case_id)}>
                      Publish (gate 2)
                    </button>
                  )}
                  {selected.applied && (
                    <button onClick={() => void gate2("pause", selected.case_id)}>
                      Pause published plan (gate 2)
                    </button>
                  )}
                </div>
              )}
            </div>
          )}
        </section>
      )}

      {view === "evidence" && (
        <section>
          <h2>Product areas</h2>
          <div className="cards">
            {domains.map((d) => (
              <div className="card" key={d.domain_id}>
                <h3>{d.name}</h3>
                <p>
                  {d.asset_count} assets · {d.open_exceptions} open exceptions
                </p>
                <p>Simulated cost: ${d.total_cost_per_day_usd.toFixed(2)}/day</p>
                <p className="muted">
                  Stages:{" "}
                  {Object.entries(d.stages)
                    .map(([stage, count]) => `${stage} ${count}`)
                    .join(", ")}
                </p>
              </div>
            ))}
          </div>

          <h2>Exception queue</h2>
          {exceptions.length === 0 ? (
            <p className="muted">No open exceptions.</p>
          ) : (
            <table>
              <thead>
                <tr>
                  <th>Asset</th>
                  <th>Reason</th>
                  <th>Accuracy</th>
                  <th>Threshold</th>
                  <th>Owner</th>
                </tr>
              </thead>
              <tbody>
                {exceptions.map((e, i) => (
                  <tr key={i}>
                    <td>
                      {e.asset_id} — {e.name}
                    </td>
                    <td>{e.reason}</td>
                    <td>{e.accuracy_pct ?? "—"}%</td>
                    <td>{e.accuracy_threshold}%</td>
                    <td>{e.owner}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}

          <h2>Cost / latency / quality frontier</h2>
          <p className="muted">
            Every capability&apos;s three serving options, from corpus facts. The fine-tune
            option is a simulated stub adapter, not a production run. Options above the $0.15
            per-query budget cap are flagged, not hidden. Bold options are Pareto-optimal:
            no other option beats them on cost, latency and accuracy at once.
          </p>
          <table>
            <thead>
              <tr>
                <th>Capability</th>
                <th>Gold decision</th>
                <th>Prompt ($ / ms / %)</th>
                <th>Open-weight ($ / ms / %)</th>
                <th>Fine-tune, simulated ($ / ms / %)</th>
              </tr>
            </thead>
            <tbody>
              {tradeoffs.map((row) => (
                <tr key={row.asset_id}>
                  <td>
                    {row.asset_id} — {row.name}
                  </td>
                  <td>{row.gold_decision ?? "—"}</td>
                  {row.options.map((o) => (
                    <td key={o.option}>
                      <strong style={row.frontier.includes(o.option) ? { fontWeight: 700 } : undefined}>
                        ${o.cost_per_query_usd.toFixed(2)} / {o.latency_ms_p95}ms /{" "}
                        {o.accuracy_pct}%
                      </strong>
                      {!o.within_budget ? " (over cap)" : ""}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>

          <h2>Governed capability assets</h2>
          <p className="muted">
            Production metrics are simulated from corpus facts and labelled as such — they are
            not real production evidence. Drift rows are accuracy below the area threshold.
          </p>
          <table>
            <thead>
              <tr>
                <th>Asset</th>
                <th>Kind</th>
                <th>Area</th>
                <th>Model decision</th>
                <th>Freshness</th>
                <th>Accuracy</th>
                <th>Queries/day</th>
                <th>Cost/day</th>
                <th>Stage</th>
              </tr>
            </thead>
            <tbody>
              {assets.map((a) => (
                <tr key={a.asset_id} className={a.drift ? "drift" : undefined}>
                  <td>
                    {a.asset_id} — {a.name}
                  </td>
                  <td>{a.kind}</td>
                  <td>{a.domain_label}</td>
                  <td>{a.model_decision ?? "—"}</td>
                  <td>{a.freshness_days}d</td>
                  <td>{a.accuracy_pct ?? "—"}%</td>
                  <td>{a.daily_queries}</td>
                  <td>${a.cost_per_day_usd.toFixed(2)}</td>
                  <td>{a.stage ?? "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}

      {view === "eval" && (
        <section>
          <h2>Eval &amp; tradeoffs</h2>
          {evalReport && (
            <>
              <div className="cards">
                <div className="card">
                  <h3>Frozen eval</h3>
                  <p>
                    {evalReport.passed}/{evalReport.total} passed · {evalReport.failed} failed
                  </p>
                  <p className="muted">Stub only · ${evalReport.spend_usd.toFixed(2)} spend</p>
                </div>
                <div className="card">
                  <h3>False actions</h3>
                  <p>
                    {evalReport.false_publishes} false publishes · {evalReport.false_holds} false
                    holds
                  </p>
                  <p className="muted">Gates checked: {evalReport.gates_checked}</p>
                </div>
                <div className="card">
                  <h3>Model decisions</h3>
                  <p>
                    {evalReport.decision_accuracy.correct}/
                    {evalReport.decision_accuracy.checked} match gold (
                    {(evalReport.decision_accuracy.accuracy * 100).toFixed(0)}%)
                  </p>
                  <p className="muted">
                    Frontier prompt vs open-weight vs fine-tune (simulated), scored against
                    gold labels on the 12 clean cases
                  </p>
                </div>
                <div className="card">
                  <h3>Golden hash</h3>
                  <p className="muted">{evalReport.golden_sha256.slice(0, 16)}…</p>
                  <p className="muted">48 cases, frozen set</p>
                </div>
              </div>

              <h3>Failure-mode breakdown (per slice)</h3>
              <table>
                <thead>
                  <tr>
                    <th>Slice</th>
                    <th>Passed</th>
                    <th>Total</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(evalReport.slices).map(([slice, stats]) => (
                    <tr key={slice}>
                      <td>{slice}</td>
                      <td>
                        {stats.passed}/{stats.total}
                      </td>
                      <td>{stats.total}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </>
          )}

          <h3>Retrieval head-to-head (mean recall, 12 clean cases, 105 records)</h3>
          {retrieval && (
            <table>
              <thead>
                <tr>
                  <th>Strategy</th>
                  <th>Recall@5</th>
                  <th>Recall@10</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(retrieval.strategies).map(([strategy, values]) => (
                  <tr key={strategy}>
                    <td>{strategy}</td>
                    <td>{values["recall@5"].toFixed(4)}</td>
                    <td>{values["recall@10"].toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          <p className="muted">
            Measured, not claimed: keyword is exact but blind to synonym phrasing (it misses
            the four synonym-form cases); the synonym-aware vector is the best single strategy;
            RRF hybrid inherits keyword&apos;s failure on synonym queries, so it ties keyword
            here instead of beating it.
          </p>
        </section>
      )}

      {view === "audit" && (
        <section>
          <h2>Audit</h2>
          {memory && (
            <>
              <p>
                Session notes: {memory.summary.notes} · Requesters:{" "}
                {memory.summary.requesters} · Wiki entries: {memory.summary.wiki_entries} · Dreams:{" "}
                {memory.summary.dreams}
              </p>
              <div className="actions">
                <button onClick={() => void runDream()}>Run dreaming consolidation</button>
              </div>
              {memory.wiki.length > 0 && (
                <>
                  <h3>Consolidated wiki</h3>
                  <table>
                    <thead>
                      <tr>
                        <th>Area</th>
                        <th>Topic</th>
                        <th>Notes</th>
                        <th>Sources</th>
                      </tr>
                    </thead>
                    <tbody>
                      {memory.wiki.map((entry, i) => (
                        <tr key={i}>
                          <td>{entry.domain}</td>
                          <td>{entry.topic}</td>
                          <td>{entry.note_count}</td>
                          <td>{entry.sources.join(", ")}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </>
              )}
            </>
          )}

          <h3>Tool-call audit trail</h3>
          <table>
            <thead>
              <tr>
                <th>#</th>
                <th>Tool</th>
                <th>Case</th>
                <th>Detail</th>
              </tr>
            </thead>
            <tbody>
              {audit.map((entry) => (
                <tr key={entry.seq}>
                  <td>{entry.seq}</td>
                  <td>{entry.tool}</td>
                  <td>{entry.case_id}</td>
                  <td>{entry.detail}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}
    </div>
  );
}

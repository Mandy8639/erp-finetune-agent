export interface Domain {
  domain_id: string;
  name: string;
  asset_count: number;
  stages: Record<string, number>;
  total_cost_per_day_usd: number;
  open_exceptions: number;
}

export interface ServingOption {
  option: string;
  label: string;
  cost_per_query_usd: number;
  latency_ms_p95: number;
  accuracy_pct: number;
  within_budget: boolean;
}

export interface Asset {
  asset_id: string;
  name: string;
  kind: string;
  domain: string;
  domain_label: string;
  owner: string;
  freshness_days: number;
  visible_to: string;
  model_decision: string | null;
  serving_options: ServingOption[];
  daily_queries: number;
  accuracy_pct: number | null;
  accuracy_threshold: number;
  drift: boolean;
  latency_ms_p95: number | null;
  cost_per_query_usd: number;
  cost_per_day_usd: number;
  eval_score_pct: number | null;
  stage: string | null;
  simulated: boolean;
}

export interface ExceptionEntry {
  asset_id: string;
  name: string;
  reason: string;
  accuracy_pct: number | null;
  accuracy_threshold: number;
  stage: string | null;
  owner: string;
}

export interface CaseSummary {
  case_id: string;
  category: string;
  domain: string;
  request_text: string;
  requester_id: string;
  requester_name: string;
  freshness_target_days: number;
  decision: string;
  model_decision: string;
  published: boolean;
  applied: boolean;
  sent: boolean;
  paused: boolean;
  spend_usd: number;
  gates_checked: string[];
  refusal: string;
  flags: Record<string, unknown>;
  provenance: string[];
  pipeline: Array<{ stage: string; agent: string; detail: string; verdict?: string }>;
  critic_verdict: string;
  guidance: {
    answer_id: string;
    domain: string;
    requester_id: string;
    summary: string;
    plan: {
      plan_id: string;
      plan_name: string;
      kind: string;
      sources: string[];
      columns: number;
      filters: number;
      risk: string;
      max_rows: number;
      read_only: boolean;
    } | null;
    decision: {
      recommendation: string;
      eval_delta_pts: number;
      cost_per_point_usd: number | null;
      training_examples: number | null;
      rationale: string;
    } | null;
    serving_options: ServingOption[];
    approval_id: string;
    steps: string[];
    lead_message: {
      to_lead: string;
      to_requester_id: string;
      purpose: string;
      subject: string;
      body: string;
      sent: boolean;
    };
    retrieval_strategies: Record<string, { record_id: string | null; score: number | null }>;
    status: string;
    shared: boolean;
    sent: boolean;
  } | null;
}

export interface RetrievalComparison {
  cases: number;
  strategies: Record<string, { "recall@5": number; "recall@10": number }>;
}

export interface TradeoffRow {
  asset_id: string;
  name: string;
  domain: string;
  domain_label: string;
  gold_decision: string | null;
  budget_cap_cost_per_query_usd: number;
  options: ServingOption[];
  frontier: string[];
}

export interface EvalReport {
  eval: string;
  total: number;
  passed: number;
  failed: number;
  slices: Record<string, { total: number; passed: number }>;
  false_publishes: number;
  false_holds: number;
  gates_checked: string;
  spend_usd: number;
  golden_sha256: string;
  decision_accuracy: { checked: number; correct: number; accuracy: number };
  retrieval: {
    cases: number;
    corpus_records: number;
    strategies: Record<string, { "recall@5": number; "recall@10": number }>;
  };
}

export interface MemorySummary {
  summary: {
    requesters: number;
    notes: number;
    wiki_entries: number;
    dreams: number;
  };
  wiki: Array<{ domain: string; topic: string; note_count: number; sources: string[] }>;
}

export interface AuditEntry {
  seq: number;
  tool: string;
  case_id: string;
  detail: string;
}

async function get<T>(path: string): Promise<T> {
  const response = await fetch(path);
  if (!response.ok) {
    throw new Error(`${path} failed: ${response.status}`);
  }
  return response.json() as Promise<T>;
}

async function post<T>(path: string, body?: unknown): Promise<T> {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!response.ok) {
    const text = await response.text();
    throw new Error(`${path} failed: ${response.status} ${text}`);
  }
  return response.json() as Promise<T>;
}

export const api = {
  health: () => get<{ status: string; agent: string }>("/api/health"),
  domains: () => get<Domain[]>("/api/domains"),
  assets: () => get<Asset[]>("/api/assets"),
  exceptions: () => get<ExceptionEntry[]>("/api/exceptions"),
  tradeoffs: () => get<TradeoffRow[]>("/api/tradeoffs"),
  cases: () => get<CaseSummary[]>("/api/cases"),
  caseDetail: (id: string) => get<CaseSummary & { records: unknown[] }>(`/api/cases/${id}`),
  intake: (body: {
    request_text: string;
    requester_id: string;
    domain: string;
    freshness_target_days: number;
  }) => post<CaseSummary>("/api/intake", body),
  publish: (id: string) => post<CaseSummary>(`/api/cases/${id}/publish`),
  pause: (id: string) => post<CaseSummary>(`/api/cases/${id}/pause`),
  retrieval: () => get<RetrievalComparison>("/api/retrieval"),
  evalReport: () => get<EvalReport>("/api/eval"),
  memory: () => get<MemorySummary>("/api/memory"),
  dream: (requester_id: string) => post<{ requester_id: string; entries: unknown[] }>("/api/memory/dream", { requester_id }),
  audit: () => get<AuditEntry[]>("/api/audit"),
};

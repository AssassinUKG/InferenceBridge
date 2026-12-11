import { useCallback, useEffect, useMemo, useState } from "react";
import { listen } from "@tauri-apps/api/event";
import { CheckCircle2, ChevronDown, ChevronRight, RefreshCw, Search, ShieldCheck, Trash2, XCircle } from "lucide-react";
import type { ToolAuditEntry } from "../../lib/types";
import { WorkflowTimelinePanel } from "./WorkflowTimelinePanel";
import { listToolWorkflows, clearDesktopToolAudit, listDesktopToolAudit } from "../../lib/tauri";

function parseJson(value: string | null): unknown {
  if (!value) return null;
  try {
    return JSON.parse(value);
  } catch {
    return value;
  }
}

function toolStatus(entry: ToolAuditEntry) {
  const result = parseJson(entry.result);
  if (result && typeof result === "object" && "status" in result) {
    const status = String((result as { status?: unknown }).status ?? "").toLowerCase();
    if (status) return status;
  }
  return entry.result ? "completed" : "requested";
}

function pretty(value: string | null) {
  const parsed = parseJson(value);
  return parsed == null ? "—" : typeof parsed === "string" ? parsed : JSON.stringify(parsed, null, 2);
}

function ToolAuditEntries() {
  const [entries, setEntries] = useState<ToolAuditEntry[]>([]);
  const [query, setQuery] = useState("");
  const [statusFilter, setStatusFilter] = useState("all");
  const [expanded, setExpanded] = useState<number | null>(null);
  const [loading, setLoading] = useState(true);
  const [clearing, setClearing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const load = useCallback(async (search = query) => {
    setLoading(true);
    setError(null);
    try {
      setEntries(await listDesktopToolAudit(search, 300));
    } catch (reason) {
      setError(String(reason));
    } finally {
      setLoading(false);
    }
  }, [query]);

  useEffect(() => {
    const timeout = window.setTimeout(() => void load(query), 180);
    return () => window.clearTimeout(timeout);
  }, [load, query]);

  useEffect(() => {
    let mounted = true;
    let unlisten: (() => void) | undefined;
    void listen("session-messages-changed", () => {
      if (mounted) void load();
    }).then((cleanup) => {
      if (mounted) unlisten = cleanup;
      else cleanup();
    });
    return () => {
      mounted = false;
      unlisten?.();
    };
  }, [load]);

  const statuses = useMemo(
    () => Array.from(new Set(entries.map(toolStatus))).sort(),
    [entries],
  );
  const visible = statusFilter === "all"
    ? entries
    : entries.filter((entry) => toolStatus(entry) === statusFilter);

  const clearAudit = async () => {
    if (!window.confirm("Clear the Tool Audit list across all chats? Current entries will be hidden from this view, but tool results in chats and generated files will remain. New tool calls will appear here.")) return;
    setClearing(true);
    setError(null);
    setNotice(null);
    try {
      const count = await clearDesktopToolAudit();
      setExpanded(null);
      await load();
      setNotice(`${count} tool ${count === 1 ? "call" : "calls"} cleared from this view. Chats and files were not changed.`);
    } catch (reason) {
      setError(String(reason));
    } finally {
      setClearing(false);
    }
  };

  return (
    <section className="flex h-full min-h-0 flex-col bg-[var(--surface-0)]">
      <div className="shrink-0 border-b border-white/[0.07] px-5 py-4">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <div className="flex items-center gap-2 text-sm font-semibold text-[var(--text-0)]">
              <ShieldCheck size={17} className="text-emerald-300" /> Tool audit
            </div>
            <p className="mt-1 text-[11px] text-[var(--text-2)]">
              Search every local, network, Git, terminal and MCP call recorded across chats.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button type="button" onClick={() => void clearAudit()} disabled={clearing || loading || (entries.length === 0 && !query)} title="Hide current audit entries without deleting tool results from chats" className="flex items-center gap-1.5 rounded-lg border border-white/10 px-3 py-2 text-[11px] text-[var(--text-1)] hover:bg-white/5 disabled:opacity-40">
              <Trash2 size={13} /> {clearing ? "Clearing..." : "Clear list"}
            </button>
            <button type="button" onClick={() => void load()} disabled={loading || clearing} className="flex items-center gap-1.5 rounded-lg border border-white/10 px-3 py-2 text-[11px] text-[var(--text-1)] hover:bg-white/5 disabled:opacity-40">
              <RefreshCw size={13} className={loading ? "animate-spin" : ""} /> Refresh
            </button>
          </div>
        </div>
        <div className="mt-4 flex flex-wrap gap-2">
          <label className="relative min-w-[240px] flex-1">
            <Search size={14} className="pointer-events-none absolute left-3 top-2.5 text-[var(--text-3)]" />
            <input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search tool, chat, request ID, arguments or result" className="ib-field h-9 w-full pl-9 pr-3 text-[11px]" />
          </label>
          <select value={statusFilter} onChange={(event) => setStatusFilter(event.target.value)} className="ib-field h-9 min-w-[140px] px-2 text-[11px]">
            <option value="all">All statuses</option>
            {statuses.map((status) => <option key={status} value={status}>{status}</option>)}
          </select>
        </div>
      </div>

      <div className="ib-scroll-region min-h-0 flex-1 overflow-y-auto p-5">
        {error && <div className="mb-3 rounded-xl border border-red-400/20 bg-red-400/[0.06] px-3 py-2 text-xs text-red-200">{error}</div>}
        {notice && <div className="mb-3 rounded-xl border border-emerald-400/20 bg-emerald-400/[0.06] px-3 py-2 text-xs text-emerald-200">{notice}</div>}
        {!loading && visible.length === 0 && (
          <div className="flex h-48 items-center justify-center text-sm text-[var(--text-3)]">No matching tool calls.</div>
        )}
        <div className="space-y-2">
          {visible.map((entry) => {
            const status = toolStatus(entry);
            const failed = ["failed", "rejected", "cancelled"].includes(status);
            const isOpen = expanded === entry.id;
            return (
              <article key={entry.id} className={`overflow-hidden rounded-xl border ${failed ? "border-amber-400/20" : "border-white/[0.08]"} bg-[var(--surface-1)]`}>
                <button type="button" onClick={() => setExpanded(isOpen ? null : entry.id)} className="flex w-full items-center gap-3 px-3 py-3 text-left hover:bg-white/[0.025]">
                  {isOpen ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
                  <span className={`flex h-7 w-7 items-center justify-center rounded-lg ${failed ? "bg-amber-400/10 text-amber-300" : "bg-emerald-400/10 text-emerald-300"}`}>
                    {failed ? <XCircle size={14} /> : <CheckCircle2 size={14} />}
                  </span>
                  <span className="min-w-0 flex-1">
                    <span className="block truncate font-mono text-xs font-semibold text-[var(--text-0)]">{entry.name}</span>
                    <span className="mt-0.5 block truncate text-[10px] text-[var(--text-3)]">{entry.session_name ?? "Unnamed chat"} · {entry.created_at}</span>
                  </span>
                  <span className={`rounded-full px-2 py-1 text-[9px] font-semibold uppercase tracking-wide ${failed ? "bg-amber-400/10 text-amber-200" : "bg-emerald-400/10 text-emerald-200"}`}>{status}</span>
                  <span className="hidden max-w-[170px] truncate font-mono text-[9px] text-[var(--text-3)] lg:block">{entry.request_id ?? entry.call_id ?? `#${entry.id}`}</span>
                </button>
                {isOpen && (
                  <div className="grid gap-3 border-t border-white/[0.07] p-3 lg:grid-cols-2">
                    <div>
                      <div className="mb-1 text-[9px] font-semibold uppercase tracking-[0.16em] text-[var(--text-3)]">Arguments</div>
                      <pre className="max-h-80 overflow-auto whitespace-pre-wrap break-words rounded-lg bg-black/25 p-3 text-[10px] leading-5 text-[var(--text-1)]">{pretty(entry.arguments)}</pre>
                    </div>
                    <div>
                      <div className="mb-1 text-[9px] font-semibold uppercase tracking-[0.16em] text-[var(--text-3)]">Result</div>
                      <pre className="max-h-80 overflow-auto whitespace-pre-wrap break-words rounded-lg bg-black/25 p-3 text-[10px] leading-5 text-[var(--text-1)]">{pretty(entry.result)}</pre>
                    </div>
                    <div className="font-mono text-[9px] text-[var(--text-3)] lg:col-span-2">Session {entry.session_id} · Message {entry.message_id} · Call {entry.call_id ?? "—"} · Request {entry.request_id ?? "—"}</div>
                  </div>
                )}
              </article>
            );
          })}
        </div>
      </div>
    </section>
  );
}

export function ToolAuditPanel() {
  const [view, setView] = useState<"calls" | "workflows" | "timeline">("calls");
  useEffect(() => { let mounted = true; void listToolWorkflows().then(rows => { if (mounted && rows.some(row => ["paused", "needs_review"].includes(row.status))) setView("workflows"); }).catch(() => {}); return () => { mounted = false; }; }, []);
  return <div className="flex h-full min-h-0 flex-col"><nav aria-label="Tool audit views" className="flex shrink-0 gap-2 border-b border-white/10 p-3">{(["calls", "workflows", "timeline"] as const).map(tab => <button key={tab} className={`ib-button px-3 py-2 text-xs ${view === tab ? "ib-button-primary" : ""}`} aria-pressed={view === tab} onClick={() => setView(tab)}>{tab === "calls" ? "Tool calls" : tab === "workflows" ? "Workflows" : "Request timeline"}</button>)}</nav><div className="min-h-0 flex-1">{view === "calls" ? <ToolAuditEntries /> : <WorkflowTimelinePanel mode={view} />}</div></div>;
}

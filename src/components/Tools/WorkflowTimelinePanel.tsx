import { useCallback, useEffect, useRef, useState } from "react";
import * as api from "../../lib/tauri";
import { startVisiblePolling } from "../../lib/polling";

function downloadCase(id: string, value: unknown) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(value, null, 2)], { type: "application/json" }));
  const anchor = document.createElement("a"); anchor.href = url; anchor.download = `ib-regression-${id}.json`; anchor.click(); URL.revokeObjectURL(url);
}
const button = "ib-button px-3 py-2 text-xs disabled:opacity-40";
const workflowStatuses: Record<api.ToolWorkflowInfo["status"], { label: string; color: string }> = {
  running: { label: "Running", color: "text-cyan-300" },
  paused: { label: "Paused", color: "text-amber-300" },
  needs_review: { label: "Needs review", color: "text-amber-300" },
  completed: { label: "Completed", color: "text-emerald-300" },
  abandoned: { label: "Ended", color: "text-[var(--text-2)]" },
  verification_failed: { label: "Verification failed", color: "text-red-300" },
  verification_required: { label: "Verification required", color: "text-amber-300" },
};

export function WorkflowTimelinePanel({ mode }: { mode: "workflows" | "timeline" }) {
  const [workflows, setWorkflows] = useState<api.ToolWorkflowInfo[]>([]);
  const [requests, setRequests] = useState<api.RequestTimelineInfo[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const selectedRef = useRef<string | null>(null);
  const [actions, setActions] = useState<api.WorkflowActionInfo[]>([]);
  const [events, setEvents] = useState<api.RequestTimelineEvent[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [timelineWarning, setTimelineWarning] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [reviewedResult, setReviewedResult] = useState("");
  const [reviewedSuccess, setReviewedSuccess] = useState(false);
  const [replyLimit, setReplyLimit] = useState("");
  const [fixture, setFixture] = useState("");
  const [replayResult, setReplayResult] = useState("");
  const refresh = useCallback(async (refreshVerification = false) => {
    const [runs, timelines] = await Promise.all([api.listToolWorkflows(refreshVerification), api.listRequestTimelines()]);
    setWorkflows(runs); setRequests(timelines);
    setTimelineWarning(await api.getTimelineWarning().catch(() => null));
    if (selected) {
      const nextEvents = await api.getRequestTimeline(selected);
      if (selectedRef.current !== selected) return;
      setEvents(nextEvents);
      if (mode === "workflows") {
        const nextActions = await api.listWorkflowActions(selected);
        if (selectedRef.current === selected) setActions(nextActions);
      }
    }
  }, [selected, mode]);
  useEffect(() => {
    let mounted = true;
    let first = true;
    // Self-scheduling 2s poll: no overlapping requests and paused while hidden.
    const stop = startVisiblePolling(() => {
      const rescan = first && mode === "workflows" && !selected;
      first = false;
      return refresh(rescan).catch(reason => { if (mounted) setError(String(reason)); });
    }, 2000);
    return () => { mounted = false; stop(); };
  }, [refresh, mode, selected]);
  useEffect(() => { selectedRef.current = null; setSelected(null); setEvents([]); setActions([]); setFixture(""); setReplayResult(""); }, [mode]);
  const run = workflows.find(row => row.id === selected);
  const act = async (action: () => Promise<unknown>, success?: string) => {
    setBusy(true); setError(null); setNotice(null);
    try { await action(); await refresh(); if (success) setNotice(success); } catch (reason) { setError(String(reason)); }
    finally { setBusy(false); window.dispatchEvent(new Event(api.TOOL_WORKFLOWS_CHANGED_EVENT)); }
  };
  const select = (id: string) => { selectedRef.current = id; setSelected(id); setEvents([]); setActions([]); setFixture(""); setError(null); setNotice(null); setReviewedResult(""); setReviewedSuccess(false); setReplayResult(""); setReplyLimit(""); };

  return <section className="flex h-full min-h-0 flex-col bg-[var(--surface-0)]">
    <div className="shrink-0 border-b border-white/10 px-5 py-3">
      <div className="flex items-center justify-between gap-2"><h2 className="text-sm font-semibold">{mode === "workflows" ? "Recoverable tool workflows" : "Request timeline"}</h2><button className={button} disabled={busy} onClick={() => void act(() => refresh(mode === "workflows"), "Refreshed")}>Refresh</button></div>
      <p className="mt-1 text-xs text-[var(--text-2)]">{mode === "workflows" ? "New tool workflows are checkpointed from this build onward. Completed actions reuse their recorded results; interrupted actions require review." : "Persistent inference, tool and recovery events. New requests are recorded from this build onward."}</p>
      {timelineWarning && <p role="alert" className="mt-2 text-xs text-amber-300">{timelineWarning}</p>}
      {error && <p role="alert" className="mt-2 whitespace-pre-wrap text-xs text-red-300">{error}</p>}
      {notice && <p role="status" className="mt-2 text-xs text-emerald-300">{notice}</p>}
    </div>
    <div className="grid min-h-0 flex-1 grid-cols-[minmax(210px,0.8fr)_minmax(0,2fr)]">
      <aside className="ib-scroll-region min-h-0 overflow-y-auto border-r border-white/10 p-3">
        {mode === "workflows" ? workflows.map(row => <button key={row.id} onClick={() => select(row.id)} className={`mb-2 w-full rounded border p-3 text-left text-xs ${selected === row.id ? "border-cyan-400/60 bg-cyan-400/10" : "border-white/10"}`}>
          <strong className="block break-words">{row.model}</strong>
          <span className="mt-1 block"><span className={workflowStatuses[row.status].color}>{workflowStatuses[row.status].label}</span> · {row.completed_actions} recorded · {row.uncertain_actions} uncertain</span>
          <span className="mt-1 block text-[10px] text-[var(--text-2)]">{new Date(row.updated_at).toLocaleString()} · {row.id.slice(0, 8)}</span>
        </button>) : requests.map(row => <button key={row.request_id} onClick={() => select(row.request_id)} className={`mb-2 w-full rounded border p-3 text-left text-xs ${selected === row.request_id ? "border-cyan-400/60 bg-cyan-400/10" : "border-white/10"}`}><strong>{row.request_id.slice(0, 12)}</strong><span className="mt-1 block text-[var(--text-2)]">{new Date(row.started_at).toLocaleString()} · {row.events} events</span></button>)}
        {(mode === "workflows" ? workflows : requests).length === 0 && <p className="p-3 text-xs text-[var(--text-2)]">{mode === "workflows" ? "No tool workflows recorded yet." : "No request timelines recorded yet."}</p>}
      </aside>
      <div className="ib-scroll-region min-h-0 min-w-0 overflow-y-auto p-4">
        {!selected && <p className="text-sm text-[var(--text-2)]">Choose a {mode === "workflows" ? "workflow" : "request"} to inspect.</p>}
        {run && mode === "workflows" && <div className="mb-4 rounded border border-white/10 p-3 text-xs">
          <p className="break-all font-mono">{run.id}</p>
          {run.error && <p className="mt-2">{run.error}</p>}
          {run.verification_status === "passed" && <p className="mt-2 text-emerald-300">Verification passed for the current workspace revision.</p>}
          {run.status === "paused" && run.uncertain_actions === 0 && <label className="mt-3 flex flex-wrap items-center gap-2">
            Reply limit for resume
            <input className="ib-field w-36 px-2 py-1" type="number" min={1} step={1}
              placeholder="Saved limit" value={replyLimit} onChange={event => setReplyLimit(event.target.value)} />
          </label>}
          <div className="mt-3 flex flex-wrap gap-2">
            <button className={button} disabled={busy || run.status !== "paused" || run.uncertain_actions > 0 ||
              (replyLimit !== "" && (!Number.isSafeInteger(Number(replyLimit)) || Number(replyLimit) < 1))}
              onClick={() => void act(() => api.resumeToolWorkflow(run.id, run.revision, replyLimit ? Number(replyLimit) : undefined))}>Resume workflow</button>
            <button className={button} disabled={busy || !["paused", "needs_review"].includes(run.status)} onClick={() => { if (window.confirm("End this workflow? Completed actions remain in effect. Nothing is rolled back.")) void act(() => api.endToolWorkflow(run.id, run.revision), "Workflow ended; recorded effects were not repeated or reverted"); }}>End workflow</button>
            {run.status === "running" && <button className={button} onClick={() => void act(() => api.stopGeneration(run.session_id), "Pause requested; waiting for the active step to stop")}>Pause workflow</button>}
          </div>
          {actions.filter(action => action.status === "uncertain").map(action => <div key={`${action.turn}/${action.ordinal}`} className="mt-3 rounded border border-amber-400/30 p-3">
            <strong className="text-amber-200">Uncertain outcome: {action.call.name}</strong><pre className="mt-2 max-h-40 overflow-auto whitespace-pre-wrap break-all">{JSON.stringify(action.call.arguments, null, 2)}</pre>
            <p className="mt-2 text-[var(--text-2)]">Check the target system or file before deciding. A completed action must not be run again.</p>
            <textarea aria-label="Verified action result" value={reviewedResult} onChange={event => setReviewedResult(event.target.value)} placeholder="Verified outcome to give back to the model, including partial effects or failure" className="ib-field mt-2 w-full p-2 text-xs" rows={3} />
            <label className="mt-2 flex items-center gap-2"><input type="checkbox" checked={reviewedSuccess} onChange={event => setReviewedSuccess(event.target.checked)} />Action succeeded</label>
            <div className="mt-2 flex flex-wrap gap-2"><button className={button} disabled={busy || !reviewedResult.trim()} onClick={() => void act(() => api.reviewWorkflowAction(run.id, run.revision, action.turn, action.ordinal, false, reviewedResult, reviewedSuccess), "Verified outcome recorded; this action will be reused without execution")}>Record verified result</button>
              <button className={button} disabled={busy} onClick={() => { if (window.confirm("Have you verified that this action had no effect? It may execute again, with current approval rules, when you resume.")) void act(() => api.reviewWorkflowAction(run.id, run.revision, action.turn, action.ordinal, true), "Action verified not run; pending execution will use current approval rules"); }}>Verified not run · allow execution</button></div>
          </div>)}
        </div>}
        {selected && <>
          <div className="mb-3 flex flex-wrap gap-2"><button className={button} disabled={busy} onClick={() => void act(async () => { const value = await api.exportRequestRegression(selected); setFixture(JSON.stringify(value, null, 2)); }, "Regression fixture prepared")}>Prepare regression case</button></div>
          {fixture && <div className="mb-4 rounded border border-white/10 p-3 text-xs"><p>Replay checks model output against recorded tool calls and supplied final-answer assertions. Tool results are simulated; no real tools execute.</p>
            <textarea aria-label="Regression case JSON" rows={8} className="ib-field mt-2 w-full p-2 font-mono text-[11px]" value={fixture} onChange={event => setFixture(event.target.value)} />
            <div className="mt-2 flex gap-2"><button className={button} onClick={() => { try { downloadCase(selected, JSON.parse(fixture)); } catch (reason) { setError(String(reason)); } }}>Export JSON</button><button className={button} disabled={busy} onClick={() => void act(async () => { const result = await api.replayRequestRegression(JSON.parse(fixture)); setReplayResult(JSON.stringify(result, null, 2)); }, "Regression passed · recorded tool sequence and final-answer checks matched")}>Replay with simulated tools</button></div>
            {replayResult && <pre className="mt-2 max-h-60 overflow-auto whitespace-pre-wrap break-all">{replayResult}</pre>}
            <p className="mt-2 text-[var(--text-2)]">Prompt text can be present in exports. Credential and media omissions must be replaced with reviewed fixtures before replay.</p>
          </div>}
          <ol className="space-y-2" aria-label="Request events">{events.map(event => <li key={event.sequence}><details className="rounded border border-white/10 p-3 text-xs"><summary className="cursor-pointer"><span className="font-semibold">{event.kind.replace(/_/g, " ")}</span><span className="ml-3 text-[var(--text-2)]">{new Date(event.at).toLocaleTimeString()} · #{event.sequence}</span></summary><pre className="mt-2 max-h-80 overflow-auto whitespace-pre-wrap break-all text-[11px]">{JSON.stringify(event.data, null, 2)}</pre></details></li>)}</ol>
        </>}
      </div>
    </div>
  </section>;
}

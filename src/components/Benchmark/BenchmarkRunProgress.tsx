import { useEffect, useState } from "react";
import type { BenchmarkStage } from "../../lib/tauri";

export interface BenchmarkActivity {
  label: string;
  trial?: { id: string; model: string; test: string; settings: string; startedAt: number };
  awaitingBackend?: boolean;
  finishing?: boolean;
}

export function benchmarkStageLabel(update: BenchmarkStage) {
  switch (update.stage) {
    case "loading_model": return "Loading model";
    case "checking_model": return "Checking loaded model";
    case "warming_up": return "Warming up model";
    case "evaluating_prompt": return "Processing prompt";
    case "generating": return "Generating answer";
    case "retrying_output": return `Retrying cut-off reply with ${update.max_tokens.toLocaleString()} output tokens`;
    case "checking_code": return "Running JavaScript tests";
    case "agent_turn": return `Waiting for model on tool turn ${update.turn} of up to ${update.total_turns}`;
    case "checking_tool": return `Checking ${update.tool} on turn ${update.turn}`;
  }
}

function TrialElapsed({ startedAt }: { startedAt: number }) {
  const [now, setNow] = useState(Date.now);
  useEffect(() => {
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, []);
  const seconds = Math.max(0, Math.floor((now - startedAt) / 1000));
  const elapsed = seconds < 60 ? `${seconds}s` : `${Math.floor(seconds / 60)}m ${seconds % 60}s`;
  return <span>Current trial {elapsed}</span>;
}

export function BenchmarkRunProgress({ activity, total, passed, failed, skipped, pauseRequested }: {
  activity: BenchmarkActivity;
  total: number;
  passed: number;
  failed: number;
  skipped: number;
  pauseRequested: boolean;
}) {
  const completed = passed + failed + skipped;
  const remaining = Math.max(0, total - completed);
  const percent = total ? Math.floor(100 * completed / total) : 0;
  const trial = activity.trial;
  const count = (value: number) => value.toLocaleString();

  return <section aria-label="Benchmark progress" className="mt-3 rounded-lg border px-3 py-2.5" style={{ background: "var(--surface-2)", borderColor: "var(--border-mid)" }}>
    <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
      <div className="flex min-w-0 flex-wrap items-baseline gap-x-2 gap-y-0.5" role="status">
        <span data-testid="benchmark-current-stage" className="text-sm font-semibold">{activity.label}</span>
        {trial && <span className="break-all text-xs" style={{ color: "var(--text-1)" }}>{trial.test} · {trial.model}</span>}
        {pauseRequested && !activity.finishing && <span className="text-xs text-amber-300">Pause requested</span>}
      </div>
      {total > 0 && <div className="text-xs font-semibold tabular-nums">{count(completed)} / {count(total)} saved · {percent}%</div>}
    </div>
    {total > 0 && <div role="progressbar" aria-label="Saved benchmark trials" aria-valuemin={0} aria-valuemax={total} aria-valuenow={completed} className="mt-2 h-1.5 overflow-hidden rounded-full" style={{ background: "var(--border-mid)" }}>
      <div className="h-full rounded-full bg-cyan-400" style={{ width: `${percent}%` }} />
    </div>}
    <div className="mt-2 flex flex-wrap items-center justify-between gap-x-4 gap-y-1 text-xs" style={{ color: "var(--text-2)" }}>
      {total > 0 && <span>{count(remaining)} remaining · {count(passed)} passed · {count(failed)} failed · {count(skipped)} skipped</span>}
      {trial && <><span>{trial.settings}</span><TrialElapsed key={trial.id} startedAt={trial.startedAt} /></>}
    </div>
  </section>;
}

import type { RuntimePerformanceMetrics } from "../../lib/types";
import { positiveMetric, tokenTimingDetails } from "../../lib/tokenMetrics";

const number = (value: number | null | undefined, suffix = "", digits = 0) =>
  value != null && Number.isFinite(value) && value >= 0
    ? `${value.toLocaleString(undefined, { maximumFractionDigits: digits })}${suffix}` : "Unavailable";

export function TokenStatsPanel({ metrics, activeRequestId }: {
  metrics: (Omit<RuntimePerformanceMetrics, "source" | "model" | "request_id" | "started_at" | "finished_at"> & { request_id?: string }) | null;
  activeRequestId?: string | null;
}) {
  const current = activeRequestId && metrics?.request_id !== activeRequestId ? null : metrics;
  const timings = current?.timings;
  const detail = tokenTimingDetails(timings);
  const stats = [
    ["Generation", number(positiveMetric(current?.decode_tokens_per_second), " tok/s", 1), "Output generation speed; excludes prompt processing."],
    ["First token", number(current?.time_to_first_token_ms, " ms"), "Observed from inference start to the first text, reasoning or tool delta. Model loading is separate. Buffered responses cannot provide this measurement."],
    ["Prompt processing", number(positiveMetric(current?.prompt_tokens_per_second), " tok/s", 1), "Backend speed for evaluating uncached input."],
    ["End-to-end", number(positiveMetric(current?.end_to_end_tokens_per_second), " tok/s", 1), "Output tokens divided by the measured inference duration, including prompt processing."],
    ["Input tokens", number(current?.prompt_tokens), "Total input tokens reported by the backend."],
    ["Output tokens", number(current?.completion_tokens), "Backend output count, including reasoning and tool-call tokens."],
    ["Total tokens", number(current?.total_tokens), "Input plus output tokens."],
    ["Elapsed inference", number(current?.elapsed_ms, " ms"), "Measured inference duration. Benchmark load time is reported separately."],
    ["Prefill time", number(timings?.prompt_ms, " ms", 1), "Backend prompt evaluation time."],
    ["Decode time", number(timings?.predicted_ms, " ms", 1), "Backend generation time."],
    ["Time per token", number(detail.millisecondsPerToken, " ms", 2), "Reciprocal of backend generation speed; lower is faster."],
    ["Cached input", number(timings?.cache_n, " tokens"), "Prompt tokens reused from the backend cache."],
    ["MTP acceptance", number(detail.draftAcceptance == null ? null : detail.draftAcceptance * 100, "%", 1), "Accepted draft tokens divided by generated draft tokens; unavailable when speculation is off or not reported."],
    ["Draft accepted / proposed", timings?.draft_n == null ? "Unavailable" : `${number(timings.draft_n_accepted)} / ${number(timings.draft_n)}`, "Backend speculative token counts; accepted drafts reduce full-model decode work."],
  ];
  return <section className="rounded border p-3" style={{ background: "var(--surface-1)", borderColor: "var(--border)" }} aria-label="Token statistics" data-testid="token-statistics">
    <div className="text-xs font-semibold">Token statistics</div>
    <p className="mt-1 text-[10px]" style={{ color: "var(--text-2)" }}>{activeRequestId ? "Live estimates until the backend reports final token counts." : "Most recent request. Measurements remain unavailable when the backend does not report them."}</p>
    <div className="mt-3 grid grid-cols-2 gap-2 md:grid-cols-4 xl:grid-cols-7">
      {stats.map(([label, value, hint]) => <div key={label} className="min-w-0 rounded p-2" style={{ background: "var(--surface-2)" }} title={hint}>
        <div className="text-[10px]" style={{ color: "var(--text-2)" }}>{label}</div>
        <div className="mt-1 break-words text-xs font-semibold tabular-nums" style={{ color: "var(--text-0)" }}>{value}</div>
      </div>)}
    </div>
  </section>;
}

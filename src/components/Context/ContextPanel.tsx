import { useEffect, useMemo, useState } from "react";
import { Square } from "lucide-react";
import type {
  ContextStatus,
  GenerationRequest,
  GpuStats,
  ModelInfo,
  ProcessStatusInfo,
  RuntimePerformanceMetrics,
} from "../../lib/types";
import {
  matchRecommendedLoadPreset,
  recommendedLoadPresets,
  speculationTypeIsEnabled,
} from "../../lib/modelLoadProfiles";

interface Props {
  status: ContextStatus;
  processStatus: ProcessStatusInfo | null;
  gpuStats: GpuStats | null;
  model: ModelInfo | null;
  onConfigureModel?: (trigger: HTMLElement | null) => void;
  onOpenBenchmarks?: () => void;
  onStopGeneration?: () => Promise<void> | void;
}

function formatNumber(value: number | null | undefined, digits = 0) {
  if (value == null || Number.isNaN(value)) return "n/a";
  return value.toLocaleString(undefined, {
    maximumFractionDigits: digits,
    minimumFractionDigits: digits,
  });
}

function formatRate(value: number | null | undefined) {
  if (value == null || Number.isNaN(value)) return "n/a";
  return `${value.toFixed(value >= 100 ? 0 : 1)} tok/s`;
}

function formatDuration(ms: number | null | undefined) {
  if (ms == null || Number.isNaN(ms)) return "n/a";
  if (ms < 1000) return `${Math.round(ms)} ms`;
  const totalSeconds = Math.floor(ms / 1000);
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = totalSeconds % 60;
  return minutes > 0 ? `${minutes}m ${seconds}s` : `${seconds}s`;
}

function formatTime(value: string | null | undefined) {
  if (!value) return "n/a";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "n/a";
  return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

function shortModelName(value: string | null | undefined) {
  if (!value) return "No model loaded";
  const file = value.split(/[\\/]/).pop() ?? value;
  return file.replace(/\.gguf$/i, "");
}

function formatKvCacheType(value: string | null | undefined) {
  if (!value) return null;
  return value.toLowerCase() === "f16" ? "FP16" : value.toUpperCase();
}

function formatKvCachePrecision(processStatus: ProcessStatusInfo | null) {
  const preview = processStatus?.last_launch_preview;
  if (!preview) return null;

  const keyType = formatKvCacheType(preview.cache_type_k);
  const valueType = formatKvCacheType(preview.cache_type_v);
  if (keyType && valueType) {
    return keyType === valueType
      ? `${keyType} K/V`
      : `K ${keyType} · V ${valueType}`;
  }

  return preview.kv_cache_precision === "auto"
    ? "AUTO"
    : `${formatKvCacheType(preview.kv_cache_precision)} K/V`;
}

function StatCard({
  label,
  value,
  detail,
  tone = "neutral",
}: {
  label: string;
  value: string;
  detail?: string;
  tone?: "neutral" | "good" | "warn" | "bad" | "info";
}) {
  const color =
    tone === "good"
      ? "#34d399"
      : tone === "warn"
      ? "#fbbf24"
      : tone === "bad"
      ? "#f87171"
      : tone === "info"
      ? "#38bdf8"
      : "var(--text-0)";

  return (
    <div
      className="min-w-0 rounded px-3 py-2"
      style={{ background: "var(--surface-2)", border: "1px solid var(--border)" }}
    >
      <div className="text-[10px] uppercase tracking-[0.12em]" style={{ color: "var(--text-2)" }}>
        {label}
      </div>
      <div className="mt-0.5 truncate text-base font-semibold" style={{ color }} title={value}>
        {value}
      </div>
      {detail && (
        <div className="truncate text-[11px]" style={{ color: "var(--text-1)" }} title={detail}>
          {detail}
        </div>
      )}
    </div>
  );
}

function LiveActivityPanel({
  activeGeneration,
  last,
  activeAgeMs,
}: {
  activeGeneration: GenerationRequest | null;
  last: RuntimePerformanceMetrics | null;
  activeAgeMs: number | null;
}) {
  const isActive = !!activeGeneration;
  const activeMatchesLast =
    !!activeGeneration?.id && !!last?.request_id && activeGeneration.id === last.request_id;
  const liveTokens = activeMatchesLast ? last?.completion_tokens ?? 0 : 0;
  const liveRate = activeMatchesLast ? last?.decode_tokens_per_second : null;
  const liveElapsed = activeMatchesLast ? last?.elapsed_ms : activeAgeMs;
  const pulseColor = isActive ? "#34d399" : "#64748b";

  return (
    <section
      className="rounded px-3 py-3"
      style={{ background: "var(--surface-1)", border: "1px solid var(--border)" }}
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="text-[10px] uppercase tracking-[0.18em]" style={{ color: "var(--text-2)" }}>
            Live Activity
          </div>
          <div className="mt-1 flex items-center gap-2">
            <span
              className="inline-block h-2.5 w-2.5 rounded-full"
              style={{
                background: pulseColor,
                boxShadow: isActive ? `0 0 0 6px rgba(52, 211, 153, 0.12)` : "none",
              }}
            />
            <span className="text-base font-semibold" style={{ color: "var(--text-0)" }}>
              {isActive ? "Generating" : "Idle"}
            </span>
          </div>
        </div>
        <div className="grid min-w-[280px] grid-cols-3 gap-2 text-right text-xs">
          <div>
            <div style={{ color: "var(--text-2)" }}>Elapsed</div>
            <div className="mt-1 font-medium tabular-nums" style={{ color: "var(--text-0)" }}>
              {formatDuration(liveElapsed)}
            </div>
          </div>
          <div>
            <div style={{ color: "var(--text-2)" }}>Output</div>
            <div className="mt-1 font-medium tabular-nums" style={{ color: "var(--text-0)" }}>
              {isActive ? formatNumber(liveTokens) : formatNumber(last?.completion_tokens)}
            </div>
          </div>
          <div>
            <div style={{ color: "var(--text-2)" }}>Rate</div>
            <div className="mt-1 font-medium tabular-nums" style={{ color: isActive ? "#34d399" : "var(--text-0)" }}>
              {formatRate(isActive ? liveRate : last?.decode_tokens_per_second)}
            </div>
          </div>
        </div>
      </div>

      <div className="mt-3 grid gap-3 md:grid-cols-3">
        <div>
          <div className="text-[10px] uppercase tracking-[0.14em]" style={{ color: "var(--text-2)" }}>
            Source
          </div>
          <div className="mt-1 truncate text-sm" style={{ color: "var(--text-0)" }}>
            {activeGeneration?.source ?? last?.source ?? "none"}
          </div>
        </div>
        <div>
          <div className="text-[10px] uppercase tracking-[0.14em]" style={{ color: "var(--text-2)" }}>
            Status
          </div>
          <div className="mt-1 truncate text-sm" style={{ color: "var(--text-0)" }}>
            {activeGeneration?.status ?? "no active request"}
          </div>
        </div>
        <div>
          <div className="text-[10px] uppercase tracking-[0.14em]" style={{ color: "var(--text-2)" }}>
            Request
          </div>
          <div
            className="mt-1 truncate font-mono text-xs"
            style={{ color: "var(--text-1)" }}
            title={activeGeneration?.id ?? last?.request_id ?? ""}
          >
            {activeGeneration?.id ?? last?.request_id ?? "n/a"}
          </div>
        </div>
      </div>
    </section>
  );
}

function Meter({
  value,
  label,
  detail,
  color,
}: {
  value: number;
  label: string;
  detail: string;
  color: string;
}) {
  return (
    <div>
      <div className="mb-2 flex items-center justify-between gap-3">
        <span className="text-xs" style={{ color: "var(--text-1)" }}>
          {label}
        </span>
        <span className="text-xs tabular-nums" style={{ color }}>
          {detail}
        </span>
      </div>
      <div className="h-2 overflow-hidden rounded-full" style={{ background: "var(--surface-2)" }}>
        <div
          className="h-full rounded-full transition-all duration-300"
          style={{ width: `${Math.max(0, Math.min(value, 100))}%`, background: color }}
        />
      </div>
    </div>
  );
}

export function ContextPanel({
  status,
  processStatus,
  gpuStats,
  model,
  onConfigureModel,
  onOpenBenchmarks,
  onStopGeneration,
}: Props) {
  const [now, setNow] = useState(() => Date.now());
  const [stoppingRequestId, setStoppingRequestId] = useState<string | null>(null);
  const [stopInFlight, setStopInFlight] = useState(false);
  const [stopError, setStopError] = useState<string | null>(null);

  useEffect(() => {
    const id = setInterval(() => setNow(Date.now()), 500);
    return () => clearInterval(id);
  }, []);

  const activeGeneration = processStatus?.active_generation ?? null;
  const last = processStatus?.last_generation_metrics ?? null;
  const kvCachePrecision = formatKvCachePrecision(processStatus);
  const launchPreview = processStatus?.last_launch_preview ?? null;
  const officialSampler = model && launchPreview
    ? matchRecommendedLoadPreset(model, launchPreview.args, launchPreview.reasoning_mode)
    : null;
  const hasOfficialSamplerProfile = model ? recommendedLoadPresets(model).length > 0 : false;
  const activeSpecType = launchPreview?.spec_type ?? null;
  const speculationActive = speculationTypeIsEnabled(activeSpecType);
  const kvPct = Math.round((status.fill_ratio || 0) * 100);
  const kvColor =
    kvPct > 95 ? "#f87171" : kvPct > 80 ? "#fbbf24" : kvPct > 50 ? "#38bdf8" : "#34d399";
  const gpuPct = gpuStats?.dedicated_mb ? (gpuStats.used_mb / gpuStats.dedicated_mb) * 100 : 0;
  const gpuColor = gpuPct > 92 ? "#f87171" : gpuPct > 80 ? "#fbbf24" : "#38bdf8";
  const activeAgeMs = useMemo(() => {
    if (!activeGeneration?.started_at) return null;
    const started = new Date(activeGeneration.started_at).getTime();
    return Number.isNaN(started) ? null : now - started;
  }, [activeGeneration?.started_at, now]);
  const stopRequested = !!activeGeneration && stoppingRequestId === activeGeneration.id;

  useEffect(() => {
    setStoppingRequestId(null);
    setStopInFlight(false);
    setStopError(null);
  }, [activeGeneration?.id]);

  const handleStopGeneration = async () => {
    if (!activeGeneration || !onStopGeneration || stopRequested) return;
    setStoppingRequestId(activeGeneration.id);
    setStopInFlight(true);
    setStopError(null);
    try {
      await onStopGeneration();
    } catch (error) {
      setStoppingRequestId(null);
      setStopError(error instanceof Error ? error.message : String(error));
    } finally {
      setStopInFlight(false);
    }
  };
  const requestPressure =
    processStatus?.scheduler_limit && processStatus.scheduler_limit > 0
      ? Math.round(((processStatus.active_requests ?? 0) / processStatus.scheduler_limit) * 100)
      : 0;
  const reasoningContinuity = !model?.supports_reasoning
    ? "Not required"
    : launchPreview?.reasoning_preserve
      ? "Carried forward"
      : "Fresh each turn";
  const mtpStatus = speculationActive
    ? launchPreview?.draft_model_path
      ? `Draft model ×${launchPreview?.spec_draft_n_max || 2}`
      : activeSpecType?.toLowerCase().includes("mtp")
        ? `Self-MTP ×${launchPreview?.spec_draft_n_max || 2}`
        : activeSpecType ?? "Active"
    : model?.supports_mtp
      ? "Available · off"
      : "Not detected";

  if (status.total_tokens === 0 && !processStatus?.model) {
    return (
      <div className="flex h-full items-center justify-center" style={{ color: "var(--text-1)" }}>
        <div className="text-center">
          <p className="text-xl font-semibold" style={{ color: "var(--text-0)" }}>
            Runtime Stats
          </p>
          <p className="mt-2 text-sm">Load a model to inspect live context, throughput, and backend health.</p>
        </div>
      </div>
    );
  }

  return (
    <div className="mx-auto flex h-full max-w-none flex-col gap-2 overflow-y-auto p-3 xl:max-w-7xl">
      <section
        className="rounded px-3 py-3"
        style={{ background: "var(--surface-1)", border: "1px solid var(--border)" }}
      >
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="min-w-0">
            <div className="text-[10px] uppercase tracking-[0.18em]" style={{ color: "var(--text-2)" }}>
              Runtime
            </div>
            <div className="mt-1 truncate text-lg font-semibold" style={{ color: "var(--text-0)" }}>
              {shortModelName(processStatus?.model)}
            </div>
            <div className="mt-1 text-xs" style={{ color: "var(--text-1)" }}>
              {processStatus?.backend ?? "backend n/a"} - {processStatus?.server_version ?? "version n/a"}
            </div>
          </div>

          <div className="flex flex-wrap gap-2">
            {model && onConfigureModel && (
              <button
                type="button"
                onClick={(event) => onConfigureModel(event.currentTarget)}
                className="rounded px-3 py-1 text-xs font-semibold"
                style={{ background: "#f4f4f4", color: "#171717", border: "none" }}
              >
                Official settings
              </button>
            )}
            {onOpenBenchmarks && (
              <button
                type="button"
                onClick={onOpenBenchmarks}
                className="rounded px-3 py-1 text-xs font-semibold"
                style={{ background: "var(--surface-2)", border: "1px solid var(--border)", color: "var(--text-0)" }}
              >
                Benchmark now
              </button>
            )}
            {onStopGeneration && (
              <button
                type="button"
                onClick={() => { void handleStopGeneration(); }}
                disabled={!activeGeneration || stopRequested}
                aria-label="Stop active generation"
                data-testid="context-stop-generation"
                title={activeGeneration
                  ? `Cancel the active ${activeGeneration.source} request without unloading the model`
                  : "No active generation to stop"}
                className="inline-flex items-center gap-2 rounded px-3 py-1 text-xs font-bold transition"
                style={{
                  background: activeGeneration ? "#dc2626" : "var(--surface-2)",
                  border: activeGeneration ? "1px solid #ef4444" : "1px solid var(--border)",
                  color: activeGeneration ? "#ffffff" : "var(--text-2)",
                  cursor: activeGeneration && !stopRequested ? "pointer" : "not-allowed",
                  opacity: activeGeneration ? 1 : 0.58,
                }}
              >
                <Square size={10} fill="currentColor" />
                {stopInFlight ? "Stopping..." : stopRequested ? "Stop requested" : "STOP generation"}
              </button>
            )}
            <span
              className="rounded px-2 py-1 text-xs"
              style={{
                background:
                  processStatus?.state === "Running"
                    ? "rgba(52,211,153,0.1)"
                    : "rgba(251,191,36,0.12)",
                border: "1px solid var(--border)",
                color: processStatus?.state === "Running" ? "#34d399" : "#fbbf24",
              }}
            >
              {processStatus?.state ?? "Unknown"}
            </span>
            <span
              className="rounded px-2 py-1 text-xs"
              style={{
                background:
                  processStatus?.api_state === "Running"
                    ? "rgba(52,211,153,0.08)"
                    : "rgba(107,114,128,0.12)",
                border: "1px solid var(--border)",
                color: processStatus?.api_state === "Running" ? "#34d399" : "var(--text-1)",
              }}
            >
              API {processStatus?.api_state ?? "Unknown"}
            </span>
            {activeGeneration && (
              <span
                className="rounded px-2 py-1 text-xs"
                style={{
                  background: "rgba(52,211,153,0.1)",
                  border: "1px solid rgba(52,211,153,0.22)",
                  color: "#34d399",
                }}
              >
                Generating {formatDuration(activeAgeMs)}
              </span>
            )}
          </div>
        </div>
        {stopError && (
          <div className="mt-2 text-right text-xs" role="alert" style={{ color: "#f87171" }}>
            Stop failed: {stopError}
          </div>
        )}
      </section>

      <section
        className="rounded px-3 py-3"
        style={{ background: "linear-gradient(135deg, rgba(59,130,246,0.07), rgba(139,92,246,0.04))", border: "1px solid rgba(96,165,250,0.20)" }}
        aria-label="Runtime health"
        data-testid="runtime-health-dashboard"
      >
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
          <div>
            <div className="text-[10px] uppercase tracking-[0.18em]" style={{ color: "var(--text-2)" }}>Runtime health</div>
            <div className="mt-1 text-xs" style={{ color: "var(--text-1)" }}>Live launch truth and quality safeguards for the active model.</div>
          </div>
          <span className="rounded-full px-2 py-1 text-[10px]" style={{ background: "rgba(52,211,153,0.10)", border: "1px solid rgba(52,211,153,0.22)", color: "#6ee7b7" }}>
            {processStatus?.state === "Running" ? "Runtime ready" : processStatus?.state ?? "Unknown"}
          </span>
        </div>
        <div className="grid gap-2 sm:grid-cols-2 xl:grid-cols-5">
          <StatCard
            label="Sampler health"
            value={officialSampler ? "Official" : hasOfficialSamplerProfile && launchPreview ? "Custom" : "Model defaults"}
            detail={officialSampler?.name ?? (hasOfficialSamplerProfile ? "Launch defaults do not match an official profile" : "No model-specific sampler profile is required")}
            tone={officialSampler ? "good" : hasOfficialSamplerProfile ? "warn" : "info"}
          />
          <StatCard
            label="Reasoning continuity"
            value={reasoningContinuity}
            detail={launchPreview?.reasoning_mode ? `Reasoning ${launchPreview.reasoning_mode}` : "No active reasoning override"}
            tone="info"
          />
          <StatCard
            label="Context"
            value={`${formatNumber(status.used_tokens)} / ${formatNumber(status.total_tokens)}`}
            detail={`${kvPct}% occupied · ${formatNumber(Math.max(status.total_tokens - status.used_tokens, 0))} free`}
            tone={kvPct > 80 ? "warn" : "good"}
          />
          <StatCard
            label="KV cache"
            value={kvCachePrecision ?? "Unknown"}
            detail={launchPreview?.kv_cache_precision === "q8_0" || launchPreview?.kv_cache_precision === "q4_0" ? "Quantised for lower VRAM" : "Full-quality cache"}
            tone={launchPreview?.kv_cache_precision === "q4_0" ? "warn" : "good"}
          />
          <StatCard
            label="MTP status"
            value={mtpStatus}
            detail={model?.supports_mtp ? "Native prediction heads verified" : "No native MTP tensors detected"}
            tone={speculationActive ? "good" : model?.supports_mtp ? "warn" : "neutral"}
          />
        </div>
      </section>

      <section className="grid gap-2 md:grid-cols-2 xl:grid-cols-4">
        <StatCard
          label="Decode Speed"
          value={formatRate(last?.decode_tokens_per_second)}
          detail="last completion"
          tone="good"
        />
        <StatCard
          label="End-to-End"
          value={formatRate(last?.end_to_end_tokens_per_second)}
          detail={`elapsed ${formatDuration(last?.elapsed_ms)}`}
          tone="info"
        />
        <StatCard
          label="Prefill"
          value={formatRate(last?.prompt_tokens_per_second)}
          detail={`${formatNumber(last?.prompt_tokens)} prompt tokens`}
          tone="info"
        />
        <StatCard
          label="Output"
          value={formatNumber(last?.completion_tokens)}
          detail={`${formatNumber(last?.total_tokens)} total tokens`}
          tone="neutral"
        />
      </section>

      <section className="grid gap-2 xl:grid-cols-3">
        <div
          className="rounded px-3 py-3"
          style={{ background: "var(--surface-1)", border: "1px solid var(--border)" }}
        >
          <div className="flex items-center justify-between gap-2">
            <div className="text-[10px] uppercase tracking-[0.18em]" style={{ color: "var(--text-2)" }}>
              KV Cache
            </div>
            {kvCachePrecision && (
              <span
                className="rounded px-1.5 py-0.5 text-[10px] font-semibold tracking-wide"
                style={{
                  background: "rgba(56, 189, 248, 0.1)",
                  border: "1px solid rgba(56, 189, 248, 0.25)",
                  color: "#7dd3fc",
                }}
                title="Active llama.cpp key/value cache precision"
              >
                {kvCachePrecision}
              </span>
            )}
          </div>
          <div className="mt-3">
            <Meter
              value={kvPct}
              label={`${status.used_tokens.toLocaleString()} / ${status.total_tokens.toLocaleString()} tokens`}
              detail={`${kvPct}% fill`}
              color={kvColor}
            />
          </div>
          <div className="mt-3 grid grid-cols-3 gap-2 text-xs">
            <div>
              <div style={{ color: "var(--text-2)" }}>Pinned</div>
              <div className="mt-1 font-medium" style={{ color: "var(--text-0)" }}>
                {status.pinned_tokens.toLocaleString()}
              </div>
            </div>
            <div>
              <div style={{ color: "var(--text-2)" }}>Rolling</div>
              <div className="mt-1 font-medium" style={{ color: "var(--text-0)" }}>
                {status.rolling_tokens.toLocaleString()}
              </div>
            </div>
            <div>
              <div style={{ color: "var(--text-2)" }}>Free</div>
              <div className="mt-1 font-medium" style={{ color: "var(--text-0)" }}>
                {Math.max(status.total_tokens - status.used_tokens, 0).toLocaleString()}
              </div>
            </div>
          </div>
        </div>

        <div
          className="rounded px-3 py-3"
          style={{ background: "var(--surface-1)", border: "1px solid var(--border)" }}
        >
          <div className="text-[10px] uppercase tracking-[0.18em]" style={{ color: "var(--text-2)" }}>
            Request Scheduler
          </div>
          <div className="mt-3">
            <Meter
              value={requestPressure}
              label={`${processStatus?.active_requests ?? 0} active - ${processStatus?.queued_requests ?? 0} queued`}
              detail={`${processStatus?.scheduler_limit ?? 0} slots`}
              color={requestPressure > 80 ? "#fbbf24" : "#34d399"}
            />
          </div>
          <div className="mt-3 grid grid-cols-2 gap-2 text-xs">
            <div>
              <div style={{ color: "var(--text-2)" }}>Parallel</div>
              <div className="mt-1 font-medium" style={{ color: "var(--text-0)" }}>
                {formatNumber(processStatus?.parallel_slots)}
              </div>
            </div>
            <div>
              <div style={{ color: "var(--text-2)" }}>Slots Seen</div>
              <div className="mt-1 font-medium" style={{ color: "var(--text-0)" }}>
                {formatNumber(processStatus?.slot_count)}
              </div>
            </div>
          </div>
        </div>

        <div
          className="rounded px-3 py-3"
          style={{ background: "var(--surface-1)", border: "1px solid var(--border)" }}
        >
          <div className="text-[10px] uppercase tracking-[0.18em]" style={{ color: "var(--text-2)" }}>
            GPU Memory
          </div>
          {gpuStats ? (
            <>
              <div className="mt-3">
                <Meter
                  value={gpuPct}
                  label={gpuStats.name}
                  detail={`${gpuStats.used_mb.toLocaleString()} / ${gpuStats.dedicated_mb.toLocaleString()} MB`}
                  color={gpuColor}
                />
              </div>
              <div className="mt-4 text-xs" style={{ color: "var(--text-1)" }}>
                Free {gpuStats.free_mb.toLocaleString()} MB - System RAM {gpuStats.system_ram_mb.toLocaleString()} MB
              </div>
            </>
          ) : (
            <div className="mt-3 text-sm" style={{ color: "var(--text-1)" }}>
              GPU stats unavailable. Install NVIDIA tools or use a supported GPU backend.
            </div>
          )}
        </div>
      </section>

      <section className="grid gap-2 md:grid-cols-2 xl:grid-cols-4">
        <StatCard
          label="Model Load"
          value={processStatus?.model_load_state ?? "n/a"}
          detail={`startup ${formatDuration(processStatus?.startup_duration_ms)}`}
        />
        <StatCard
          label="Launch Context"
          value={formatNumber(processStatus?.last_launch_preview?.context_size)}
          detail={`${processStatus?.last_launch_preview?.parallel_slots ?? "n/a"} parallel slots`}
        />
        <StatCard
          label="Last Request"
          value={last?.source ?? "n/a"}
          detail={`finished ${formatTime(last?.finished_at)}`}
        />
      </section>

      <LiveActivityPanel
        activeGeneration={activeGeneration}
        last={last}
        activeAgeMs={activeAgeMs}
      />

      <section
        className="rounded px-3 py-3"
        style={{ background: "var(--surface-1)", border: "1px solid var(--border)" }}
      >
        <div className="text-[10px] uppercase tracking-[0.18em]" style={{ color: "var(--text-2)" }}>
          Compaction And Pressure
        </div>
        <p className="mt-2 text-sm leading-6" style={{ color: "var(--text-1)" }}>
          {status.last_compaction_action ??
            "No compaction action recorded yet. Runtime pressure events will appear here when usage crosses strategy thresholds."}
        </p>
      </section>
    </div>
  );
}

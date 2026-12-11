import { useEffect, useMemo, useState, type DragEvent, type ReactNode } from "react";
import { Activity, BarChart3, ChevronLeft, ChevronRight, GripVertical, LayoutDashboard, RotateCcw, Rows3, Square } from "lucide-react";
import { TokenStatsPanel } from "../common/TokenStatsPanel";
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

type ContextView = "overview" | "telemetry" | "compact";

interface TelemetrySample {
  capturedAt: number;
  context: number;
  gpu: number;
  scheduler: number;
  decode: number;
  prefill: number;
}

const CONTEXT_VIEW_STORAGE_KEY = "inference-bridge.context-view";
const TELEMETRY_LAYOUT_STORAGE_KEY = "inference-bridge.telemetry-layout";

const DEFAULT_TELEMETRY_PANEL_ORDER = [
  "gauges",
  "throughput",
  "pressure",
  "tokens",
  "kv",
  "mtp",
  "scheduler",
  "output",
  "activity",
] as const;

type TelemetryPanelId = (typeof DEFAULT_TELEMETRY_PANEL_ORDER)[number];

function initialContextView(): ContextView {
  try {
    const stored = window.localStorage.getItem(CONTEXT_VIEW_STORAGE_KEY);
    if (stored === "overview" || stored === "telemetry" || stored === "compact") return stored;
  } catch {
    // A blocked storage API should not prevent the diagnostics page from opening.
  }
  return "telemetry";
}

function initialTelemetryPanelOrder(): TelemetryPanelId[] {
  try {
    const parsed = JSON.parse(window.localStorage.getItem(TELEMETRY_LAYOUT_STORAGE_KEY) ?? "null");
    if (
      Array.isArray(parsed) &&
      parsed.length === DEFAULT_TELEMETRY_PANEL_ORDER.length &&
      DEFAULT_TELEMETRY_PANEL_ORDER.every((panel) => parsed.includes(panel))
    ) {
      return parsed as TelemetryPanelId[];
    }
  } catch {
    // Invalid or blocked storage falls back to the curated telemetry layout.
  }
  return [...DEFAULT_TELEMETRY_PANEL_ORDER];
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
  if (value.toLowerCase() === "f8_e4m3") return "FP8 E4M3";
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
  help,
}: {
  label: string;
  value: string;
  detail?: string;
  tone?: "neutral" | "good" | "warn" | "bad" | "info";
  help?: string;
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
      title={help ?? `${label}: ${detail ?? value}`}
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
  const liveElapsed = isActive ? (activeMatchesLast ? last?.elapsed_ms : activeAgeMs) : last?.elapsed_ms;
  const pulseColor = isActive ? "#34d399" : "#64748b";

  return (
    <section
      className="rounded px-3 py-3"
      style={{ background: "var(--surface-1)", border: "1px solid var(--border)" }}
      title="Shows the active generation, elapsed time, output count, speed, request source, and request identifier."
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
    <div title={`${label}: ${detail}`}>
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

function ContextViewSwitcher({
  value,
  onChange,
}: {
  value: ContextView;
  onChange: (view: ContextView) => void;
}) {
  const views: Array<{
    id: ContextView;
    label: string;
    detail: string;
    icon: typeof LayoutDashboard;
  }> = [
    { id: "telemetry", label: "Telemetry", detail: "Charts and pressure", icon: Activity },
    { id: "overview", label: "Overview", detail: "Cards and health", icon: LayoutDashboard },
    { id: "compact", label: "Compact", detail: "Dense diagnostics", icon: Rows3 },
  ];

  return (
    <div
      className="flex flex-wrap items-center justify-between gap-2 rounded px-2 py-2"
      style={{ background: "var(--surface-1)", border: "1px solid var(--border)" }}
    >
      <div className="flex items-center gap-2 px-1">
        <BarChart3 size={14} style={{ color: "#38bdf8" }} />
        <div>
          <div className="text-[10px] uppercase tracking-[0.18em]" style={{ color: "var(--text-2)" }}>
            Context view
          </div>
          <div className="text-[11px]" style={{ color: "var(--text-1)" }}>
            Switch layouts without interrupting the runtime
          </div>
        </div>
      </div>
      <div
        className="grid min-w-[390px] grid-cols-3 gap-1 rounded p-1 max-sm:min-w-0 max-sm:w-full"
        style={{ background: "var(--surface-0)" }}
        role="group"
        aria-label="Context dashboard view"
        data-testid="context-view-switcher"
      >
        {views.map(({ id, label, detail, icon: Icon }) => {
          const selected = value === id;
          return (
            <button
              key={id}
              type="button"
              aria-pressed={selected}
              onClick={() => onChange(id)}
              title={`${label}: ${detail}. Switching views does not interrupt the loaded model or active request.`}
              className="flex min-w-0 items-center gap-2 rounded px-2 py-1.5 text-left transition-colors"
              style={{
                color: selected ? "#e0f2fe" : "var(--text-1)",
                background: selected ? "rgba(56, 189, 248, 0.12)" : "transparent",
                border: selected ? "1px solid rgba(56, 189, 248, 0.28)" : "1px solid transparent",
              }}
            >
              <Icon size={14} aria-hidden="true" />
              <span className="min-w-0">
                <span className="block truncate text-xs font-semibold">{label}</span>
                <span className="block truncate text-[9px] max-sm:hidden" style={{ color: "var(--text-2)" }}>
                  {detail}
                </span>
              </span>
            </button>
          );
        })}
      </div>
    </div>
  );
}

function RadialGauge({
  label,
  value,
  detail,
  color,
}: {
  label: string;
  value: number;
  detail: string;
  color: string;
}) {
  const bounded = Math.max(0, Math.min(value, 100));
  const radius = 52;
  const circumference = 2 * Math.PI * radius;
  const offset = circumference * (1 - bounded / 100);

  return (
    <div className="ib-context-radial-card" title={`${label} occupancy: ${detail}`}>
      <div className="relative h-[148px] w-[148px] shrink-0">
        <svg
          className="h-full w-full -rotate-90"
          viewBox="0 0 128 128"
          role="img"
          aria-label={`${label}: ${Math.round(bounded)} percent`}
        >
          <circle cx="64" cy="64" r={radius} fill="none" stroke="rgba(255,255,255,0.055)" strokeWidth="9" />
          <circle
            className="ib-context-radial-value"
            cx="64"
            cy="64"
            r={radius}
            fill="none"
            stroke={color}
            strokeWidth="9"
            strokeLinecap="round"
            strokeDasharray={circumference}
            strokeDashoffset={offset}
          />
          <circle cx="64" cy="64" r="40" fill="var(--surface-0)" stroke="var(--border)" />
        </svg>
        <div className="absolute inset-0 flex flex-col items-center justify-center text-center">
          <span className="text-2xl font-semibold tabular-nums" style={{ color }}>
            {Math.round(bounded)}%
          </span>
          <span className="mt-1 text-[9px] uppercase tracking-[0.2em]" style={{ color: "var(--text-2)" }}>
            {label}
          </span>
        </div>
      </div>
      <div className="min-w-0 text-center">
        <div className="truncate text-xs" style={{ color: "var(--text-1)" }} title={detail}>
          {detail}
        </div>
      </div>
    </div>
  );
}

function chartPoints(values: number[], width: number, height: number, maximum: number) {
  if (values.length === 0) return "";
  const safeMaximum = Math.max(maximum, 1);
  const lastIndex = Math.max(values.length - 1, 1);
  return values
    .map((value, index) => {
      const x = (index / lastIndex) * width;
      const y = height - (Math.max(0, Math.min(value, safeMaximum)) / safeMaximum) * height;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
}

function TelemetryChart({
  title,
  subtitle,
  series,
  fixedMaximum,
}: {
  title: string;
  subtitle: string;
  series: Array<{ label: string; color: string; values: number[]; current: string }>;
  fixedMaximum?: number;
}) {
  const values = series.flatMap((item) => item.values);
  const maximum = fixedMaximum ?? Math.max(1, ...values) * 1.12;

  return (
    <div className="ib-context-chart-card" title={`${title}: ${subtitle}`}>
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="text-[10px] uppercase tracking-[0.18em]" style={{ color: "var(--text-2)" }}>
            {title}
          </div>
          <div className="mt-1 text-xs" style={{ color: "var(--text-1)" }}>
            {subtitle}
          </div>
        </div>
        <div className="flex flex-wrap justify-end gap-3">
          {series.map((item) => (
            <div key={item.label} className="text-right">
              <div className="flex items-center justify-end gap-1.5 text-[10px]" style={{ color: "var(--text-2)" }}>
                <span className="h-1.5 w-1.5 rounded-full" style={{ background: item.color, boxShadow: `0 0 8px ${item.color}` }} />
                {item.label}
              </div>
              <div className="mt-0.5 text-sm font-semibold tabular-nums" style={{ color: item.color }}>
                {item.current}
              </div>
            </div>
          ))}
        </div>
      </div>
      <div className="mt-4 h-[176px] w-full">
        <svg
          className="h-full w-full overflow-visible"
          viewBox="0 0 600 160"
          preserveAspectRatio="none"
          role="img"
          aria-label={`${title} history`}
        >
          <defs>
            <linearGradient id={`chart-fade-${title.replace(/\W/g, "-")}`} x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#38bdf8" stopOpacity="0.16" />
              <stop offset="100%" stopColor="#38bdf8" stopOpacity="0" />
            </linearGradient>
          </defs>
          {[0, 1, 2, 3, 4].map((line) => (
            <line
              key={line}
              x1="0"
              x2="600"
              y1={line * 40}
              y2={line * 40}
              stroke="rgba(255,255,255,0.055)"
              strokeWidth="1"
              vectorEffect="non-scaling-stroke"
            />
          ))}
          {[0, 1, 2, 3, 4, 5, 6].map((line) => (
            <line
              key={line}
              x1={line * 100}
              x2={line * 100}
              y1="0"
              y2="160"
              stroke="rgba(255,255,255,0.035)"
              strokeWidth="1"
              vectorEffect="non-scaling-stroke"
            />
          ))}
          {series.map((item) => (
            <polyline
              key={item.label}
              points={chartPoints(item.values, 600, 160, maximum)}
              fill="none"
              stroke={item.color}
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
              vectorEffect="non-scaling-stroke"
            />
          ))}
        </svg>
      </div>
      <div className="mt-2 flex justify-between text-[9px] uppercase tracking-[0.14em]" style={{ color: "var(--text-3)" }}>
        <span>Older</span>
        <span>{values.length > 1 ? `${Math.min(values.length, 72)} samples` : "Waiting for live samples"}</span>
        <span>Now</span>
      </div>
    </div>
  );
}

function TokenMap({ status }: { status: ContextStatus }) {
  const total = Math.max(status.total_tokens, 1);
  const activeTokens = Math.max(status.used_tokens - status.pinned_tokens - status.rolling_tokens, 0);
  const freeTokens = Math.max(status.total_tokens - status.used_tokens, 0);
  const segments = [
    { label: "Pinned", value: status.pinned_tokens, color: "#a78bfa" },
    { label: "Rolling", value: status.rolling_tokens, color: "#38bdf8" },
    { label: "Active", value: activeTokens, color: "#34d399" },
    { label: "Free", value: freeTokens, color: "rgba(255,255,255,0.08)" },
  ];

  return (
    <div className="ib-context-chart-card" title="Shows how pinned, rolling, active, and free tokens divide the current context window.">
      <div className="text-[10px] uppercase tracking-[0.18em]" style={{ color: "var(--text-2)" }}>
        Token topology
      </div>
      <div className="mt-1 text-xs" style={{ color: "var(--text-1)" }}>
        How the active context window is allocated
      </div>
      <div className="mt-6 flex h-5 overflow-hidden rounded-full" style={{ background: "var(--surface-0)" }}>
        {segments.map((segment) => (
          <div
            key={segment.label}
            className="ib-context-token-segment h-full"
            style={{ width: `${(segment.value / total) * 100}%`, background: segment.color }}
            title={`${segment.label}: ${segment.value.toLocaleString()} tokens`}
          />
        ))}
      </div>
      <div className="mt-5 grid grid-cols-2 gap-x-5 gap-y-4 sm:grid-cols-4">
        {segments.map((segment) => (
          <div key={segment.label}>
            <div className="flex items-center gap-2 text-[10px] uppercase tracking-[0.12em]" style={{ color: "var(--text-2)" }}>
              <span className="h-2 w-2 rounded-sm" style={{ background: segment.color }} />
              {segment.label}
            </div>
            <div className="mt-1 text-base font-semibold tabular-nums" style={{ color: "var(--text-0)" }}>
              {formatNumber(segment.value)}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

const telemetryPanelClasses: Record<TelemetryPanelId, string> = {
  gauges: "col-span-12 xl:col-span-4",
  throughput: "col-span-12 xl:col-span-8",
  pressure: "col-span-12 xl:col-span-6",
  tokens: "col-span-12 xl:col-span-6",
  kv: "col-span-12 sm:col-span-6 xl:col-span-3",
  mtp: "col-span-12 sm:col-span-6 xl:col-span-3",
  scheduler: "col-span-12 sm:col-span-6 xl:col-span-3",
  output: "col-span-12 sm:col-span-6 xl:col-span-3",
  activity: "col-span-12",
};

const telemetryPanelHints: Record<TelemetryPanelId, string> = {
  gauges: "Live context-window and dedicated GPU-memory occupancy. Colours shift as pressure increases.",
  throughput: "Recent decode and prompt-processing speed reported by the llama.cpp runtime.",
  pressure: "Recent context, VRAM, and request-scheduler occupancy on the same percentage scale.",
  tokens: "Breakdown of pinned, rolling, actively used, and free positions in the context window.",
  kv: "The active key/value cache precision. Lower precision saves VRAM; FP16 prioritises quality.",
  mtp: "Current speculative-decoding state, including native self-MTP when supported by the model.",
  scheduler: "Active and queued requests compared with the runtime's parallel request limit.",
  output: "Token count, elapsed time, and source of the most recently completed response.",
  activity: "The currently generating request, or the most recent request when the runtime is idle.",
};

function TelemetryPanelFrame({
  id,
  index,
  total,
  arranging,
  dragging,
  dropTarget,
  onMove,
  onDragStart,
  onDragOver,
  onDrop,
  onDragEnd,
  children,
}: {
  id: TelemetryPanelId;
  index: number;
  total: number;
  arranging: boolean;
  dragging: boolean;
  dropTarget: boolean;
  onMove: (offset: -1 | 1) => void;
  onDragStart: (event: DragEvent<HTMLDivElement>) => void;
  onDragOver: (event: DragEvent<HTMLDivElement>) => void;
  onDrop: (event: DragEvent<HTMLDivElement>) => void;
  onDragEnd: () => void;
  children: ReactNode;
}) {
  return (
    <div
      className={`ib-context-layout-panel relative min-w-0 ${telemetryPanelClasses[id]} ${dragging ? "is-dragging" : ""} ${dropTarget ? "is-drop-target" : ""}`}
      draggable={arranging}
      onDragStart={onDragStart}
      onDragOver={onDragOver}
      onDrop={onDrop}
      onDragEnd={onDragEnd}
      data-panel-id={id}
      title={telemetryPanelHints[id]}
    >
      {arranging && (
        <div className="ib-context-arrange-controls" role="toolbar" aria-label={`Arrange ${id} panel`}>
          <GripVertical size={13} aria-hidden="true" />
          <span className="max-sm:hidden">Drag</span>
          <button
            type="button"
            onClick={() => onMove(-1)}
            disabled={index === 0}
            aria-label={`Move ${id} panel earlier`}
            title={`Move ${id} panel one position earlier`}
          >
            <ChevronLeft size={13} />
          </button>
          <button
            type="button"
            onClick={() => onMove(1)}
            disabled={index === total - 1}
            aria-label={`Move ${id} panel later`}
            title={`Move ${id} panel one position later`}
          >
            <ChevronRight size={13} />
          </button>
        </div>
      )}
      {children}
    </div>
  );
}

function TelemetryView({
  status,
  processStatus,
  gpuStats,
  activeGeneration,
  activeAgeMs,
  last,
  kvPct,
  kvColor,
  gpuPct,
  gpuColor,
  requestPressure,
  kvCachePrecision,
  mtpStatus,
  history,
}: {
  status: ContextStatus;
  processStatus: ProcessStatusInfo | null;
  gpuStats: GpuStats | null;
  activeGeneration: GenerationRequest | null;
  activeAgeMs: number | null;
  last: RuntimePerformanceMetrics | null;
  kvPct: number;
  kvColor: string;
  gpuPct: number;
  gpuColor: string;
  requestPressure: number;
  kvCachePrecision: string | null;
  mtpStatus: string;
  history: TelemetrySample[];
}) {
  const decodeValues = history.map((sample) => sample.decode);
  const prefillValues = history.map((sample) => sample.prefill);
  const contextValues = history.map((sample) => sample.context);
  const gpuValues = history.map((sample) => sample.gpu);
  const schedulerValues = history.map((sample) => sample.scheduler);
  const [panelOrder, setPanelOrder] = useState<TelemetryPanelId[]>(initialTelemetryPanelOrder);
  const [arranging, setArranging] = useState(false);
  const [draggedPanel, setDraggedPanel] = useState<TelemetryPanelId | null>(null);
  const [dropTarget, setDropTarget] = useState<TelemetryPanelId | null>(null);

  useEffect(() => {
    try {
      window.localStorage.setItem(TELEMETRY_LAYOUT_STORAGE_KEY, JSON.stringify(panelOrder));
    } catch {
      // The active arrangement still works when persistent storage is unavailable.
    }
  }, [panelOrder]);

  const movePanel = (panel: TelemetryPanelId, offset: -1 | 1) => {
    setPanelOrder((current) => {
      const sourceIndex = current.indexOf(panel);
      const targetIndex = sourceIndex + offset;
      if (sourceIndex < 0 || targetIndex < 0 || targetIndex >= current.length) return current;
      const next = [...current];
      [next[sourceIndex], next[targetIndex]] = [next[targetIndex], next[sourceIndex]];
      return next;
    });
  };

  const placePanelBefore = (source: TelemetryPanelId, target: TelemetryPanelId) => {
    if (source === target) return;
    setPanelOrder((current) => {
      const withoutSource = current.filter((panel) => panel !== source);
      const targetIndex = withoutSource.indexOf(target);
      if (targetIndex < 0) return current;
      withoutSource.splice(targetIndex, 0, source);
      return withoutSource;
    });
  };

  const handlePanelDragStart = (panel: TelemetryPanelId, event: DragEvent<HTMLDivElement>) => {
    if (!arranging) {
      event.preventDefault();
      return;
    }
    event.dataTransfer.effectAllowed = "move";
    event.dataTransfer.setData("text/plain", panel);
    setDraggedPanel(panel);
  };

  const handlePanelDragOver = (panel: TelemetryPanelId, event: DragEvent<HTMLDivElement>) => {
    if (!arranging || !draggedPanel || draggedPanel === panel) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = "move";
    setDropTarget(panel);
  };

  const handlePanelDrop = (panel: TelemetryPanelId, event: DragEvent<HTMLDivElement>) => {
    if (!arranging) return;
    event.preventDefault();
    const source = (draggedPanel ?? event.dataTransfer.getData("text/plain")) as TelemetryPanelId;
    if (DEFAULT_TELEMETRY_PANEL_ORDER.includes(source)) placePanelBefore(source, panel);
    setDraggedPanel(null);
    setDropTarget(null);
  };

  const finishPanelDrag = () => {
    setDraggedPanel(null);
    setDropTarget(null);
  };

  const renderPanel = (panel: TelemetryPanelId) => {
    switch (panel) {
      case "gauges":
        return (
          <div className="ib-context-chart-card flex items-center justify-around gap-1 max-sm:flex-col">
            <RadialGauge
              label="Context"
              value={kvPct}
              detail={`${formatNumber(status.used_tokens)} / ${formatNumber(status.total_tokens)} tokens`}
              color={kvColor}
            />
            <RadialGauge
              label="VRAM"
              value={gpuPct}
              detail={gpuStats ? `${formatNumber(gpuStats.used_mb)} / ${formatNumber(gpuStats.dedicated_mb)} MB` : "GPU stats unavailable"}
              color={gpuColor}
            />
          </div>
        );
      case "throughput":
        return (
          <TelemetryChart
            title="Throughput trace"
            subtitle="Recent decode and prompt-processing speed"
            series={[
              { label: "Decode", color: "#34d399", values: decodeValues, current: formatRate(last?.decode_tokens_per_second) },
              { label: "Prefill", color: "#38bdf8", values: prefillValues, current: formatRate(last?.prompt_tokens_per_second) },
            ]}
          />
        );
      case "pressure":
        return (
          <TelemetryChart
            title="Resource pressure"
            subtitle="Context, VRAM and scheduler occupancy"
            fixedMaximum={100}
            series={[
              { label: "Context", color: kvColor, values: contextValues, current: `${kvPct}%` },
              { label: "VRAM", color: gpuColor, values: gpuValues, current: `${Math.round(gpuPct)}%` },
              { label: "Scheduler", color: "#a78bfa", values: schedulerValues, current: `${requestPressure}%` },
            ]}
          />
        );
      case "tokens":
        return <TokenMap status={status} />;
      case "kv":
        return <StatCard label="KV precision" value={kvCachePrecision ?? "Unknown"} detail="Active key/value cache" tone="info" />;
      case "mtp":
        return <StatCard label="MTP / speculation" value={mtpStatus} detail="Current launch state" tone={mtpStatus.includes("off") ? "warn" : "good"} />;
      case "scheduler":
        return <StatCard label="Scheduler" value={`${processStatus?.active_requests ?? 0} active`} detail={`${processStatus?.queued_requests ?? 0} queued · ${processStatus?.scheduler_limit ?? 0} slots`} tone={requestPressure > 80 ? "warn" : "good"} />;
      case "output":
        return <StatCard label="Last output" value={`${formatNumber(last?.completion_tokens)} tokens`} detail={`${formatDuration(last?.elapsed_ms)} · ${last?.source ?? "n/a"}`} />;
      case "activity":
        return <LiveActivityPanel activeGeneration={activeGeneration} last={last} activeAgeMs={activeAgeMs} />;
    }
  };

  return (
    <div className="ib-context-telemetry-shell" data-testid="context-telemetry-view">
      <div className="flex flex-wrap items-center justify-between gap-3 px-1">
        <div>
          <div className="flex items-center gap-2 text-[10px] uppercase tracking-[0.22em]" style={{ color: "#7dd3fc" }}>
            <span className={`h-2 w-2 rounded-full ${activeGeneration ? "ib-context-live-beacon" : ""}`} style={{ background: activeGeneration ? "#34d399" : "#64748b" }} />
            Live telemetry
          </div>
          <div className="mt-1 text-xs" style={{ color: "var(--text-1)" }}>
            Vector-rendered runtime signals · no canvas or heavy chart dependency
          </div>
        </div>
        <div className="flex flex-wrap items-center justify-end gap-2 text-[10px] uppercase tracking-[0.14em]" style={{ color: "var(--text-2)" }}>
          <button
            type="button"
            className="inline-flex items-center gap-1.5 rounded px-2 py-1.5 font-semibold normal-case tracking-normal transition-colors"
            style={{
              color: arranging ? "#e0f2fe" : "var(--text-1)",
              background: arranging ? "rgba(56,189,248,0.13)" : "rgba(255,255,255,0.035)",
              border: arranging ? "1px solid rgba(56,189,248,0.3)" : "1px solid var(--border)",
            }}
            onClick={() => setArranging((current) => !current)}
            aria-pressed={arranging}
            title="Rearrange telemetry panels by dragging them or using their arrow controls"
            data-testid="context-arrange-panels"
          >
            <GripVertical size={13} />
            {arranging ? "Done arranging" : "Arrange panels"}
          </button>
          {arranging && (
            <button
              type="button"
              className="inline-flex items-center gap-1.5 rounded px-2 py-1.5 font-semibold normal-case tracking-normal"
              style={{ color: "var(--text-1)", background: "rgba(255,255,255,0.035)", border: "1px solid var(--border)" }}
              onClick={() => setPanelOrder([...DEFAULT_TELEMETRY_PANEL_ORDER])}
              title="Restore the original telemetry panel order"
            >
              <RotateCcw size={12} />
              Reset layout
            </button>
          )}
          <span title="Current generation state and elapsed time">{activeGeneration ? `Active · ${formatDuration(activeAgeMs)}` : "Runtime idle"}</span>
          <span className="rounded-full px-2 py-1" title="Number of retained telemetry samples; history is capped at 72" style={{ background: "var(--surface-2)", border: "1px solid var(--border)" }}>
            {history.length}/72 samples
          </span>
        </div>
      </div>

      <section className={`mt-3 grid grid-cols-12 gap-3 ${arranging ? "is-arranging" : ""}`} aria-label="Arrangeable telemetry panels">
        {panelOrder.map((panel, index) => (
          <TelemetryPanelFrame
            key={panel}
            id={panel}
            index={index}
            total={panelOrder.length}
            arranging={arranging}
            dragging={draggedPanel === panel}
            dropTarget={dropTarget === panel}
            onMove={(offset) => movePanel(panel, offset)}
            onDragStart={(event) => handlePanelDragStart(panel, event)}
            onDragOver={(event) => handlePanelDragOver(panel, event)}
            onDrop={(event) => handlePanelDrop(panel, event)}
            onDragEnd={finishPanelDrag}
          >
            {renderPanel(panel)}
          </TelemetryPanelFrame>
        ))}
      </section>
    </div>
  );
}

function CompactView({
  status,
  processStatus,
  gpuStats,
  activeGeneration,
  activeAgeMs,
  last,
  kvPct,
  kvColor,
  gpuPct,
  gpuColor,
  requestPressure,
  kvCachePrecision,
  mtpStatus,
  reasoningContinuity,
}: {
  status: ContextStatus;
  processStatus: ProcessStatusInfo | null;
  gpuStats: GpuStats | null;
  activeGeneration: GenerationRequest | null;
  activeAgeMs: number | null;
  last: RuntimePerformanceMetrics | null;
  kvPct: number;
  kvColor: string;
  gpuPct: number;
  gpuColor: string;
  requestPressure: number;
  kvCachePrecision: string | null;
  mtpStatus: string;
  reasoningContinuity: string;
}) {
  const rows = [
    ["Context", `${formatNumber(status.used_tokens)} / ${formatNumber(status.total_tokens)}`, `${kvPct}% fill`, kvColor],
    ["GPU memory", gpuStats ? `${formatNumber(gpuStats.used_mb)} / ${formatNumber(gpuStats.dedicated_mb)} MB` : "Unavailable", `${Math.round(gpuPct)}% used`, gpuColor],
    ["Decode", formatRate(last?.decode_tokens_per_second), `${formatNumber(last?.completion_tokens)} output tokens`, "#34d399"],
    ["Prefill", formatRate(last?.prompt_tokens_per_second), `${formatNumber(last?.prompt_tokens)} prompt tokens`, "#38bdf8"],
    ["Scheduler", `${processStatus?.active_requests ?? 0} active · ${processStatus?.queued_requests ?? 0} queued`, `${requestPressure}% pressure`, requestPressure > 80 ? "#fbbf24" : "#34d399"],
    ["KV cache", kvCachePrecision ?? "Unknown", `${formatNumber(status.pinned_tokens)} pinned · ${formatNumber(status.rolling_tokens)} rolling`, "#7dd3fc"],
    ["MTP", mtpStatus, reasoningContinuity, mtpStatus.includes("off") ? "#fbbf24" : "#34d399"],
    ["Activity", activeGeneration ? "Generating" : "Idle", activeGeneration ? `${activeGeneration.source} · ${formatDuration(activeAgeMs)}` : `Last ${formatTime(last?.finished_at)}`, activeGeneration ? "#34d399" : "#94a3b8"],
  ] as const;

  return (
    <section
      className="overflow-hidden rounded"
      style={{ background: "var(--surface-1)", border: "1px solid var(--border)" }}
      data-testid="context-compact-view"
    >
      <div className="grid grid-cols-[minmax(110px,0.6fr)_minmax(190px,1fr)_minmax(180px,1fr)] gap-4 border-b px-3 py-2 text-[9px] uppercase tracking-[0.16em] max-sm:grid-cols-[100px_1fr]" style={{ borderColor: "var(--border)", color: "var(--text-2)" }}>
        <span>Signal</span>
        <span>Current</span>
        <span className="max-sm:hidden">Detail</span>
      </div>
      {rows.map(([label, value, detail, color]) => (
        <div key={label} className="ib-context-compact-row grid grid-cols-[minmax(110px,0.6fr)_minmax(190px,1fr)_minmax(180px,1fr)] gap-4 px-3 py-2 max-sm:grid-cols-[100px_1fr]" title={`${label}: ${value}. ${detail}`}>
          <span className="text-xs" style={{ color: "var(--text-2)" }}>{label}</span>
          <span className="truncate text-xs font-semibold tabular-nums" style={{ color }} title={value}>{value}</span>
          <span className="truncate text-xs max-sm:hidden" style={{ color: "var(--text-1)" }} title={detail}>{detail}</span>
        </div>
      ))}
    </section>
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
  const [contextView, setContextView] = useState<ContextView>(initialContextView);
  const [telemetryHistory, setTelemetryHistory] = useState<TelemetrySample[]>([]);

  const activeGeneration = processStatus?.active_generation ?? null;

  // The clock only feeds the active-generation elapsed time; stay idle otherwise.
  const activeStartedAt = activeGeneration?.started_at ?? null;
  useEffect(() => {
    if (!activeStartedAt) return undefined;
    setNow(Date.now());
    const id = setInterval(() => setNow(Date.now()), 500);
    return () => clearInterval(id);
  }, [activeStartedAt]);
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

  useEffect(() => {
    const next: TelemetrySample = {
      capturedAt: Date.now(),
      context: kvPct,
      gpu: gpuPct,
      scheduler: requestPressure,
      decode: last?.decode_tokens_per_second ?? 0,
      prefill: last?.prompt_tokens_per_second ?? 0,
    };
    setTelemetryHistory((current) => {
      const previous = current[current.length - 1];
      if (
        previous &&
        previous.context === next.context &&
        previous.gpu === next.gpu &&
        previous.scheduler === next.scheduler &&
        previous.decode === next.decode &&
        previous.prefill === next.prefill &&
        next.capturedAt - previous.capturedAt < 250
      ) {
        return current;
      }
      return [...current.slice(-71), next];
    });
  }, [gpuPct, kvPct, last?.decode_tokens_per_second, last?.prompt_tokens_per_second, requestPressure]);

  const selectContextView = (view: ContextView) => {
    setContextView(view);
    try {
      window.localStorage.setItem(CONTEXT_VIEW_STORAGE_KEY, view);
    } catch {
      // The view remains usable for this session even when storage is blocked.
    }
  };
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
      <div className="flex h-full min-h-0 items-center justify-center" style={{ color: "var(--text-1)" }}>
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
    <div className="h-full w-full max-w-none min-h-0 space-y-2 overflow-y-auto overscroll-contain p-3 pb-5 ib-scroll-region" data-testid="context-scroll-region" role="region" aria-label="Context and runtime details" tabIndex={0}>
      <section
        className="rounded px-3 py-3"
        style={{ background: "var(--surface-1)", border: "1px solid var(--border)" }}
        title="Active model runtime, backend version, runtime state, and direct runtime actions."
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
                title="Open load options and apply the recommended profile for this model"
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
                title="Open Benchmarks and run a measured performance test with the loaded model"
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
              title="Model runtime process state"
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
              title="OpenAI-compatible API server state"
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
                title="Elapsed time for the currently active generation"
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

      <ContextViewSwitcher value={contextView} onChange={selectContextView} />

      {contextView === "overview" && (
        <>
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
            detail={["f8_e4m3", "q8_0", "q4_0"].some((type) => type === launchPreview?.cache_type_k || type === launchPreview?.cache_type_v) ? "Quantised for lower VRAM" : "Full-quality cache"}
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
        </>
      )}

      {contextView === "telemetry" && (
        <TelemetryView
          status={status}
          processStatus={processStatus}
          gpuStats={gpuStats}
          activeGeneration={activeGeneration}
          activeAgeMs={activeAgeMs}
          last={last}
          kvPct={kvPct}
          kvColor={kvColor}
          gpuPct={gpuPct}
          gpuColor={gpuColor}
          requestPressure={requestPressure}
          kvCachePrecision={kvCachePrecision}
          mtpStatus={mtpStatus}
          history={telemetryHistory}
        />
      )}

      {contextView === "compact" && (
        <CompactView
          status={status}
          processStatus={processStatus}
          gpuStats={gpuStats}
          activeGeneration={activeGeneration}
          activeAgeMs={activeAgeMs}
          last={last}
          kvPct={kvPct}
          kvColor={kvColor}
          gpuPct={gpuPct}
          gpuColor={gpuColor}
          requestPressure={requestPressure}
          kvCachePrecision={kvCachePrecision}
          mtpStatus={mtpStatus}
          reasoningContinuity={reasoningContinuity}
        />
      )}

      <section
        className="rounded px-3 py-3"
        style={{ background: "var(--surface-1)", border: "1px solid var(--border)" }}
        title="Reports context compaction or pressure-management actions taken by the runtime."
      >
        <div className="text-[10px] uppercase tracking-[0.18em]" style={{ color: "var(--text-2)" }}>
          Compaction And Pressure
        </div>
        <p className="mt-2 text-sm leading-6" style={{ color: "var(--text-1)" }}>
          {status.last_compaction_action ??
            "No compaction action recorded yet. Runtime pressure events will appear here when usage crosses strategy thresholds."}
        </p>
      </section>
      <TokenStatsPanel metrics={last} activeRequestId={activeGeneration?.id} />
    </div>
  );
}

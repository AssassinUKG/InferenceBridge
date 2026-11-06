import { useState } from "react";
import type {
  AppSettings,
  ContextStatus,
  LoadProgress,
  ProcessStatusInfo,
  RuntimePackInfo,
} from "../../lib/types";
import {
  Box,
  Braces,
  ChevronUp,
  CircleArrowUp,
  Database,
  LoaderCircle,
  OctagonX,
  TriangleAlert,
} from "lucide-react";

interface Props {
  processStatus: ProcessStatusInfo | null;
  contextStatus: ContextStatus;
  settings: AppSettings | null;
  loadProgress: LoadProgress | null;
  runtimeUpdate: RuntimePackInfo | null;
  modelPickerOpen: boolean;
  onOpenRuntimeSettings: () => void;
  onOpenModelPicker: (trigger: HTMLElement | null) => void;
  onUniversalStop: () => Promise<string>;
}

function buildApiUrl(settings: AppSettings | null) {
  if (!settings) {
    return "http://127.0.0.1:8800/v1";
  }
  const host = settings.server_host === "0.0.0.0" ? "127.0.0.1" : settings.server_host;
  return `http://${host}:${settings.server_port}/v1`;
}

export function StatusBar({
  processStatus,
  contextStatus,
  settings,
  loadProgress,
  runtimeUpdate,
  modelPickerOpen,
  onOpenRuntimeSettings,
  onOpenModelPicker,
  onUniversalStop,
}: Props) {
  const [isStopping, setIsStopping] = useState(false);
  const [stopFeedback, setStopFeedback] = useState<string | null>(null);
  const [stopFailed, setStopFailed] = useState(false);
  const model = processStatus?.model ?? "No model loaded";
  const hasModel = !!processStatus?.model;
  const modelTransition = loadProgress && !loadProgress.done ? loadProgress.message : null;
  const crashes = processStatus?.crash_count ?? 0;
  const pct = Math.round(contextStatus.fill_ratio * 100);
  const apiUrl = processStatus?.api_url ?? buildApiUrl(settings);
  const apiState = processStatus?.api_state ?? "Idle";

  const kvColor =
    pct > 95
      ? "text-rose-300"
      : pct > 80
        ? "text-amber-300"
        : pct > 0
          ? "text-emerald-300"
          : "text-slate-500";

  const handleUniversalStop = async () => {
    if (isStopping) return;
    setIsStopping(true);
    setStopFeedback("Stopping all model work…");
    setStopFailed(false);
    try {
      const message = await onUniversalStop();
      setStopFeedback(message);
    } catch (error) {
      setStopFailed(true);
      setStopFeedback(`Universal stop failed: ${String(error)}`);
    } finally {
      setIsStopping(false);
    }
  };

  return (
    <footer className="flex h-8 shrink-0 items-center gap-3 border-t border-[var(--border)] bg-[var(--surface-0)] px-3 text-[11px] text-[var(--text-2)]">
      <button
        type="button"
        onClick={(event) => onOpenModelPicker(event.currentTarget)}
        aria-label={hasModel ? `Change model. Running file ${model}` : "Choose a model"}
        aria-haspopup="dialog"
        aria-expanded={modelPickerOpen}
        aria-controls="rich-model-picker"
        className={`group flex h-6 min-w-0 max-w-[340px] items-center gap-1.5 rounded-md px-1.5 transition-colors hover:bg-white/5 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-[var(--accent)] ${hasModel ? "text-emerald-300" : ""}`}
        title={modelTransition ?? `${model}. Open the universal model selector.`}
      >
        <Box size={12} />
        <span className="truncate">{modelTransition ?? model}</span>
        {processStatus?.backend && <span className="text-[var(--text-3)]">/{processStatus.backend}</span>}
        <ChevronUp size={12} className="shrink-0 text-[var(--text-3)] transition-transform group-hover:-translate-y-0.5" />
      </button>

      <span className="hidden items-center gap-1.5 md:flex" title={apiUrl}>
        <Braces size={12} />
        <span className={apiState === "Running" ? "text-emerald-300" : apiState === "Error" ? "text-rose-300" : ""}>
          API {apiState}
        </span>
        <span className="max-w-[240px] truncate text-[var(--text-3)]">{apiUrl}</span>
      </span>

      {contextStatus.total_tokens > 0 ? (
        <span className={`ml-auto flex items-center gap-1.5 ${contextStatus.used_tokens > 0 ? kvColor : "text-[var(--text-2)]"}`}>
          <Database size={12} />
          {contextStatus.used_tokens > 0
            ? `${contextStatus.used_tokens.toLocaleString()}/${contextStatus.total_tokens.toLocaleString()} (${pct}%)`
            : `${contextStatus.total_tokens.toLocaleString()} context`}
        </span>
      ) : (
        <span className="ml-auto" />
      )}

      {crashes > 0 && (
        <span className="flex items-center gap-1.5 text-amber-300">
          <TriangleAlert size={12} />
          {crashes} crash{crashes === 1 ? "" : "es"}
        </span>
      )}

      {processStatus?.server_version && (
        runtimeUpdate ? (
          <button
            type="button"
            className="group hidden items-center gap-1.5 rounded px-1 py-0.5 text-[var(--text-3)] transition-colors hover:bg-emerald-400/10 hover:text-[var(--text-2)] focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-emerald-400 xl:flex"
            title={`${runtimeUpdate.name} update available: ${runtimeUpdate.installed_version ?? processStatus.server_version} → ${runtimeUpdate.latest_version}. Open Runtime settings.`}
            aria-label={`llama.cpp ${processStatus.server_version}. Update ${runtimeUpdate.latest_version} available. Open Runtime settings.`}
            onClick={onOpenRuntimeSettings}
          >
            <span>llama.cpp {processStatus.server_version}</span>
            <CircleArrowUp
              size={13}
              strokeWidth={2.25}
              className="shrink-0 text-emerald-400 drop-shadow-[0_0_4px_rgba(52,211,153,0.45)]"
              aria-hidden="true"
            />
          </button>
        ) : (
          <span className="hidden text-[var(--text-3)] xl:inline">llama.cpp {processStatus.server_version}</span>
        )
      )}

      {processStatus?.api_error && (
        <span className="max-w-[260px] truncate text-rose-300" title={processStatus.api_error}>
          {processStatus.api_error}
        </span>
      )}

      <button
        type="button"
        onClick={() => void handleUniversalStop()}
        disabled={isStopping}
        className={`flex h-6 shrink-0 items-center gap-1.5 rounded-md border px-2 font-semibold transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-rose-400 disabled:cursor-wait disabled:opacity-70 ${
          stopFailed
            ? "border-rose-400/60 bg-rose-400/15 text-rose-200 hover:bg-rose-400/25"
            : "border-rose-400/30 bg-rose-400/10 text-rose-300 hover:border-rose-400/55 hover:bg-rose-400/20"
        }`}
        title={stopFeedback ?? "Cancel all generation and image jobs, cancel model loading, and unload every model runtime. The API stays running."}
        aria-label="Universal stop: stop all model work and unload model runtimes"
      >
        {isStopping ? <LoaderCircle size={12} className="animate-spin" /> : <OctagonX size={12} />}
        <span>{isStopping ? "Stopping…" : stopFailed ? "Retry stop" : "Stop all"}</span>
      </button>
      <span className="sr-only" role="status" aria-live="polite">
        {stopFeedback}
      </span>
    </footer>
  );
}

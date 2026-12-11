import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { listen } from "@tauri-apps/api/event";
import { Activity, AlertTriangle, Archive, Bell, Brain, CheckCircle2, CircleDot, Columns3, Copy, Download, FileText, GitBranch, ListTree, LoaderCircle, MessageSquare, Network, Play, Search, ShieldCheck, Square, Terminal, Wrench, X } from "lucide-react";
import { useModel } from "./hooks/useModel";
import { useSession } from "./hooks/useSession";
import { useChat } from "./hooks/useChat";
import { useContext } from "./hooks/useContext";
import { useGpuStats } from "./hooks/useGpuStats";
import { StatusBar } from "./components/common/StatusBar";
import { RetainedWorkspace } from "./components/common/RetainedWorkspace";
import { ErrorBoundary } from "./components/common/ErrorBoundary";
import { AppSidebar, type AppNavId } from "./components/common/AppSidebar";
import { CommandPalette } from "./components/common/CommandPalette";
import { AppContextMenu } from "./components/common/AppContextMenu";
import { Button, IconButton } from "./components/ui/Controls";
import type { LoadDialogMode } from "./components/Model/ModelSelector";
import { ModelArtwork } from "./components/Model/modelPresentation";
import type { AppSettings, LiveStreamDelta, LiveStreamSnapshot, LoadProgress, ModelInfo, RuntimePackInfo } from "./lib/types";
import * as api from "./lib/tauri";
import type { DownloadProgress } from "./lib/tauri";
import { nextAutomaticChatName } from "./lib/chatNames";
import { conversationMarkdown, downloadConversation, safeConversationFilename } from "./lib/conversationUi";
import {
  activeLiveStream,
  applyLiveStreamDelta,
  appendLiveStreamDelta,
  compareLiveStreams,
  isLiveStreamRunningStatus,
  isRedactedLiveStreamArchive,
  formatLiveStreamTranscript,
  liveStreamInputText,
  liveStreamLogLevel,
  liveStreamLogSource,
  liveStreamSummary,
  liveStreamTerminalRows,
  liveStreamToolCalls,
  liveStreamTraceNodes,
  mergeLiveStreamArchive,
  parseLiveStreamArchive,
  redactLiveStreamForArchive,
  LIVE_STREAM_ARCHIVE_LIMIT,
  LIVE_STREAM_ARCHIVE_VERSION,
  type LiveStreamTraceKind,
  type LiveStreamTraceNode,
  reconcileLiveStreams,
  tailLiveStream,
  upsertLiveStream,
} from "./lib/liveStreams";

type Tab = AppNavId;

// Keep the conversation path eager, but defer the large operational
// workspaces until their tab is opened. This prevents model management,
// benchmarks, Mermaid-adjacent diagnostics, image jobs, and Settings from
// inflating the startup bundle.
const ModelSelector = lazy(() => import("./components/Model/ModelSelector").then((module) => ({ default: module.ModelSelector })));
const ModelLoadDialog = lazy(() => import("./components/Model/ModelSelector").then((module) => ({ default: module.ModelLoadDialog })));
const ChatPanel = lazy(() => import("./components/Chat/ChatPanel").then((module) => ({ default: module.ChatPanel })));
const RichModelPicker = lazy(() => import("./components/Model/RichModelPicker").then((module) => ({ default: module.RichModelPicker })));
const SettingsPanel = lazy(() => import("./components/Model/SettingsPanel").then((module) => ({ default: module.SettingsPanel })));
const ContextPanel = lazy(() => import("./components/Context/ContextPanel").then((module) => ({ default: module.ContextPanel })));
const DebugInspector = lazy(() => import("./components/Debug/DebugInspector").then((module) => ({ default: module.DebugInspector })));
const ModelBrowser = lazy(() => import("./components/Model/ModelBrowser").then((module) => ({ default: module.ModelBrowser })));
const BenchmarkPanel = lazy(() => import("./components/Benchmark/BenchmarkPanel").then((module) => ({ default: module.BenchmarkPanel })));
const ImageJobsPanel = lazy(() => import("./components/Image/ImageJobsPanel").then((module) => ({ default: module.ImageJobsPanel })));
const ToolAuditPanel = lazy(() => import("./components/Tools/ToolAuditPanel").then((module) => ({ default: module.ToolAuditPanel })));

function WorkspaceFallback() {
  return (
    <div className="flex h-full items-center justify-center text-xs" style={{ color: "var(--text-2)" }} role="status">
      Loading workspace…
    </div>
  );
}

const TAB_LABELS: Record<Tab, string> = {
  chat: "Chat",
  models: "Models",
  browse: "Browse",
  benchmark: "Benchmark",
  context: "Context",
  logs: "Logs",
  tools: "Tool Audit",
  images: "Image Jobs",
  debug: "API",
  settings: "Settings",
};

const TAB_DESCRIPTIONS: Record<Tab, string> = {
  chat: "Local conversation",
  models: "On-device models",
  browse: "Hugging Face model hub",
  benchmark: "Performance workspace",
  context: "Context and KV state",
  logs: "Inference event stream",
  tools: "Permissioned tool history",
  images: "Shared image generation queue",
  debug: "OpenAI-compatible developer API",
  settings: "Runtime and app preferences",
};

interface ContextWorkspaceProps {
  contextStatus: ReturnType<typeof useContext>;
  processStatus: ReturnType<typeof useModel>["processStatus"];
  gpuStats: ReturnType<typeof useGpuStats>;
  model: ModelInfo | null;
  onConfigureModel: (trigger: HTMLElement | null) => void;
  onOpenBenchmarks: () => void;
  onStopGeneration: () => Promise<void> | void;
}

interface UiNotice {
  id: string;
  tone: "info" | "success" | "error";
  title: string;
  message: string;
  dedupeKey?: string;
  action?: "settings";
}

interface ModelLoadRequest {
  model: ModelInfo;
  mode: LoadDialogMode;
  returnFocus: HTMLElement | null;
  safeMode?: boolean;
}

type UiNoticeInput = Omit<UiNotice, "id">;

function runtimeBuildNumber(version: string | null | undefined) {
  const match = version?.trim().match(/^b(\d+)$/i);
  return match ? Number.parseInt(match[1], 10) : null;
}

function formatRuntimeDownloadSize(bytes: number | null | undefined) {
  if (!bytes) return null;
  return `${(bytes / (1024 * 1024)).toFixed(bytes >= 100 * 1024 * 1024 ? 0 : 1)} MB`;
}

function chooseRuntimePack(packs: RuntimePackInfo[], preferredBackend: string | null | undefined) {
  const preferred = preferredBackend === "cpu" ? "cpu" : "cuda";
  const preferredPack = packs.find((pack) => pack.backend === preferred);
  if (preferredPack) return preferredPack;

  return [...packs].sort((a, b) => {
    const aBuild = runtimeBuildNumber(a.latest_version) ?? -1;
    const bBuild = runtimeBuildNumber(b.latest_version) ?? -1;
    return bBuild - aBuild;
  })[0];
}

function NotificationCenter({
  onOpenSettings,
  onRuntimeUpdateChange,
  preferredBackend,
}: {
  onOpenSettings: () => void;
  onRuntimeUpdateChange: (pack: RuntimePackInfo | null) => void;
  preferredBackend?: string | null;
}) {
  const [notices, setNotices] = useState<UiNotice[]>([]);
  const [open, setOpen] = useState(false);
  const [seenIds, setSeenIds] = useState<Set<string>>(new Set());
  const menuRef = useRef<HTMLDivElement | null>(null);

  const pushNotice = useCallback((notice: UiNoticeInput) => {
    const id = `${Date.now()}-${Math.random().toString(16).slice(2)}`;
    setNotices((current) => {
      if (notice.dedupeKey) {
        const existing = current.find((item) => item.dedupeKey === notice.dedupeKey);
        if (existing) {
          const unchanged =
            existing.tone === notice.tone &&
            existing.title === notice.title &&
            existing.message === notice.message &&
            existing.action === notice.action;
          if (unchanged) return current;
          return current.map((item) =>
            item.id === existing.id ? { ...notice, id } : item
          );
        }
      }
      return [...current, { ...notice, id }].slice(-20);
    });
  }, []);

  const announceRuntimePacks = useCallback((packs: RuntimePackInfo[]) => {
    const comparable = packs.filter((pack) => pack.installed_version && pack.latest_version);
    const updatePack = chooseRuntimePack(
      comparable.filter((pack) => pack.update_available),
      preferredBackend,
    );
    onRuntimeUpdateChange(updatePack ?? null);
    const aheadPack = chooseRuntimePack(
      comparable.filter((pack) => {
        const installedBuild = runtimeBuildNumber(pack.installed_version);
        const latestBuild = runtimeBuildNumber(pack.latest_version);
        return installedBuild != null && latestBuild != null && installedBuild > latestBuild;
      }),
      preferredBackend,
    );
    const pack = updatePack ?? aheadPack;
    const activeKey = updatePack ? "runtime:update" : aheadPack ? "runtime:ahead" : null;

    setNotices((current) => current.filter((notice) => {
      if (notice.dedupeKey !== "runtime:update" && notice.dedupeKey !== "runtime:ahead") return true;
      return notice.dedupeKey === activeKey;
    }));

    if (!pack || !activeKey) return;
    const size = formatRuntimeDownloadSize(pack.size_bytes);
    const backend = pack.backend.toUpperCase();
    if (updatePack) {
      pushNotice({
        tone: "info",
        title: "Runtime update available",
        message: `${backend} llama.cpp ${pack.installed_version} -> ${pack.latest_version}${size ? ` (${size})` : ""} is ready to install.`,
        dedupeKey: activeKey,
        action: "settings",
      });
    } else {
      pushNotice({
        tone: "success",
        title: "Runtime ahead of stable",
        message: `Installed ${backend} llama.cpp ${pack.installed_version} is newer than stable ${pack.latest_version}. InferenceBridge will not offer a downgrade.`,
        dedupeKey: activeKey,
        action: "settings",
      });
    }
  }, [onRuntimeUpdateChange, preferredBackend, pushNotice]);

  useEffect(() => {
    const cleanups: Array<Promise<() => void>> = [];
    cleanups.push(
      listen<LoadProgress>("model-load-progress", (event) => {
        const progress = event.payload;
        if (progress.error) {
          pushNotice({
            tone: "error",
            title: "Operation failed",
            message: progress.error,
          });
        } else if (progress.done) {
          pushNotice({
            tone: "success",
            title: "Operation complete",
            message: progress.message,
          });
        }
      })
    );
    cleanups.push(
      listen<DownloadProgress>("model-download-progress", (event) => {
        const progress = event.payload;
        if (progress.error) {
          pushNotice({
            tone: "error",
            title: "Download failed",
            message: `${progress.filename}: ${progress.error}`,
          });
        } else if (progress.done) {
          pushNotice({
            tone: "success",
            title: "Download complete",
            message: progress.filename,
          });
        }
      })
    );
    cleanups.push(
      listen<RuntimePackInfo[]>("runtime-packs-refreshed", (event) => {
        announceRuntimePacks(event.payload);
      })
    );
    cleanups.push(
      listen<UiNoticeInput>("runtime-operation-notice", (event) => {
        if (event.payload.title === "Runtime update installed") {
          setNotices((current) =>
            current.filter((notice) => !notice.dedupeKey?.startsWith("runtime:update"))
          );
        }
        pushNotice(event.payload);
      })
    );
    return () => {
      cleanups.forEach((cleanup) => cleanup.then((fn) => fn()));
    };
  }, [announceRuntimePacks, pushNotice]);

  useEffect(() => {
    let cancelled = false;
    const checkRuntimeUpdates = async () => {
      try {
        const packs = await api.listRuntimePacks();
        if (!cancelled) announceRuntimePacks(packs);
      } catch {
        // Update discovery is non-critical and should not create noisy errors.
      }
    };
    const initialTimer = window.setTimeout(() => void checkRuntimeUpdates(), 1200);
    const interval = window.setInterval(() => void checkRuntimeUpdates(), 60 * 60 * 1000);
    return () => {
      cancelled = true;
      window.clearTimeout(initialTimer);
      window.clearInterval(interval);
    };
  }, [announceRuntimePacks]);

  useEffect(() => {
    if (!open) return undefined;
    setSeenIds(new Set(notices.map((notice) => notice.id)));
    function handlePointerDown(event: MouseEvent) {
      if (!menuRef.current?.contains(event.target as Node)) setOpen(false);
    }
    window.addEventListener("mousedown", handlePointerDown);
    return () => window.removeEventListener("mousedown", handlePointerDown);
  }, [notices, open]);

  const unreadCount = notices.filter((notice) => !seenIds.has(notice.id)).length;

  return (
    <div className="relative" ref={menuRef}>
      <IconButton
        label={unreadCount > 0 ? `${unreadCount} unread notification${unreadCount === 1 ? "" : "s"}` : "Notifications"}
        size="sm"
        selected={open}
        className={unreadCount > 0 ? "bg-white/10 text-white" : ""}
        onClick={() => setOpen((value) => !value)}
      >
        <Bell size={16} fill={unreadCount > 0 ? "currentColor" : "none"} />
        {unreadCount > 0 && (
          <span className="absolute -right-1 -top-1 rounded-full bg-white px-1 text-[9px] font-bold leading-4 text-black" style={{ minWidth: 16, height: 16 }}>
            {unreadCount > 9 ? "9+" : unreadCount}
          </span>
        )}
      </IconButton>
      {open && (
        <div className="absolute right-0 top-full z-50 mt-2 w-[380px] overflow-hidden rounded" style={{ background: "var(--surface-1)", border: "1px solid var(--border)", boxShadow: "0 18px 48px rgba(0,0,0,0.42)" }}>
          <div className="flex items-center justify-between border-b px-3 py-2" style={{ borderColor: "var(--border)" }}>
            <div>
              <div className="text-xs font-semibold uppercase tracking-[0.18em]" style={{ color: "var(--text-2)" }}>Notifications</div>
              <div className="mt-0.5 text-xs" style={{ color: "var(--text-1)" }}>{notices.length > 0 ? `${notices.length} recent events` : "No events yet"}</div>
            </div>
            {notices.length > 0 && (
              <button onClick={() => setNotices([])} className="rounded-lg px-2 py-1 text-[11px] font-medium hover:bg-white/5" style={{ background: "transparent", border: "1px solid var(--border)", color: "var(--text-1)", cursor: "pointer" }}>
                Clear
              </button>
            )}
          </div>
          <div className="ib-scroll-region max-h-[420px] overflow-y-auto">
            {notices.length === 0 ? (
              <div className="px-3 py-8 text-sm" style={{ color: "var(--text-2)" }}>Downloads, API actions, and runtime events will collect here.</div>
            ) : (
              [...notices].reverse().map((notice) => {
                const color = notice.tone === "error" ? "#f87171" : notice.tone === "success" ? "#34d399" : "#8ab4f8";
                return (
                  <div key={notice.id} className="border-b px-3 py-3 last:border-b-0" style={{ borderColor: "var(--border)" }}>
                    <div className="flex items-start gap-3">
                      <span className="mt-1 h-2 w-2 shrink-0 rounded-full" style={{ background: color }} />
                      <div className="min-w-0 flex-1">
                        <div className="text-sm font-semibold" style={{ color: "var(--text-0)" }}>{notice.title}</div>
                        <div className="mt-1 break-words text-xs leading-5" style={{ color: "var(--text-1)" }}>{notice.message}</div>
                        {notice.action === "settings" && (
                          <button
                            type="button"
                            onClick={() => {
                              onOpenSettings();
                              setOpen(false);
                            }}
                            className="mt-2 rounded-lg border border-white/10 bg-white/5 px-2.5 py-1.5 text-[11px] font-medium text-[var(--text-0)] hover:bg-white/10"
                          >
                            Open runtime settings
                          </button>
                        )}
                      </div>
                      <button aria-label="Dismiss notification" title="Dismiss" onClick={() => setNotices((current) => current.filter((item) => item.id !== notice.id))} className="rounded-md p-1 hover:bg-white/5" style={{ color: "var(--text-2)", border: "none", background: "transparent", cursor: "pointer" }}>
                        <X size={14} />
                      </button>
                    </div>
                  </div>
                );
              })
            )}
          </div>
        </div>
      )}
    </div>
  );

}

function LiveStreamFeed({ snapshot }: { snapshot: LiveStreamSnapshot | null }) {
  const [stream, setStream] = useState<LiveStreamSnapshot | null>(snapshot);
  const [mode, setMode] = useState<"full" | "visible" | "reasoning" | "events">("full");
  const outputRef = useRef<HTMLPreElement | null>(null);

  useEffect(() => {
    setStream(snapshot);
  }, [snapshot?.request_id, snapshot?.status, snapshot?.raw_output]);

  useEffect(() => {
    const cleanups: Array<Promise<() => void>> = [];
    cleanups.push(
      listen<LiveStreamSnapshot>("llm-stream-start", (event) => {
        setStream(event.payload);
      })
    );
    cleanups.push(
      listen<LiveStreamDelta>("llm-stream-delta", (event) => {
        setStream((current) => {
          if (!current || current.request_id !== event.payload.request_id) {
            return current;
          }
          return appendLiveStreamDelta(current, event.payload);
        });
      })
    );
    cleanups.push(
      listen<LiveStreamSnapshot>("llm-stream-done", (event) => {
        setStream(event.payload);
      })
    );
    return () => {
      cleanups.forEach((cleanup) => cleanup.then((fn) => fn()));
    };
  }, []);

  useEffect(() => {
    const node = outputRef.current;
    if (node) {
      node.scrollTop = node.scrollHeight;
    }
  }, [stream?.raw_output, stream?.events.length, mode]);

  const fullOutput = stream?.raw_output ?? "";
  const visibleOutput = stream?.visible_output ?? "";
  const reasoningOutput = stream?.reasoning_output ?? "";
  const eventsOutput =
    stream?.events
      .map((event) => `[${new Date(event.timestamp).toLocaleTimeString()}] ${event.kind}\n${event.text}`)
      .join("\n\n") ?? "";
  const output =
    mode === "full"
      ? fullOutput
      : mode === "visible"
      ? visibleOutput
      : mode === "reasoning"
      ? reasoningOutput
      : eventsOutput;
  const isRunning = stream?.status === "running";

  return (
    <section className="flex h-full min-h-0 flex-col" style={{ background: "var(--surface-1)" }}>
      <div
        className="flex shrink-0 flex-wrap items-center gap-2 px-3 py-2"
        style={{ borderBottom: "1px solid var(--border)" }}
      >
        <span
          className={`h-2 w-2 rounded-full ${isRunning ? "animate-pulse" : ""}`}
          style={{ background: isRunning ? "#34d399" : stream ? "#64748b" : "#6b7280" }}
        />
        <div className="min-w-0 flex-1">
          <div className="truncate text-xs font-semibold uppercase tracking-[0.16em]" style={{ color: "var(--text-2)" }}>
            Live LLM Stream
          </div>
          <div className="truncate text-xs" style={{ color: "var(--text-1)" }}>
            {stream
              ? `${stream.source} - ${stream.model} - ${stream.status} - ${stream.request_id}`
              : "Waiting for the next generation."}
          </div>
        </div>
        {(["full", "visible", "reasoning", "events"] as const).map((item) => (
          <button
            key={item}
            onClick={() => setMode(item)}
            className="rounded px-2 py-1 text-xs"
            style={{
              background: mode === item ? "var(--surface-2)" : "transparent",
              border: mode === item ? "1px solid var(--border)" : "1px solid transparent",
              color: mode === item ? "var(--text-0)" : "var(--text-1)",
            }}
          >
            {item === "full" ? "Full" : item === "visible" ? "Text" : item === "reasoning" ? "Think" : "Events"}
          </button>
        ))}
        <button
          onClick={() => navigator.clipboard.writeText(output)}
          className="rounded px-2 py-1 text-xs"
          style={{ background: "var(--surface-2)", border: "1px solid var(--border)", color: "var(--text-1)" }}
        >
          Copy
        </button>
      </div>
      <pre
        ref={outputRef}
        className="ib-scroll-region min-h-0 flex-1 overflow-auto whitespace-pre-wrap break-words px-3 py-3 font-mono text-xs leading-5"
        style={{ color: output ? "var(--text-0)" : "var(--text-2)", background: "var(--bg)" }}
      >
        {output || "No stream output captured yet. Start a chat/API completion and this pane will fill live."}
      </pre>
    </section>
  );
}

void LiveStreamFeed;

type LiveStreamViewMode = "log" | "visible" | "reasoning" | "events" | "full" | "json";
type LogsWorkspaceView = "trace" | "timeline" | "compare" | "terminal";

const LOGS_ARCHIVE_ENABLED_KEY = "inferencebridge.logs.archive.enabled.v1";
const LOGS_ARCHIVE_STORAGE_KEY = "inferencebridge.logs.archive.v1";

// Stream snapshots are replaced (never mutated) on update, so a redacted copy
// can be cached per snapshot object.
const redactedArchiveCache = new WeakMap<LiveStreamSnapshot, LiveStreamSnapshot>();
function cachedRedactLiveStreamForArchive(stream: LiveStreamSnapshot): LiveStreamSnapshot {
  const cached = redactedArchiveCache.get(stream);
  if (cached) return cached;
  const redacted = redactLiveStreamForArchive(stream);
  redactedArchiveCache.set(stream, redacted);
  return redacted;
}

function readLogsArchive() {
  try {
    return parseLiveStreamArchive(window.localStorage.getItem(LOGS_ARCHIVE_STORAGE_KEY));
  } catch {
    return [];
  }
}

function LiveStreamFeedV2({
  snapshot,
  snapshots = [],
}: {
  snapshot: LiveStreamSnapshot | null;
  snapshots?: LiveStreamSnapshot[];
}) {
  const [streams, setStreams] = useState<LiveStreamSnapshot[]>(() => {
    const live = snapshots.length > 0 ? snapshots : snapshot ? [snapshot] : [];
    return mergeLiveStreamArchive(readLogsArchive(), live);
  });
  const [workspaceView, setWorkspaceView] = useState<LogsWorkspaceView>("trace");
  const [mode, setMode] = useState<LiveStreamViewMode>("log");
  const [showHistory, setShowHistory] = useState(true);
  const [query, setQuery] = useState("");
  const [expandOverride, setExpandOverride] = useState<Record<string, boolean>>({});
  const [selectedRequestId, setSelectedRequestId] = useState<string | null>(
    snapshot?.request_id ?? snapshots[snapshots.length - 1]?.request_id ?? null,
  );
  const [followLive, setFollowLive] = useState(true);
  const [archiveEnabled, setArchiveEnabled] = useState(() => {
    try {
      return window.localStorage.getItem(LOGS_ARCHIVE_ENABLED_KEY) === "true";
    } catch {
      return false;
    }
  });
  const [archiveError, setArchiveError] = useState("");
  const [cancellingRequestId, setCancellingRequestId] = useState<string | null>(null);
  const [requestCancelError, setRequestCancelError] = useState("");
  const [nowMs, setNowMs] = useState(() => Date.now());
  const outputRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (snapshots.length > 0) {
      setStreams((current) => reconcileLiveStreams(current, snapshots));
      return;
    }
    if (!snapshot) return;
    setStreams((current) => upsertLiveStream(current, snapshot));
  }, [snapshot?.request_id, snapshot?.status, snapshot?.raw_output, snapshots]);

  useEffect(() => {
    const cleanups: Array<Promise<() => void>> = [];
    cleanups.push(
      listen<LiveStreamSnapshot>("llm-stream-start", (event) => {
        setStreams((current) => upsertLiveStream(current, event.payload));
      })
    );
    cleanups.push(
      listen<LiveStreamSnapshot>("llm-stream-update", (event) => {
        setStreams((current) => upsertLiveStream(current, event.payload));
      })
    );
    cleanups.push(
      listen<LiveStreamDelta>("llm-stream-delta", (event) => {
        setStreams((current) => applyLiveStreamDelta(current, event.payload));
      })
    );
    cleanups.push(
      listen<LiveStreamSnapshot>("llm-stream-done", (event) => {
        setStreams((current) => upsertLiveStream(current, event.payload));
      })
    );
    return () => {
      cleanups.forEach((cleanup) => cleanup.then((fn) => fn()));
    };
  }, []);

  // Only completed streams are archived, so persist when the set of terminal
  // streams changes rather than on every `llm-stream-delta`.
  const archiveSignature = useMemo(() => streams
    .filter((stream) => !isLiveStreamRunningStatus(stream.status) || isRedactedLiveStreamArchive(stream))
    .slice(-LIVE_STREAM_ARCHIVE_LIMIT)
    .map((stream) => `${stream.request_id}:${stream.status}:${stream.raw_output.length}:${stream.events.length}`)
    .join("|"), [streams]);
  const streamsRef = useRef(streams);
  streamsRef.current = streams;

  useEffect(() => {
    try {
      window.localStorage.setItem(LOGS_ARCHIVE_ENABLED_KEY, String(archiveEnabled));
      if (!archiveEnabled) {
        setArchiveError("");
        return;
      }
      const archived = streamsRef.current
        .filter((stream) => !isLiveStreamRunningStatus(stream.status) || isRedactedLiveStreamArchive(stream))
        .slice(-LIVE_STREAM_ARCHIVE_LIMIT)
        .map(cachedRedactLiveStreamForArchive);
      window.localStorage.setItem(LOGS_ARCHIVE_STORAGE_KEY, JSON.stringify({
        version: LIVE_STREAM_ARCHIVE_VERSION,
        streams: archived,
      }));
      setArchiveError("");
    } catch (error) {
      setArchiveError(error instanceof Error ? error.message : String(error));
    }
  }, [archiveEnabled, archiveSignature]);

  const activeStreams = streams.filter((stream) => isLiveStreamRunningStatus(stream.status));
  const active = activeLiveStream(activeStreams);
  const latestCompletedOrActive = active ?? streams[streams.length - 1] ?? null;
  const isRunning = activeStreams.length > 0;

  useEffect(() => {
    if (active?.request_id) setSelectedRequestId(active.request_id);
  }, [active?.request_id]);

  useEffect(() => {
    if (active) return;
    setSelectedRequestId((current) =>
      current && streams.some((stream) => stream.request_id === current)
        ? current
        : streams[streams.length - 1]?.request_id ?? null,
    );
  }, [active, streams.length, streams[streams.length - 1]?.request_id]);

  useEffect(() => {
    if (!active) return;
    setFollowLive(true);
    setNowMs(Date.now());
    const node = outputRef.current;
    if (node) node.scrollTop = node.scrollHeight;
  }, [active?.request_id]);

  useEffect(() => {
    if (!active) return;
    const interval = window.setInterval(() => setNowMs(Date.now()), 1_000);
    return () => window.clearInterval(interval);
  }, [active?.request_id]);

  useEffect(() => {
    if (!active || !followLive) return;
    const frame = window.requestAnimationFrame(() => {
      const node = outputRef.current;
      if (node) node.scrollTop = node.scrollHeight;
    });
    return () => window.cancelAnimationFrame(frame);
  }, [
    active?.request_id,
    active?.raw_output.length,
    active?.visible_output.length,
    active?.reasoning_output.length,
    active?.events.length,
    followLive,
    mode,
  ]);

  const historyStreams = showHistory
    ? streams
    : latestCompletedOrActive
      ? [latestCompletedOrActive]
      : [];
  const q = query.trim().toLowerCase();
  const filteredStreams = q
    ? historyStreams.filter((stream) =>
        `${stream.source} ${stream.model} ${stream.request_id} ${liveToolSummary(stream)}`
          .toLowerCase()
          .includes(q)
      )
    : historyStreams;
  const visibleStreams = tailLiveStream(
    filteredStreams,
    active && filteredStreams.some((stream) => stream.request_id === active.request_id)
      ? active
      : null,
  );
  // Built on click only; formatting every visible stream on each delta is wasted work.
  const copyOutput = () => visibleStreams.map((stream) => liveStreamBlock(stream, mode)).join("\n\n");
  const isExpanded = (stream: LiveStreamSnapshot) =>
    expandOverride[stream.request_id] ??
    (stream.request_id === latestCompletedOrActive?.request_id || isLiveStreamRunningStatus(stream.status));
  const toggleExpanded = (stream: LiveStreamSnapshot) =>
    setExpandOverride((current) => ({
      ...current,
      [stream.request_id]: !isExpanded(stream),
    }));
  const selectedStream = visibleStreams.find((stream) => stream.request_id === selectedRequestId)
    ?? visibleStreams[visibleStreams.length - 1]
    ?? null;
  const aggregate = visibleStreams.reduce(
    (totals, stream) => {
      const summary = liveStreamSummary(stream);
      totals.events += summary.eventCount;
      totals.tools += summary.toolCount;
      totals.files += summary.fileCount;
      totals.errors += summary.errorCount;
      totals.output += summary.outputCharacters;
      return totals;
    },
    { events: 0, tools: 0, files: 0, errors: 0, output: 0 },
  );
  const archivedCount = streams.filter(isRedactedLiveStreamArchive).length;
  const clearLogHistory = () => {
    try {
      window.localStorage.removeItem(LOGS_ARCHIVE_STORAGE_KEY);
    } catch {
      // The in-memory history can still be cleared if WebView storage is unavailable.
    }
    setStreams([]);
    setSelectedRequestId(null);
  };
  const cancelRequest = async (requestId: string) => {
    if (cancellingRequestId) return;
    setCancellingRequestId(requestId);
    setRequestCancelError("");
    try {
      const cancelled = await api.stopGenerationRequest(requestId);
      if (!cancelled) {
        setRequestCancelError("That request is no longer active.");
        return;
      }
      setStreams((current) => current.map((stream) =>
        stream.request_id === requestId ? { ...stream, status: "cancelled" } : stream
      ));
    } catch (error) {
      setRequestCancelError(error instanceof Error ? error.message : String(error));
    } finally {
      setCancellingRequestId(null);
    }
  };

  return (
    <section className="ib-logs-workspace flex h-full min-h-0 flex-col" data-testid="logs-workspace">
      <header className="ib-logs-header shrink-0">
        <div className="flex min-w-0 flex-1 items-center gap-3">
          <span className={`ib-logs-live-orb ${isRunning ? "is-live" : ""}`} aria-hidden="true" />
          <div className="min-w-0">
            <div className="truncate text-xs font-semibold uppercase tracking-[0.18em]" style={{ color: "var(--text-1)" }}>
              Inference trace explorer
            </div>
            <div className="truncate text-[11px]" style={{ color: "var(--text-2)" }}>
              {active
                ? `${activeStreams.length === 1 ? "Live" : `${activeStreams.length} live requests`} · latest ${formatLiveElapsed(active.started_at, nowMs)} · ${active.events.length || "waiting for first"} event${active.events.length === 1 ? "" : "s"}`
                : latestCompletedOrActive
                  ? `Latest ${latestCompletedOrActive.status} · ${formatLiveDateTime(latestCompletedOrActive.started_at)}`
                  : "Waiting for the next generation"}
            </div>
          </div>
        </div>
        <div className="ib-logs-stat-strip" aria-label="Visible log totals">
          <LogMetric label="Live" value={activeStreams.length} tone={activeStreams.length ? "info" : "neutral"} />
          <LogMetric label="Events" value={aggregate.events} tone="info" />
          <LogMetric label="Tools" value={aggregate.tools} tone="tool" />
          <LogMetric label="Files" value={aggregate.files} tone="file" />
          <LogMetric label="Errors" value={aggregate.errors} tone={aggregate.errors ? "error" : "neutral"} />
        </div>
        <div className="ib-logs-toolbar">
          <div className="ib-logs-view-switcher" role="tablist" aria-label="Log explorer view">
            {([
              ["trace", Network, "Trace map"],
              ["timeline", ListTree, "Timeline"],
              ["compare", Columns3, "Compare"],
              ["terminal", Terminal, "Terminal"],
            ] as const).map(([id, Icon, label]) => (
              <button key={id} type="button" role="tab" aria-selected={workspaceView === id} className={workspaceView === id ? "is-active" : ""} onClick={() => setWorkspaceView(id)} title={`${label} view`}>
                <Icon size={13} />
                {label}
              </button>
            ))}
          </div>
          <label className="ib-logs-search">
            <Search size={13} aria-hidden="true" />
            <input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Request, model, source or tool…" aria-label="Filter inference traces" />
          </label>
          <button type="button" className={`ib-logs-tool-button ${showHistory ? "is-active" : ""}`} onClick={() => setShowHistory((value) => !value)} title="Toggle complete history or latest request only">
            <GitBranch size={13} /> {showHistory ? "History" : "Latest"}
          </button>
          {active && (
            <button type="button" className={`ib-logs-tool-button ${followLive ? "is-live" : ""}`} onClick={() => setFollowLive((value) => !value)} title={followLive ? "Pause automatic scrolling" : "Resume automatic scrolling"}>
              <Activity size={13} /> {followLive ? "Following" : "Resume"}
            </button>
          )}
          {selectedStream && isLiveStreamRunningStatus(selectedStream.status) && (
            <button
              type="button"
              className="ib-logs-tool-button is-danger"
              onClick={() => { void cancelRequest(selectedStream.request_id); }}
              disabled={cancellingRequestId !== null}
              title={`Cancel only request ${selectedStream.request_id}`}
            >
              {cancellingRequestId === selectedStream.request_id
                ? <LoaderCircle className="animate-spin" size={13} />
                : <Square size={13} />}
              {cancellingRequestId === selectedStream.request_id ? "Stopping" : "Stop selected"}
            </button>
          )}
          <button
            type="button"
            className={`ib-logs-tool-button ${archiveEnabled ? "is-secure" : ""}`}
            onClick={() => setArchiveEnabled((value) => !value)}
            title={archiveEnabled
              ? `Redacted archive enabled. ${archivedCount} archived request${archivedCount === 1 ? "" : "s"}; raw prompts, outputs, reasoning, paths and payloads are never stored.`
              : "Enable the local redacted archive. Raw prompts, outputs, reasoning, paths and payloads will not be stored."}
          >
            {archiveEnabled ? <ShieldCheck size={13} /> : <Archive size={13} />}
            Archive {archiveEnabled ? "on" : "off"}
          </button>
          {workspaceView === "terminal" && (
            <div className="ib-logs-output-modes" aria-label="Terminal output mode">
              {(["log", "visible", "reasoning", "events", "full", "json"] as const).map((item) => (
                <button key={item} type="button" className={mode === item ? "is-active" : ""} onClick={() => setMode(item)}>
                  {item === "log" ? "Clean" : item === "full" ? "Raw" : item === "visible" ? "Text" : item === "reasoning" ? "Think" : item === "events" ? "Events" : "JSON"}
                </button>
              ))}
            </div>
          )}
          <button type="button" className="ib-logs-tool-button" onClick={() => void navigator.clipboard.writeText(copyOutput())} title="Copy the visible log selection">
            <Copy size={13} /> Copy
          </button>
          <button type="button" className="ib-logs-tool-button" onClick={() => downloadLiveStreamExport(visibleStreams)} disabled={visibleStreams.length === 0} title="Export visible requests as structured JSON">
            <Download size={13} /> Export
          </button>
          <button type="button" className="ib-logs-tool-button" onClick={clearLogHistory} disabled={streams.length === 0} title="Clear in-memory history and the local redacted archive">
            <X size={13} /> Clear
          </button>
          {archiveError && <span className="ib-logs-archive-error" title={archiveError}>Archive unavailable</span>}
          {requestCancelError && <span className="ib-logs-archive-error" title={requestCancelError}>Cancel failed</span>}
        </div>
      </header>

      {visibleStreams.length === 0 ? (
        <LogsEmptyState filtered={Boolean(q)} />
      ) : workspaceView === "trace" ? (
        <LiveTraceExplorer streams={visibleStreams} selectedStream={selectedStream} onSelectStream={setSelectedRequestId} nowMs={nowMs} />
      ) : workspaceView === "timeline" ? (
        <LiveStreamTimeline streams={visibleStreams} selectedRequestId={selectedStream?.request_id ?? null} onSelectStream={setSelectedRequestId} />
      ) : workspaceView === "compare" ? (
        <LiveStreamComparison streams={visibleStreams} />
      ) : (
        <div
          ref={outputRef}
          className="ib-live-log-terminal ib-scroll-region min-h-0 flex-1 overflow-auto"
          onScroll={(event) => {
            if (!active) return;
            const node = event.currentTarget;
            const distanceFromBottom = node.scrollHeight - node.scrollTop - node.clientHeight;
            setFollowLive(distanceFromBottom <= 32);
          }}
        >
          <div className="ib-live-log-streams">
            {visibleStreams.map((stream) => {
                const output = liveStreamOutput(stream, mode);
                const running = isLiveStreamRunningStatus(stream.status);
                const waitingForFirstToken = running && stream.events.length === 0;
                const completedAt = liveCompletedAt(stream);
                const expanded = isExpanded(stream);
                const level = liveStreamLogLevel(stream.status);
                return (
                  <article key={stream.request_id} className={`ib-live-log-section ${running ? "is-running" : ""}`}>
                    <div onClick={() => toggleExpanded(stream)} className="ib-live-log-line" role="button" tabIndex={0} aria-expanded={expanded} onKeyDown={(event) => {
                      if (event.key === "Enter" || event.key === " ") {
                        event.preventDefault();
                        toggleExpanded(stream);
                      }
                    }}>
                      <span className="ib-live-log-time">{formatLiveDateTime(stream.started_at)}</span>
                      <span className={`ib-live-log-level is-${level.toLowerCase()}`}>[{level}]</span>
                      <span className="ib-live-log-source">[{liveStreamLogSource(stream.source)}]</span>
                      <span className="ib-live-log-arrow">-&gt;</span>
                      <span className="ib-live-log-model">{stream.model}</span>
                      <span className="ib-live-log-status">{stream.status}</span>
                      <span className="ib-live-log-request" title={stream.request_id}>{shortLiveRequestId(stream.request_id)}</span>
                      {running && <span className="ib-live-log-live-detail">{waitingForFirstToken ? `waiting for first token - ${formatLiveElapsed(stream.started_at, nowMs)}` : `live - ${stream.events.length} events - ${formatLiveElapsed(stream.started_at, nowMs)}`}</span>}
                      {completedAt && <span className="ib-live-log-completed">done {formatLiveDateTime(completedAt)}</span>}
                      <span className="ib-live-log-chevron" aria-hidden="true">{expanded ? "▾" : "▸"}</span>
                    </div>
                    {expanded && <LiveStreamOutputView stream={stream} mode={mode} output={output} fallback={emptyLiveStreamMessage(mode, stream, nowMs)} />}
                  </article>
                );
              })}
          </div>
        </div>
      )}
    </section>
  );
}

function LogMetric({
  label,
  value,
  tone,
}: {
  label: string;
  value: number;
  tone: "neutral" | "info" | "tool" | "file" | "error";
}) {
  return (
    <div className={`ib-logs-metric is-${tone}`} title={`${label}: ${value.toLocaleString()}`}>
      <span>{label}</span>
      <strong>{value.toLocaleString()}</strong>
    </div>
  );
}

function LogsEmptyState({ filtered }: { filtered: boolean }) {
  return (
    <div className="flex min-h-0 flex-1 items-center justify-center p-8" data-testid="logs-empty-state">
      <div className="max-w-md text-center">
        <span className="mx-auto flex h-14 w-14 items-center justify-center rounded-2xl" style={{ background: "var(--surface-2)", border: "1px solid var(--border)", color: "var(--text-2)" }}>
          {filtered ? <Search size={22} /> : <Network size={22} />}
        </span>
        <h3 className="mt-4 text-sm font-semibold" style={{ color: "var(--text-0)" }}>{filtered ? "No matching traces" : "Trace explorer is ready"}</h3>
        <p className="mt-2 text-xs leading-5" style={{ color: "var(--text-2)" }}>
          {filtered ? "Try a request ID, model name, source, or tool name." : "Start a chat or API completion. Prompt, reasoning, tools, files, output, and errors will appear here as one connected request graph."}
        </p>
      </div>
    </div>
  );
}

interface PositionedTraceNode extends LiveStreamTraceNode {
  x: number;
  y: number;
}

function positionTraceNodes(nodes: LiveStreamTraceNode[]): PositionedTraceNode[] {
  const root = nodes.find((node) => node.kind === "request");
  if (!root) return [];
  const positioned = new Map<string, PositionedTraceNode>();
  positioned.set(root.id, { ...root, x: 380, y: 245 });
  const primary = nodes.filter((node) => node.parentId === root.id);
  primary.forEach((node, index) => {
    const angle = -Math.PI / 2 + (index / Math.max(primary.length, 1)) * Math.PI * 2;
    positioned.set(node.id, {
      ...node,
      x: 380 + Math.cos(angle) * 235,
      y: 245 + Math.sin(angle) * 155,
    });
  });
  const children = nodes.filter((node) => node.parentId && node.parentId !== root.id);
  const siblingsByParent = new Map<string, LiveStreamTraceNode[]>();
  children.forEach((node) => {
    const key = node.parentId ?? root.id;
    siblingsByParent.set(key, [...(siblingsByParent.get(key) ?? []), node]);
  });
  children.forEach((node) => {
    const parent = positioned.get(node.parentId ?? root.id) ?? positioned.get(root.id)!;
    const siblings = siblingsByParent.get(node.parentId ?? root.id) ?? [node];
    const index = siblings.findIndex((item) => item.id === node.id);
    const parentAngle = Math.atan2(parent.y - 245, parent.x - 380);
    const spread = (index - (siblings.length - 1) / 2) * 0.18;
    positioned.set(node.id, {
      ...node,
      x: Math.max(70, Math.min(690, 380 + Math.cos(parentAngle + spread) * 320)),
      y: Math.max(42, Math.min(458, 245 + Math.sin(parentAngle + spread) * 218)),
    });
  });
  return nodes.flatMap((node) => positioned.get(node.id) ?? []);
}

function traceKindLabel(kind: LiveStreamTraceKind) {
  if (kind === "reasoning") return "THINK";
  return kind.toUpperCase();
}

function TraceKindIcon({ kind, size = 14 }: { kind: LiveStreamTraceKind; size?: number }) {
  if (kind === "request") return <CircleDot size={size} />;
  if (kind === "model") return <Activity size={size} />;
  if (kind === "input") return <MessageSquare size={size} />;
  if (kind === "reasoning") return <Brain size={size} />;
  if (kind === "tool") return <Wrench size={size} />;
  if (kind === "result") return <CheckCircle2 size={size} />;
  if (kind === "file") return <FileText size={size} />;
  if (kind === "error") return <AlertTriangle size={size} />;
  return <Terminal size={size} />;
}

function LiveTraceExplorer({
  streams,
  selectedStream,
  onSelectStream,
  nowMs,
}: {
  streams: LiveStreamSnapshot[];
  selectedStream: LiveStreamSnapshot | null;
  onSelectStream: (requestId: string) => void;
  nowMs: number;
}) {
  const nodes = selectedStream ? liveStreamTraceNodes(selectedStream) : [];
  const positionedNodes = positionTraceNodes(nodes.slice(0, 24));
  const rootNode = nodes.find((node) => node.kind === "request") ?? null;
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(rootNode?.id ?? null);

  useEffect(() => {
    setSelectedNodeId(rootNode?.id ?? null);
  }, [selectedStream?.request_id, rootNode?.id]);

  const selectedNode = nodes.find((node) => node.id === selectedNodeId) ?? rootNode;
  const positions = new Map(positionedNodes.map((node) => [node.id, node]));
  const summary = selectedStream ? liveStreamSummary(selectedStream) : null;
  const toolCalls = selectedStream ? liveStreamToolCalls(selectedStream) : [];
  const prompt = selectedStream ? liveStreamInputText(selectedStream) : "";
  const running = selectedStream ? isLiveStreamRunningStatus(selectedStream.status) : false;

  return (
    <div className="ib-trace-explorer min-h-0 flex-1" data-testid="logs-spider-view">
      <aside className="ib-trace-request-rail" aria-label="Captured requests">
        <div className="ib-trace-pane-title"><GitBranch size={13} /> Requests <span>{streams.length}</span></div>
        <div className="ib-scroll-region min-h-0 flex-1 overflow-y-auto p-2">
          {[...streams].reverse().map((stream) => {
            const itemSummary = liveStreamSummary(stream);
            const selected = stream.request_id === selectedStream?.request_id;
            const itemRunning = isLiveStreamRunningStatus(stream.status);
            return (
              <button key={stream.request_id} type="button" className={`ib-trace-request-card ${selected ? "is-selected" : ""}`} onClick={() => onSelectStream(stream.request_id)} title={stream.request_id}>
                <span className={`ib-trace-request-status ${itemRunning ? "is-live" : stream.status === "error" ? "is-error" : ""}`} />
                <span className="min-w-0 flex-1">
                  <span className="flex items-center justify-between gap-2">
                    <strong className="truncate">{shortLiveRequestId(stream.request_id)}</strong>
                    <time>{formatLiveDateTime(stream.started_at)}</time>
                  </span>
                  <span className="mt-1 block truncate">{stream.model}</span>
                  <span className="mt-2 flex flex-wrap gap-1.5">
                    <small>{itemSummary.eventCount} events</small>
                    {itemSummary.toolCount > 0 && <small className="is-tool">{itemSummary.toolCount} tools</small>}
                    {itemSummary.fileCount > 0 && <small className="is-file">{itemSummary.fileCount} files</small>}
                    {itemSummary.errorCount > 0 && <small className="is-error">{itemSummary.errorCount} errors</small>}
                  </span>
                </span>
              </button>
            );
          })}
        </div>
      </aside>

      <main className="ib-trace-map-pane min-w-0">
        <div className="ib-trace-pane-title">
          <Network size={13} /> Exploded request map
          {selectedStream && <span>{nodes.length > positionedNodes.length ? `${positionedNodes.length}/${nodes.length} nodes` : `${nodes.length} nodes`}</span>}
        </div>
        <div className="relative min-h-0 flex-1 overflow-hidden">
          <svg className="ib-trace-map" viewBox="0 0 760 500" role="img" aria-label="Request spider trace showing model, prompt, reasoning, tools, files, output and errors">
            <defs>
              <radialGradient id="ib-trace-map-glow" cx="50%" cy="50%" r="50%">
                <stop offset="0%" stopColor="#34d399" stopOpacity="0.10" />
                <stop offset="100%" stopColor="#34d399" stopOpacity="0" />
              </radialGradient>
            </defs>
            <circle cx="380" cy="245" r="205" fill="url(#ib-trace-map-glow)" />
            <circle className="ib-trace-orbit" cx="380" cy="245" r="155" />
            <circle className="ib-trace-orbit is-outer" cx="380" cy="245" r="220" />
            {positionedNodes.filter((node) => node.parentId).map((node) => {
              const parent = positions.get(node.parentId ?? "");
              if (!parent) return null;
              return <line key={`edge:${node.id}`} className={`ib-trace-edge is-${node.kind}`} x1={parent.x} y1={parent.y} x2={node.x} y2={node.y} />;
            })}
            {positionedNodes.map((node) => {
              const selected = node.id === selectedNode?.id;
              const width = node.kind === "request" ? 154 : node.kind === "file" ? 118 : 138;
              const height = node.kind === "request" ? 62 : 50;
              return (
                <g key={node.id} className={`ib-trace-node is-${node.kind} ${selected ? "is-selected" : ""}`} role="button" tabIndex={0} aria-label={`${node.label}: ${node.detail}`} onClick={() => setSelectedNodeId(node.id)} onKeyDown={(event) => {
                  if (event.key === "Enter" || event.key === " ") {
                    event.preventDefault();
                    setSelectedNodeId(node.id);
                  }
                }}>
                  <rect x={node.x - width / 2} y={node.y - height / 2} width={width} height={height} rx="8" />
                  <text className="ib-trace-node-kind" x={node.x} y={node.y - 8} textAnchor="middle">{traceKindLabel(node.kind)}</text>
                  <text className="ib-trace-node-label" x={node.x} y={node.y + 10} textAnchor="middle">{node.label.length > 19 ? `${node.label.slice(0, 18)}…` : node.label}</text>
                  {node.kind === "request" && <text className="ib-trace-node-detail" x={node.x} y={node.y + 25} textAnchor="middle">{shortLiveRequestId(node.detail)}</text>}
                </g>
              );
            })}
          </svg>
          {running && <div className="ib-trace-live-badge"><span /> Live · {formatLiveElapsed(selectedStream?.started_at ?? "", nowMs)}</div>}
        </div>
      </main>

      <aside className="ib-trace-inspector">
        <div className="ib-trace-pane-title"><ListTree size={13} /> Inspector</div>
        {selectedStream && selectedNode && summary ? (
          <div className="ib-scroll-region min-h-0 flex-1 overflow-y-auto p-3">
            <div className={`ib-trace-inspector-heading is-${selectedNode.kind}`}>
              <span><TraceKindIcon kind={selectedNode.kind} size={16} /></span>
              <div className="min-w-0 flex-1"><small>{traceKindLabel(selectedNode.kind)}</small><strong className="truncate">{selectedNode.label}</strong></div>
              <button type="button" onClick={() => void navigator.clipboard.writeText(selectedNode.detail)} title="Copy selected node"><Copy size={13} /></button>
            </div>
            <dl className="ib-trace-facts">
              <div><dt>Status</dt><dd>{selectedStream.status}</dd></div>
              <div><dt>Source</dt><dd>{liveStreamLogSource(selectedStream.source)}</dd></div>
              <div><dt>Started</dt><dd>{formatLiveDateTime(selectedStream.started_at)}</dd></div>
              <div><dt>Events</dt><dd>{summary.eventCount}</dd></div>
              <div><dt>Output</dt><dd>{summary.outputCharacters.toLocaleString()} chars</dd></div>
              <div><dt>Tools / files</dt><dd>{summary.toolCount} / {summary.fileCount}</dd></div>
            </dl>
            <InspectorBlock title={selectedNode.kind === "request" ? "Request ID" : "Node detail"} text={selectedNode.detail} />
            {selectedNode.kind === "request" && (selectedStream.request_data
              ? <InspectorBlock key={`request-data:${selectedStream.request_id}`} title="Request data · redacted preview" text={selectedStream.request_data} />
              : <section className="ib-trace-inspector-block"><h4>Request data</h4><p className="ib-trace-unavailable">{isRedactedLiveStreamArchive(selectedStream) ? "Request body removed from saved history for privacy." : "Request body was not captured for this trace. New API requests will show it here."}</p></section>)}
            {selectedNode.kind === "request" && prompt && <InspectorBlock title="Prompt" text={prompt} />}
            {selectedNode.kind === "request" && toolCalls.length > 0 && (
              <section className="ib-trace-inspector-block">
                <h4>Reconstructed tools</h4>
                {toolCalls.map((call) => (
                  <div className={`ib-trace-tool-summary is-${call.status}`} key={call.id}>
                    <strong>
                      {call.status === "completed" ? <CheckCircle2 size={12} /> : call.status === "failed" ? <AlertTriangle size={12} /> : <Wrench size={12} />}
                      {call.name}
                      <span>{call.status}{call.durationMs == null ? "" : ` · ${call.durationMs.toLocaleString()} ms`}</span>
                    </strong>
                    <code>{call.argumentsValue == null ? call.argumentsText || "No arguments" : JSON.stringify(call.argumentsValue, null, 2)}</code>
                    {call.resultText && <details><summary>Result</summary><code>{call.resultText}</code></details>}
                  </div>
                ))}
              </section>
            )}
            {selectedNode.kind === "request" && selectedStream.reasoning_output.trim() && <InspectorBlock title="Reasoning" text={selectedStream.reasoning_output} collapsible />}
            {selectedNode.kind === "request" && (selectedStream.visible_output.trim() || bufferedVisibleText(selectedStream)) && <InspectorBlock title="Visible output" text={selectedStream.visible_output.trim() || bufferedVisibleText(selectedStream)} />}
          </div>
        ) : <div className="p-4 text-xs" style={{ color: "var(--text-2)" }}>Select a request or node to inspect it.</div>}
      </aside>
    </div>
  );
}

function InspectorBlock({ title, text, collapsible = false }: { title: string; text: string; collapsible?: boolean }) {
  const [expanded, setExpanded] = useState(false);
  const clipped = text.length > 4_000 && !expanded;
  const content = <>
    <pre>{clipped ? `${text.slice(0, 4_000)}\n… ${text.length - 4_000} more characters` : text}</pre>
    {text.length > 4_000 && <button type="button" className="ib-trace-show-more" onClick={() => setExpanded((value) => !value)}>{expanded ? "Show less" : `Show all ${text.length.toLocaleString()} characters`}</button>}
  </>;
  if (collapsible) {
    return <details className="ib-trace-inspector-block"><summary>{title}</summary>{content}</details>;
  }
  return <section className="ib-trace-inspector-block"><h4>{title}</h4>{content}</section>;
}

function LiveStreamTimeline({
  streams,
  selectedRequestId,
  onSelectStream,
}: {
  streams: LiveStreamSnapshot[];
  selectedRequestId: string | null;
  onSelectStream: (requestId: string) => void;
}) {
  const entries = streams.flatMap((stream) => liveStreamTraceNodes(stream)
    .filter((node) => node.kind !== "request")
    .map((node) => ({ stream, node })))
    .sort((left, right) => left.node.timestamp.localeCompare(right.node.timestamp))
    .slice(-300);
  return (
    <div className="ib-logs-timeline ib-scroll-region min-h-0 flex-1 overflow-y-auto" data-testid="logs-timeline-view">
      <div className="mx-auto max-w-6xl px-5 py-4">
        {entries.map(({ stream, node }) => (
          <button key={`${stream.request_id}:${node.id}`} type="button" className={`ib-logs-timeline-row is-${node.kind} ${stream.request_id === selectedRequestId ? "is-selected" : ""}`} onClick={() => onSelectStream(stream.request_id)}>
            <span className="ib-logs-timeline-time">{formatLiveDateTime(node.timestamp)}</span>
            <span className="ib-logs-timeline-marker"><TraceKindIcon kind={node.kind} size={13} /></span>
            <span className="min-w-0 text-left">
              <span className="flex flex-wrap items-center gap-2"><strong>{node.label}</strong><small>{shortLiveRequestId(stream.request_id)}</small><small>{stream.model}</small></span>
              <span className="mt-1 block truncate">{node.detail}</span>
            </span>
          </button>
        ))}
      </div>
    </div>
  );
}

function LiveStreamComparison({ streams }: { streams: LiveStreamSnapshot[] }) {
  const [leftId, setLeftId] = useState(() => streams.at(-2)?.request_id ?? streams.at(-1)?.request_id ?? "");
  const [rightId, setRightId] = useState(() => streams.at(-1)?.request_id ?? "");

  useEffect(() => {
    setLeftId((current) => streams.some((stream) => stream.request_id === current)
      ? current
      : streams.at(-2)?.request_id ?? streams.at(-1)?.request_id ?? "");
    setRightId((current) => streams.some((stream) => stream.request_id === current)
      ? current
      : streams.at(-1)?.request_id ?? "");
  }, [streams]);

  if (streams.length < 2) {
    return (
      <div className="flex min-h-0 flex-1 items-center justify-center p-8" data-testid="logs-compare-empty">
        <div className="max-w-md text-center">
          <span className="mx-auto flex h-14 w-14 items-center justify-center rounded-2xl" style={{ background: "var(--surface-2)", border: "1px solid var(--border)", color: "var(--text-2)" }}><Columns3 size={22} /></span>
          <h3 className="mt-4 text-sm font-semibold" style={{ color: "var(--text-0)" }}>Capture one more request</h3>
          <p className="mt-2 text-xs leading-5" style={{ color: "var(--text-2)" }}>Comparison needs two traces. Enable the redacted archive if you want completed requests to remain available after restarting IB.</p>
        </div>
      </div>
    );
  }

  const left = streams.find((stream) => stream.request_id === leftId) ?? streams.at(-2)!;
  const right = streams.find((stream) => stream.request_id === rightId) ?? streams.at(-1)!;
  const comparison = compareLiveStreams(left, right);
  const metrics = [
    ["Events", comparison.left.eventCount, comparison.right.eventCount, comparison.deltas.events],
    ["Tools", comparison.left.toolCount, comparison.right.toolCount, comparison.deltas.tools],
    ["Files", comparison.left.fileCount, comparison.right.fileCount, comparison.deltas.files],
    ["Errors", comparison.left.errorCount, comparison.right.errorCount, comparison.deltas.errors],
    ["Output chars", comparison.left.outputCharacters, comparison.right.outputCharacters, comparison.deltas.output],
    ["Reasoning chars", comparison.left.reasoningCharacters, comparison.right.reasoningCharacters, comparison.deltas.reasoning],
  ] as const;

  return (
    <div className="ib-logs-compare ib-scroll-region min-h-0 flex-1 overflow-y-auto" data-testid="logs-compare-view">
      <div className="mx-auto max-w-7xl p-4">
        <div className="ib-logs-compare-selectors">
          <TraceComparisonSelector label="Baseline" value={left.request_id} streams={streams} onChange={setLeftId} />
          <div className="ib-logs-compare-vs"><Columns3 size={16} /><span>versus</span></div>
          <TraceComparisonSelector label="Candidate" value={right.request_id} streams={streams} onChange={setRightId} />
        </div>

        <div className="ib-logs-compare-headings">
          <TraceComparisonHeading stream={left} />
          <div aria-hidden="true" />
          <TraceComparisonHeading stream={right} />
        </div>

        <section className="ib-logs-compare-metrics" aria-label="Trace metric comparison">
          {metrics.map(([label, leftValue, rightValue, delta]) => (
            <div className="ib-logs-compare-row" key={label}>
              <strong>{leftValue.toLocaleString()}</strong>
              <span>{label}<small className={delta > 0 ? "is-up" : delta < 0 ? "is-down" : ""}>{delta > 0 ? "+" : ""}{delta.toLocaleString()}</small></span>
              <strong>{rightValue.toLocaleString()}</strong>
            </div>
          ))}
        </section>

        <div className="ib-logs-tool-diff-grid">
          <ToolDiffCard title="Shared tools" tools={comparison.sharedTools} tone="shared" />
          <ToolDiffCard title="Only in baseline" tools={comparison.removedTools} tone="removed" />
          <ToolDiffCard title="Only in candidate" tools={comparison.addedTools} tone="added" />
        </div>

        {(isRedactedLiveStreamArchive(left) || isRedactedLiveStreamArchive(right)) && (
          <div className="ib-logs-archive-note"><ShieldCheck size={14} /> Archived traces contain structural metadata and totals only. Prompts, model output, reasoning, file paths, arguments, and results remain redacted.</div>
        )}
      </div>
    </div>
  );
}

function TraceComparisonSelector({
  label,
  value,
  streams,
  onChange,
}: {
  label: string;
  value: string;
  streams: LiveStreamSnapshot[];
  onChange: (requestId: string) => void;
}) {
  return (
    <label className="ib-logs-compare-selector">
      <span>{label}</span>
      <select value={value} onChange={(event) => onChange(event.target.value)}>
        {[...streams].reverse().map((stream) => (
          <option value={stream.request_id} key={stream.request_id}>
            {formatLiveDateTime(stream.started_at)} · {stream.model} · {shortLiveRequestId(stream.request_id)}{isRedactedLiveStreamArchive(stream) ? " · archived" : ""}
          </option>
        ))}
      </select>
    </label>
  );
}

function TraceComparisonHeading({ stream }: { stream: LiveStreamSnapshot }) {
  return (
    <article className="ib-logs-compare-heading">
      <span className={`ib-trace-request-status ${isLiveStreamRunningStatus(stream.status) ? "is-live" : stream.status === "error" ? "is-error" : ""}`} />
      <div className="min-w-0">
        <strong>{stream.model}</strong>
        <span>{liveStreamLogSource(stream.source)} · {stream.status} · {shortLiveRequestId(stream.request_id)}</span>
      </div>
      {isRedactedLiveStreamArchive(stream) && <ShieldCheck size={15} aria-label="Redacted archive" />}
    </article>
  );
}

function ToolDiffCard({ title, tools, tone }: { title: string; tools: string[]; tone: "shared" | "removed" | "added" }) {
  return (
    <section className={`ib-logs-tool-diff is-${tone}`}>
      <h4>{title}<span>{tools.length}</span></h4>
      <div>{tools.length > 0 ? tools.map((tool) => <code key={tool}>{tool}</code>) : <small>None</small>}</div>
    </section>
  );
}

function downloadLiveStreamExport(streams: LiveStreamSnapshot[]) {
  const payload = streams.map((stream) => ({
    ...stream,
    summary: liveStreamSummary(stream),
    reconstructed_tools: liveStreamToolCalls(stream),
    trace: liveStreamTraceNodes(stream),
  }));
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = `inferencebridge-traces-${new Date().toISOString().replace(/[:.]/g, "-")}.json`;
  anchor.click();
  URL.revokeObjectURL(url);
}

function LiveStreamOutputView({
  stream,
  mode,
  output,
  fallback,
}: {
  stream: LiveStreamSnapshot;
  mode: LiveStreamViewMode;
  output: string;
  fallback: string;
}) {
  if (!output) {
    return <div className="ib-live-log-output is-empty">{fallback}</div>;
  }

  if (mode === "log") {
    return (
      <div className="ib-live-log-output is-structured">
        {liveStreamTerminalRows(stream).map((row, index) => (
          <div className="ib-live-log-record" key={`${row.timestamp}-${row.kind}-${index}`}>
            <span className="ib-live-log-record-time">{formatLiveDateTime(row.timestamp)}</span>
            <span className={`ib-live-log-record-level is-${row.kind.toLowerCase()}`}>[{row.kind}]</span>
            <span className="ib-live-log-record-source">[{row.source}]</span>
            <span className="ib-live-log-record-direction">{row.direction}</span>
            <span className={`ib-live-log-record-message is-${row.kind.toLowerCase()}`}>
              {row.kind === "TOOL" ? <JsonSyntax text={row.message} /> : row.message}
            </span>
          </div>
        ))}
      </div>
    );
  }

  return (
    <div className={`ib-live-log-output is-code is-${mode}`}>
      {output.replace(/\r\n/g, "\n").split("\n").map((line, index) => (
        <div className="ib-live-log-code-line" key={index}>
          <ColouredLogLine line={line} mode={mode} />
        </div>
      ))}
    </div>
  );
}

function ColouredLogLine({ line, mode }: { line: string; mode: LiveStreamViewMode }) {
  const transcriptLabel = line.match(/^\[(INPUT|OUTPUT|RAW OUTPUT|REASONING)\]$/)?.[1];
  if (transcriptLabel) {
    return <span className={`ib-live-log-transcript-label is-${transcriptLabel.toLowerCase().replace(" ", "-")}`}>[{transcriptLabel}]</span>;
  }

  if (mode === "json") return <JsonSyntax text={line || " "} />;

  if (mode === "full") {
    const sse = line.match(/^(data:|event:)(\s*)(.*)$/);
    if (sse) {
      return (
        <>
          <span className="ib-live-log-sse-prefix">{sse[1]}</span>
          {sse[2]}
          <JsonSyntax text={sse[3]} />
        </>
      );
    }
  }

  if (mode === "events") {
    const event = line.match(/^(\[[^\]]+\])\s+(\S+)(.*)$/);
    if (event) {
      return (
        <>
          <span className="ib-live-log-event-time">{event[1]}</span>{" "}
          <span className={`ib-live-log-event-kind is-${eventKindClass(event[2])}`}>{event[2]}</span>
          {event[3]}
        </>
      );
    }
  }

  return <>{line || " "}</>;
}

function eventKindClass(kind: string) {
  const normalized = kind.toLowerCase();
  if (normalized.includes("error")) return "error";
  if (normalized.includes("tool")) return "tool";
  if (normalized.includes("reason")) return "think";
  if (normalized.includes("input")) return "input";
  if (normalized.includes("content")) return "output";
  return "info";
}

function JsonSyntax({ text }: { text: string }) {
  const pattern = /"(?:\\.|[^"\\])*"|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|\b(?:true|false|null)\b/g;
  const tokens = [];
  let lastIndex = 0;
  let match: RegExpExecArray | null;

  while ((match = pattern.exec(text)) !== null) {
    if (match.index > lastIndex) tokens.push(text.slice(lastIndex, match.index));
    const token = match[0];
    let tokenClass = "literal";
    if (token.startsWith('"')) {
      tokenClass = /^\s*:/.test(text.slice(match.index + token.length)) ? "key" : "string";
    } else if (/^-?\d/.test(token)) {
      tokenClass = "number";
    }
    tokens.push(<span className={`ib-live-log-json-${tokenClass}`} key={`${match.index}-${tokenClass}`}>{token}</span>);
    lastIndex = match.index + token.length;
  }

  if (lastIndex < text.length) tokens.push(text.slice(lastIndex));
  return <>{tokens}</>;
}

function liveStreamOutput(stream: LiveStreamSnapshot, mode: LiveStreamViewMode) {
  const input = liveStreamInputText(stream);
  if (mode === "log") {
    return liveStreamTerminalRows(stream)
      .map((row) => `${formatLiveDateTime(row.timestamp)} [${row.kind}] [${row.source}] ${row.direction} ${row.message}`)
      .join("\n");
  }
  if (mode === "full") {
    return formatLiveStreamTranscript(
      input,
      scrubToolLogNoise(stream.raw_output) || liveToolSummary(stream),
      "RAW OUTPUT",
    );
  }
  if (mode === "visible") {
    return formatLiveStreamTranscript(
      input,
      scrubToolLogNoise(stream.visible_output) || bufferedVisibleText(stream) || liveToolSummary(stream),
    );
  }
  if (mode === "reasoning") {
    return formatLiveStreamTranscript(input, stream.reasoning_output, "REASONING");
  }
  if (mode === "json") return JSON.stringify(stream, null, 2);
  return stream.events.map((event) => `[${formatLiveDateTime(event.timestamp)}] ${event.kind}\n${event.text}`).join("\n\n");
}

function liveStreamBlock(stream: LiveStreamSnapshot, mode: LiveStreamViewMode) {
  const level = liveStreamLogLevel(stream.status);
  const completedAt = liveCompletedAt(stream);
  return [
    `${formatLiveDateTime(stream.started_at)} [${level}] [${liveStreamLogSource(stream.source)}] -> ${stream.model} ${stream.status} ${stream.request_id}${completedAt ? ` done ${formatLiveDateTime(completedAt)}` : ""}`,
    liveStreamOutput(stream, mode),
  ]
    .filter(Boolean)
    .join("\n");
}

function liveCompletedAt(stream: LiveStreamSnapshot) {
  if (isLiveStreamRunningStatus(stream.status)) return null;
  return stream.events[stream.events.length - 1]?.timestamp ?? stream.started_at;
}

function formatLiveElapsed(startedAt: string, nowMs: number) {
  const startedMs = Date.parse(startedAt);
  if (Number.isNaN(startedMs)) return "elapsed unknown";
  const seconds = Math.max(0, Math.floor((nowMs - startedMs) / 1_000));
  const hours = Math.floor(seconds / 3_600);
  const minutes = Math.floor((seconds % 3_600) / 60);
  const remainingSeconds = seconds % 60;
  if (hours > 0) return `${hours}h ${minutes}m ${remainingSeconds}s`;
  if (minutes > 0) return `${minutes}m ${remainingSeconds}s`;
  return `${remainingSeconds}s`;
}

function formatLiveDateTime(value: string) {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  const now = new Date();
  const sameDay =
    date.getFullYear() === now.getFullYear() &&
    date.getMonth() === now.getMonth() &&
    date.getDate() === now.getDate();
  if (sameDay) {
    return date.toLocaleTimeString(undefined, {
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
  }
  return date.toLocaleString(undefined, {
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

function shortLiveRequestId(id: string) {
  if (id.length <= 12) return id;
  return `${id.slice(0, 8)}...${id.slice(-6)}`;
}

function emptyLiveStreamMessage(mode: string, stream: LiveStreamSnapshot, nowMs: number) {
  if (isLiveStreamRunningStatus(stream.status) && stream.events.length === 0) {
    return `Preparing prompt / waiting for first token (${formatLiveElapsed(stream.started_at, nowMs)}). Live output will appear here as soon as llama-server emits it.`;
  }
  if (isLiveStreamRunningStatus(stream.status)) {
    if (mode === "reasoning") return "Generation is live; no reasoning tokens have been emitted yet.";
    if (mode === "visible") return "Generation is live; no visible text has been emitted yet.";
    if (mode === "events") return "Generation is live; waiting for the next event.";
    return "Generation is live; waiting for output in this view.";
  }
  if (mode === "reasoning") return "No reasoning tokens captured for this request.";
  if (mode === "visible") return "No visible text captured for this request.";
  if (mode === "events") return "No events captured for this request.";
  return "No output captured for this request.";
}

function scrubToolLogNoise(text: string) {
  let cleaned = text
    .replace(/<\|channel\|?>thought[\s\S]*?<channel\|>/g, "")
    .replace(/<\|channel>thought[\s\S]*?<channel\|>/g, "")
    .replace(/<\|tool_call>[\s\S]*?(?:<tool_call\|>|<\/tool_call>)/g, "")
    .replace(/<tool_call>[\s\S]*?(?:<tool_call\|>|<\/tool_call>)/g, "");
  const markerIndex = ["<|tool_call>", "<tool_call>", "<|channel>thought", "<|channel|>thought"]
    .map((marker) => cleaned.indexOf(marker))
    .filter((index) => index >= 0)
    .sort((a, b) => a - b)[0];
  if (markerIndex != null) {
    cleaned = cleaned.slice(0, markerIndex);
  }
  return cleaned.trim();
}

function bufferedVisibleText(stream: LiveStreamSnapshot) {
  return scrubToolLogNoise(
    stream.events
      .filter((event) => event.kind === "content_buffered")
      .map((event) => event.text)
      .join("")
  );
}

function liveToolSummary(stream: LiveStreamSnapshot) {
  const calls = stream.events.filter((event) => event.kind === "tool_call");
  if (calls.length === 0) return "";
  const names = calls.flatMap((event) => {
    try {
      const parsed = JSON.parse(event.text);
      const items = Array.isArray(parsed) ? parsed : [parsed];
      return items
        .map((item) => item?.function?.name ?? item?.name)
        .filter((name): name is string => typeof name === "string" && name.trim().length > 0);
    } catch {
      return [];
    }
  });
  return names.length > 0
    ? `Tool call${names.length === 1 ? "" : "s"}: ${names.join(", ")}`
    : `${calls.length} tool call event${calls.length === 1 ? "" : "s"} captured.`;
}

function LogsWorkspace({
  snapshot,
  snapshots,
}: {
  snapshot: LiveStreamSnapshot | null;
  snapshots: LiveStreamSnapshot[];
}) {
  return (
    <div className="flex h-full min-h-0 flex-col overflow-hidden">
      <LiveStreamFeedV2 snapshot={snapshot} snapshots={snapshots} />
    </div>
  );
}

function ContextWorkspace({
  contextStatus,
  processStatus,
  gpuStats,
  model,
  onConfigureModel,
  onOpenBenchmarks,
  onStopGeneration,
}: ContextWorkspaceProps) {
  return (
    <ContextPanel
      status={contextStatus}
      processStatus={processStatus}
      gpuStats={gpuStats}
      model={model}
      onConfigureModel={onConfigureModel}
      onOpenBenchmarks={onOpenBenchmarks}
      onStopGeneration={onStopGeneration}
    />
  );
}

function buildReachableApiUrl(settings: AppSettings | null) {
  const host =
    settings?.server_host === "0.0.0.0"
      ? "127.0.0.1"
      : settings?.server_host ?? "127.0.0.1";
  const port = settings?.server_port ?? 8800;
  return `http://${host}:${port}/v1`;
}

function launchPreviewMatchesLoadedModel(
  loadedModelName: string | null,
  previewModelPath: string | null | undefined
) {
  if (!loadedModelName || !previewModelPath) return false;
  const previewName =
    previewModelPath.split(/[\\/]/).pop()?.trim().toLowerCase() ??
    previewModelPath.trim().toLowerCase();
  const requested = loadedModelName.trim().toLowerCase();
  return (
    previewName === requested ||
    previewName.replace(/\.gguf$/i, "") === requested ||
    previewName === requested.replace(/\.gguf$/i, "") ||
    (!!requested && previewName.includes(requested))
  );
}

function filenameLooksVisionCapable(modelName: string | null) {
  const name = modelName?.trim().toLowerCase() ?? "";
  if (!name) return false;
  return (
    name.includes("gemma-4") ||
    name.includes("gemma4") ||
    name.includes("qwen3.5") ||
    name.includes("qwen35") ||
    name.includes("qwen3.6") ||
    name.includes("qwen3.8") ||
    name.includes("tess-4") ||
    name.includes("orcacyber") ||
    name.includes("-vl") ||
    name.includes("_vl") ||
    name.includes("vision") ||
    name.includes("llava") ||
    name.includes("internvl") ||
    name.includes("minicpm-v") ||
    name.includes("minicpmv") ||
    name.includes("pixtral") ||
    name.includes("smolvlm")
  );
}

function App() {
  const [activeTab, setActiveTab] = useState<Tab>("chat");
  const [modelPickerOpen, setModelPickerOpen] = useState(false);
  const [modelLoadRequest, setModelLoadRequest] = useState<ModelLoadRequest | null>(null);
  const [benchmarkFocus, setBenchmarkFocus] = useState({ modelName: null as string | null, request: 0 });
  const [runtimeSettingsFocusRequest, setRuntimeSettingsFocusRequest] = useState(0);
  const [runtimeUpdate, setRuntimeUpdate] = useState<RuntimePackInfo | null>(null);
  const [settings, setSettings] = useState<AppSettings | null>(null);
  const [apiRecoveryMessage, setApiRecoveryMessage] = useState<string | null>(null);
  const [apiRecoveryBusy, setApiRecoveryBusy] = useState(false);

  const model = useModel();
  const session = useSession();
  const chat = useChat(session.activeId);
  const context = useContext();
  const gpuStats = useGpuStats();
  const modelPickerReturnFocus = useRef<HTMLElement | null>(null);

  const hasModel = !!model.processStatus?.model;
  const loadedModelName = model.processStatus?.model ?? null;
  const loadedModelEntry = loadedModelName
    ? model.models.find((entry) => entry.filename === loadedModelName) ?? null
    : null;
  const loadedModelVisionConfigured =
    loadedModelEntry?.supports_vision ?? filenameLooksVisionCapable(loadedModelName);
  const loadedModelSupportsVision =
    loadedModelEntry?.vision_runtime_ready ||
    (loadedModelVisionConfigured &&
      launchPreviewMatchesLoadedModel(
        loadedModelName,
        model.processStatus?.last_launch_preview?.model_path
      ) &&
      !!model.processStatus?.last_launch_preview?.mmproj_path);
  const loadedModelVisionStatusText =
    loadedModelVisionConfigured && !loadedModelSupportsVision && loadedModelName
      ? `The loaded model ${loadedModelName} was started without a matching mmproj sidecar, so pasted images will not be seen correctly. Reload a vision-ready model first.`
      : null;
  const debugApiUrl =
    model.processStatus?.api_url ??
    buildReachableApiUrl(settings);
  const modelTransition =
    model.loadProgress && !model.loadProgress.done
      ? model.loadProgress
      : model.processStatus?.model_load_progress && !model.processStatus.model_load_progress.done
      ? model.processStatus.model_load_progress
      : null;
  const modelTransitionActive =
    !!modelTransition ||
    model.isLoading ||
    ["Starting", "Stopping"].includes(model.processStatus?.state ?? "Idle") ||
    ["Loading", "Swapping", "Unloading"].includes(
      model.processStatus?.model_load_state ?? "Idle"
    );
  const apiStartupError =
    model.processStatus?.api_state === "Error" && !modelTransitionActive
      ? model.processStatus.api_error
      : null;
  const apiState = model.processStatus?.api_state ?? "Idle";
  const apiReachable = model.processStatus?.api_reachable ?? false;
  const apiStopping = model.apiAction === "stopping" || apiState === "Stopping";
  const apiStarting = model.apiAction === "starting" || apiState === "Starting";
  const apiRunning = (apiState === "Running" && apiReachable) || (apiState === "Running" && !apiStopping);
  const apiActive = apiRunning || apiStarting || apiStopping || apiReachable;
  const apiBusy = apiStarting || apiStopping;
  const apiPortOwner = model.processStatus?.api_port_owner ?? null;
  const configuredApiPort = settings?.server_port ?? 8800;

  const openModelPicker = useCallback((trigger: HTMLElement | null) => {
    modelPickerReturnFocus.current = trigger;
    setModelPickerOpen(true);
  }, []);

  const requestModelLoad = useCallback((entry: ModelInfo, returnFocus: HTMLElement | null) => {
    const mode: LoadDialogMode =
      entry.filename === loadedModelName ? "reload" : loadedModelName ? "swap" : "load";
    setModelPickerOpen(false);
    setModelLoadRequest({ model: entry, mode, returnFocus });
  }, [loadedModelName]);

  const openBenchmarksForModel = useCallback((entry: ModelInfo | null) => {
    setBenchmarkFocus((current) => ({
      modelName: entry?.filename ?? null,
      request: current.request + 1,
    }));
    setActiveTab("benchmark");
  }, []);

  useEffect(() => {
    let cancelled = false;
    api
      .getSettings()
      .then((s) => { if (!cancelled) setSettings(s); })
      .catch(() => { if (!cancelled) setSettings(null); });
    return () => { cancelled = true; };
  }, []);

  useEffect(() => {
    if (apiReachable) {
      setApiRecoveryMessage(null);
    }
  }, [apiReachable]);

  const handleNewSession = async () => {
    const name = nextAutomaticChatName(session.sessions);
    await session.createSession(name);
  };

  const handleExportSession = useCallback(async (sessionInfo: (typeof session.sessions)[number]) => {
    try {
      const messages = await api.getSessionMessages(sessionInfo.id);
      downloadConversation(
        safeConversationFilename(sessionInfo.name),
        conversationMarkdown(sessionInfo, messages),
      );
    } catch (error) {
      console.error("Failed to export conversation", error);
    }
  }, []);

  // Auto-create a session when a model becomes loaded and no sessions exist yet.
  useEffect(() => {
    if (hasModel && session.ready && session.sessions.length === 0 && !session.activeId && !session.isCreating) {
      session.createSession(nextAutomaticChatName(session.sessions));
    }
  }, [hasModel, session.ready, session.sessions.length, session.activeId]); // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <div className="flex h-screen overflow-hidden" style={{ background: "var(--bg)", color: "var(--text-0)" }}>
      <AppContextMenu
        activeTab={activeTab}
        onNavigate={setActiveTab}
        onCreateChat={async () => {
          await handleNewSession();
          setActiveTab("chat");
        }}
      />
      <CommandPalette
        sessions={session.sessions}
        onCreateChat={() => { void handleNewSession(); setActiveTab("chat"); }}
        onSelectSession={session.setActiveId}
        onNavigate={setActiveTab}
        onChooseModel={() => openModelPicker(null)}
      />
      <AppSidebar
        activeTab={activeTab}
        sessions={session.sessions}
        activeSessionId={session.activeId}
        modelName={loadedModelName}
        apiState={apiState}
        sessionReady={session.ready}
        sessionError={session.error}
        creatingSession={session.isCreating}
        onNavigate={setActiveTab}
        onSelectSession={session.setActiveId}
        onCreateSession={handleNewSession}
        onDeleteSession={session.deleteSession}
        onRenameSession={session.renameSession}
        onSetSessionPinned={session.setSessionPinned}
        onExportSession={(sessionInfo) => { void handleExportSession(sessionInfo); }}
        onSearchSessions={session.searchSessions}
      />

      <div className="flex min-w-0 min-h-0 flex-1 flex-col overflow-hidden">
        <header className="ib-page-header">
          <div className="min-w-0">
            <div className="truncate text-sm font-semibold text-[var(--text-0)]">{TAB_LABELS[activeTab]}</div>
            <div className="truncate text-[11px] text-[var(--text-2)]">{TAB_DESCRIPTIONS[activeTab]}</div>
          </div>

          <div className="ml-auto flex min-w-0 items-center gap-1.5">
            {chat.generationSessionId && (
              <button
                type="button"
                onClick={() => {
                  session.setActiveId(chat.generationSessionId);
                  setActiveTab("chat");
                }}
                className="mr-1 hidden items-center gap-2 rounded-lg px-2.5 py-1.5 text-xs text-emerald-300 hover:bg-white/5 sm:flex"
              >
                <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-emerald-400" />
                Generating
              </button>
            )}

            {activeTab !== "chat" && (
              <button
                type="button"
                onClick={(event) => openModelPicker(event.currentTarget)}
                aria-label={loadedModelName ? `Change model. Running file ${loadedModelName}` : "Choose a model"}
                aria-haspopup="dialog"
                aria-expanded={modelPickerOpen}
                aria-controls="rich-model-picker"
                className="hidden max-w-[280px] items-center gap-2 rounded-lg px-2 py-1 text-xs text-[var(--text-1)] hover:bg-white/5 lg:flex"
                title={loadedModelName ?? "Choose a model"}
              >
                {loadedModelEntry ? (
                  <ModelArtwork model={loadedModelEntry} size="xs" />
                ) : (
                  <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${loadedModelName ? "bg-emerald-400" : "bg-[var(--text-3)]"}`} />
                )}
                <span className="truncate">{loadedModelName?.replace(/\.gguf$/i, "") ?? "Choose a model"}</span>
              </button>
            )}

            <NotificationCenter
              preferredBackend={settings?.backend_preference}
              onRuntimeUpdateChange={setRuntimeUpdate}
              onOpenSettings={() => {
                setRuntimeSettingsFocusRequest((request) => request + 1);
                setActiveTab("settings");
              }}
            />

            {activeTab !== "debug" && (
              <Button
                size="sm"
                variant={apiActive ? "secondary" : "primary"}
                onClick={() => model.setApiServerRunning(!apiActive)}
                disabled={apiBusy}
                icon={
                  apiBusy ? (
                    <LoaderCircle size={14} className="animate-spin" />
                  ) : apiActive ? (
                    <Square size={13} />
                  ) : (
                    <Play size={14} />
                  )
                }
              >
                {apiStopping ? "Stopping" : apiStarting ? "Starting" : apiActive ? "Stop API" : apiState === "Error" ? "Retry API" : "Start API"}
              </Button>
            )}
          </div>
        </header>

      {apiStartupError && (
        <div
          className="shrink-0 border-b px-4 py-3"
          style={{
            borderColor: "rgba(248, 113, 113, 0.24)",
            background: "rgba(127, 29, 29, 0.28)",
            color: "#fecaca",
          }}
        >
          <p className="text-sm font-semibold">API server issue</p>
          <p className="mt-1 text-sm" style={{ color: "#fca5a5" }}>
            {apiStartupError}
          </p>
          <p className="mt-1 text-xs" style={{ color: "#fda4af" }}>
            The desktop UI still talks to InferenceBridge directly. This only affects external API clients that expect the public endpoint at `{debugApiUrl}`.
          </p>
          {apiPortOwner && !apiReachable && (
            <p className="mt-2 text-xs" style={{ color: "#fecaca" }}>
              Port owner: {apiPortOwner.name ?? "Unknown process"} (PID {apiPortOwner.pid})
            </p>
          )}
          {apiRecoveryMessage && (
            <p className="mt-2 text-xs" style={{ color: "#fde68a" }}>
              {apiRecoveryMessage}
            </p>
          )}
          <div className="mt-3 flex items-center gap-2">
            <button
              onClick={() => model.setApiServerRunning(true)}
              className="rounded-lg px-3 py-1.5 text-xs font-medium transition"
              style={{
                background: "#f4f4f4",
                color: "#171717",
                border: "none",
                cursor: "pointer",
              }}
            >
              Retry API
            </button>
            <button
              onClick={() => setActiveTab("settings")}
              className="rounded px-3 py-1.5 text-xs font-medium transition"
              style={{
                background: "rgba(255,255,255,0.06)",
                color: "#fecaca",
                border: "1px solid rgba(248, 113, 113, 0.24)",
                cursor: "pointer",
              }}
            >
              Server Settings
            </button>
            {apiPortOwner && (apiPortOwner.killable || apiPortOwner.kind === "ghost") && (
              <button
                onClick={async () => {
                  setApiRecoveryBusy(true);
                  setApiRecoveryMessage(null);
                  try {
                    const message = await api.recoverApiPort(
                      apiPortOwner.pid,
                      configuredApiPort,
                      apiPortOwner.kind,
                    );
                    setApiRecoveryMessage(message);
                    await model.refresh();
                    await model.setApiServerRunning(true);
                  } catch (error) {
                    setApiRecoveryMessage(String(error));
                    await model.refresh();
                  } finally {
                    setApiRecoveryBusy(false);
                  }
                }}
                disabled={apiRecoveryBusy}
                className="rounded px-3 py-1.5 text-xs font-medium transition"
                style={{
                  background: "rgba(251,191,36,0.14)",
                  color: "#fde68a",
                  border: "1px solid rgba(251,191,36,0.24)",
                  cursor: apiRecoveryBusy ? "wait" : "pointer",
                  opacity: apiRecoveryBusy ? 0.7 : 1,
                }}
              >
                {apiRecoveryBusy
                  ? "Checking..."
                  : apiPortOwner.kind === "ghost"
                    ? `Show recovery steps (${apiPortOwner.pid})`
                    : `Kill ${apiPortOwner.kind === "llama-server" ? "llama-server" : "stale app"} (${apiPortOwner.pid})`}
              </button>
            )}
          </div>
        </div>
      )}

        <main className="flex min-h-0 flex-1 overflow-hidden">
        <div className="min-h-0 flex-1 overflow-hidden">
          <div className={`h-full min-h-0 overflow-hidden ${activeTab === "chat" ? "block" : "hidden"}`}>
            <ErrorBoundary label="Chat">
            <Suspense fallback={<WorkspaceFallback />}>
              <ChatPanel
              messages={chat.messages}
              isStreaming={chat.isStreaming}
              streamingText={chat.streamingText}
              streamingReasoning={chat.streamingReasoning}
              retryStatus={chat.retryStatus}
              streamingStartedAt={chat.startedAt}
              generationSessionId={chat.generationSessionId}
              tokensPerSecond={chat.tokensPerSecond}
              processStatus={model.processStatus}
              error={chat.error}
              hasModel={hasModel}
              lastUsedModel={model.lastUsedModel}
              modelIsLoading={model.isLoading}
              modelLoadError={model.error}
              hasSession={!!session.activeId}
              sessionId={session.activeId}
              loadedModel={loadedModelName}
              loadedModelInfo={loadedModelEntry}
              modelPickerOpen={modelPickerOpen}
              loadedModelVisionConfigured={loadedModelVisionConfigured}
              loadedModelSupportsVision={loadedModelSupportsVision}
              loadedModelVisionStatusText={loadedModelVisionStatusText}
              onSend={chat.sendMessage}
              onSendForSession={chat.sendMessageForSession}
              onStop={chat.stopGeneration}
              onRecoverStalledGeneration={loadedModelEntry ? () => {
                void chat.stopGeneration().catch(() => undefined).finally(() => {
                  setModelLoadRequest({ model: loadedModelEntry, mode: "reload", returnFocus: null, safeMode: true });
                });
              } : undefined}
              onOpenGeneratingChat={() => {
                if (chat.generationSessionId) session.setActiveId(chat.generationSessionId);
              }}
              onRetryMessage={chat.retryFromMessage}
              onEditAndResend={chat.editAndResend}
              onDeleteMessage={chat.deleteMessage}
              canCreateSession={session.ready}
              creatingSession={session.isCreating}
              onCreateSession={() => { void handleNewSession(); }}
              onOpenModelPicker={openModelPicker}
              onLoadLastUsedModel={() => { void model.loadLastUsedModel(); }}
              onOpenToolAudit={() => setActiveTab("tools")}
              isActive={activeTab === "chat"}
              onReasoningModeChange={(enabled) => model.setReasoningMode(enabled ? "on" : "off")}
              onConfigureVision={(trigger) => {
                if (loadedModelEntry) requestModelLoad(loadedModelEntry, trigger);
              }}
              onOpenImageSettings={() => {
                setActiveTab("settings");
                window.dispatchEvent(new Event("ib-open-image-settings"));
              }}
              />
            </Suspense>
            </ErrorBoundary>
          </div>

          <div className={`h-full min-h-0 overflow-hidden ${activeTab === "browse" ? "block" : "hidden"}`}>
            <ErrorBoundary label="Model browser">
            {activeTab === "browse" && (
              <Suspense fallback={<WorkspaceFallback />}>
                <ModelBrowser
                  models={model.models}
                  onRefresh={model.scanModels}
                  onOpenModels={() => setActiveTab("models")}
                />
              </Suspense>
            )}
            </ErrorBoundary>
          </div>

          <div className={`h-full min-h-0 overflow-hidden ${activeTab === "benchmark" ? "block" : "hidden"}`}>
            <ErrorBoundary label="Benchmarks">
            <RetainedWorkspace active={activeTab === "benchmark"}>
              <Suspense fallback={<WorkspaceFallback />}>
                <BenchmarkPanel
                  models={model.models}
                  processStatus={model.processStatus}
                  focusModel={benchmarkFocus.modelName}
                  focusRequest={benchmarkFocus.request}
                />
              </Suspense>
            </RetainedWorkspace>
            </ErrorBoundary>
          </div>

          <div className={`h-full min-h-0 overflow-hidden ${activeTab === "models" ? "block" : "hidden"}`}>
            <ErrorBoundary label="Models">
            <div className="box-border h-full min-h-0">
              {activeTab === "models" && (
                <Suspense fallback={<WorkspaceFallback />}>
                  <ModelSelector
                    models={model.models}
                    loadedModel={model.processStatus?.model ?? null}
                    previousModel={model.processStatus?.previous_model ?? null}
                    processStatus={model.processStatus}
                    settings={settings}
                    error={model.error}
                    isLoading={model.isLoading}
                    loadProgress={model.loadProgress}
                    onUnload={model.unloadModel}
                    onSwap={model.swapModel}
                    onScan={model.scanModels}
                    onOpenSettings={() => setActiveTab("settings")}
                    onConfigureLoad={requestModelLoad}
                  />
                </Suspense>
              )}
            </div>
            </ErrorBoundary>
          </div>

          <div className={`h-full min-h-0 overflow-hidden ${activeTab === "context" ? "block" : "hidden"}`}>
            <ErrorBoundary label="Context">
            {activeTab === "context" && (
              <Suspense fallback={<WorkspaceFallback />}>
                <ContextWorkspace
                  contextStatus={context}
                  processStatus={model.processStatus}
                  gpuStats={gpuStats}
                  model={loadedModelEntry}
                  onConfigureModel={(trigger) => {
                    if (loadedModelEntry) requestModelLoad(loadedModelEntry, trigger);
                  }}
                  onOpenBenchmarks={() => openBenchmarksForModel(loadedModelEntry)}
                  onStopGeneration={() => api.stopGeneration()}
                />
              </Suspense>
            )}
            </ErrorBoundary>
          </div>

          <div className={`h-full min-h-0 overflow-hidden ${activeTab === "logs" ? "block" : "hidden"}`}>
            <ErrorBoundary label="Logs">
            {activeTab === "logs" && (
              <LogsWorkspace
                snapshot={model.processStatus?.live_stream ?? null}
                snapshots={model.processStatus?.live_streams ?? []}
              />
            )}
            </ErrorBoundary>
          </div>

          <div className={`h-full min-h-0 overflow-hidden ${activeTab === "tools" ? "block" : "hidden"}`}>
            <ErrorBoundary label="Tools">
            {activeTab === "tools" && (
              <Suspense fallback={<WorkspaceFallback />}>
                <ToolAuditPanel />
              </Suspense>
            )}
            </ErrorBoundary>
          </div>

          <div className={`h-full min-h-0 overflow-hidden ${activeTab === "images" ? "block" : "hidden"}`}>
            <ErrorBoundary label="Images">
            {activeTab === "images" && (
              <Suspense fallback={<WorkspaceFallback />}>
                <ImageJobsPanel
                  hasChatModel={hasModel}
                  onOpenSettings={() => {
                    setActiveTab("settings");
                    window.dispatchEvent(new Event("ib-open-image-settings"));
                  }}
                  onOpenChat={(sessionId) => {
                    session.setActiveId(sessionId);
                    setActiveTab("chat");
                  }}
                />
              </Suspense>
            )}
            </ErrorBoundary>
          </div>

          <div className={`h-full min-h-0 overflow-hidden ${activeTab === "debug" ? "block" : "hidden"}`}>
            <ErrorBoundary label="Debug">
            {activeTab === "debug" && (
              <Suspense fallback={<WorkspaceFallback />}>
                <DebugInspector
                  apiUrl={debugApiUrl}
                  processStatus={model.processStatus}
                  loadProgress={model.loadProgress}
                  models={model.models}
                  onSetApiServerRunning={model.setApiServerRunning}
                  apiAction={model.apiAction}
                  onOpenSettings={() => setActiveTab("settings")}
                  modelPickerOpen={modelPickerOpen}
                  onOpenModelPicker={openModelPicker}
                />
              </Suspense>
            )}
            </ErrorBoundary>
          </div>

          <div className={`h-full min-h-0 overflow-hidden ${activeTab === "settings" ? "block" : "hidden"}`}>
            <ErrorBoundary label="Settings">
            {activeTab === "settings" && (
              <Suspense fallback={<WorkspaceFallback />}>
                <SettingsPanel
                  onSaved={setSettings}
                  processStatus={model.processStatus}
                  loadProgress={model.loadProgress}
                  apiAction={model.apiAction}
                  onSetApiServerRunning={model.setApiServerRunning}
                  runtimeFocusRequest={runtimeSettingsFocusRequest}
                />
              </Suspense>
            )}
            </ErrorBoundary>
          </div>
        </div>
        </main>

        <StatusBar
          processStatus={model.processStatus}
          contextStatus={context}
          settings={settings}
          loadProgress={model.loadProgress}
          runtimeUpdate={runtimeUpdate}
          modelPickerOpen={modelPickerOpen}
          onOpenRuntimeSettings={() => {
            setRuntimeSettingsFocusRequest((request) => request + 1);
            setActiveTab("settings");
          }}
          onOpenModelPicker={openModelPicker}
          onUniversalStop={async () => {
            const result = await api.universalStop();
            try {
              await model.refresh();
            } catch {
              // The stop completed even if the immediate status refresh fails;
              // normal polling will reconcile the footer shortly afterwards.
            }
            return result.message;
          }}
        />
      </div>

      {modelPickerOpen && (
        <Suspense fallback={null}>
          <RichModelPicker
            open
            models={model.models}
            loadedModel={loadedModelName}
            processStatus={model.processStatus}
            isLoading={model.isLoading}
            loadProgress={model.loadProgress}
            error={model.error}
            lastUsedModel={model.lastUsedModel}
            returnFocus={modelPickerReturnFocus.current}
            switchingDisabledReason={chat.generationSessionId ? "Stop the current generation before switching models." : null}
            onClose={() => {
              setModelPickerOpen(false);
              window.requestAnimationFrame(() => modelPickerReturnFocus.current?.focus());
            }}
            onConfigureLoad={(entry) => requestModelLoad(entry, modelPickerReturnFocus.current)}
            onOpenLibrary={() => {
              setModelPickerOpen(false);
              setActiveTab("models");
            }}
            onScan={model.scanModels}
            onLoadLastUsedModel={() => {
              setModelPickerOpen(false);
              void model.loadLastUsedModel();
            }}
          />
        </Suspense>
      )}

      {modelLoadRequest && (
        <Suspense fallback={null}>
          <ModelLoadDialog
            key={`${modelLoadRequest.model.provider_type}:${modelLoadRequest.model.path || modelLoadRequest.model.filename}`}
            model={modelLoadRequest.model}
            mode={modelLoadRequest.mode}
            loadedModel={loadedModelName}
            processStatus={model.processStatus}
            settings={settings}
            isLoading={model.isLoading}
            safeMode={modelLoadRequest.safeMode}
            returnFocus={modelLoadRequest.returnFocus}
            onClose={() => setModelLoadRequest(null)}
            onOpenBenchmarks={() => {
              const entry = modelLoadRequest.model;
              setModelLoadRequest(null);
              openBenchmarksForModel(entry);
            }}
            onSubmit={(options) => {
              const request = modelLoadRequest;
              setModelLoadRequest(null);
              if (request.mode === "swap") model.swapModel(request.model.filename, options);
              else model.loadModel(request.model.filename, options);
            }}
          />
        </Suspense>
      )}
    </div>
  );
}

export default App;

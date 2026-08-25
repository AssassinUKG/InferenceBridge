import { useEffect, useMemo, useRef, useState } from "react";
import { listen } from "@tauri-apps/api/event";
import { open as openDialog } from "@tauri-apps/plugin-dialog";
import {
  AlertTriangle,
  Check,
  ChevronDown,
  FolderOpen,
  FolderPlus,
  ShieldCheck,
  Trash2,
  Wrench,
  X,
} from "lucide-react";
import type {
  DesktopToolMode,
  DesktopToolSettings,
  ToolApprovalRequest,
} from "../../lib/types";
import {
  getDesktopToolSettings,
  respondDesktopToolApproval,
  updateDesktopToolSettings,
} from "../../lib/tauri";
import {
  desktopToolActiveCount,
  desktopToolDisplaySettings,
  desktopToolFolderBoundaryReady,
} from "../../lib/desktopToolPolicy";

const MODE_OPTIONS: Array<{
  id: DesktopToolMode;
  label: string;
  detail: string;
}> = [
  { id: "off", label: "Off", detail: "No local tools" },
  { id: "read_only", label: "Read-only", detail: "Files, JSON and Git inspection" },
  { id: "developer", label: "Developer", detail: "Adds approved writes, network and terminal" },
  { id: "custom", label: "Custom", detail: "Choose tools individually" },
];

const CUSTOM_TOOLS: Array<{ key: keyof DesktopToolSettings; label: string; risk?: boolean }> = [
  { key: "read_file", label: "Read files" },
  { key: "list_directory", label: "List folders" },
  { key: "search_files", label: "Search files" },
  { key: "inspect_json", label: "Inspect JSON/OpenAPI" },
  { key: "git_tools", label: "Git status and diff" },
  { key: "fetch_url", label: "Fetch public URLs", risk: true },
  { key: "write_file", label: "Write with preview", risk: true },
  { key: "terminal", label: "Terminal with approval", risk: true },
];

function modeLabel(mode: DesktopToolMode) {
  return MODE_OPTIONS.find((option) => option.id === mode)?.label ?? "Tools";
}

function modeTone(settings: DesktopToolSettings | null) {
  if (!settings) return "text-[var(--text-2)]";
  if (settings.full_access_override) return "text-rose-300";
  if (settings.mode === "off") return "text-[var(--text-2)]";
  if (!settings.allow_outside_roots && settings.allowed_roots.length === 0) return "text-amber-300";
  return "text-emerald-300";
}

export function DesktopToolControls({
  sessionId,
  modelSupportsTools,
  busy,
}: {
  sessionId: string | null;
  modelSupportsTools: boolean;
  busy: boolean;
}) {
  const rootRef = useRef<HTMLDivElement>(null);
  const [open, setOpen] = useState(false);
  const [settings, setSettings] = useState<DesktopToolSettings | null>(null);
  const [draft, setDraft] = useState<DesktopToolSettings | null>(null);
  const [saving, setSaving] = useState(false);
  const [pickingFolder, setPickingFolder] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [approval, setApproval] = useState<ToolApprovalRequest | null>(null);

  useEffect(() => {
    let active = true;
    void getDesktopToolSettings().then(
      (value) => {
        if (!active) return;
        const displayValue = desktopToolDisplaySettings(value);
        setSettings(displayValue);
        setDraft(displayValue);
      },
      (reason) => active && setError(String(reason)),
    );
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (!open) return undefined;
    const onPointerDown = (event: PointerEvent) => {
      if (!rootRef.current?.contains(event.target as Node)) setOpen(false);
    };
    window.addEventListener("pointerdown", onPointerDown);
    return () => window.removeEventListener("pointerdown", onPointerDown);
  }, [open]);

  useEffect(() => {
    let mounted = true;
    let unlisten: (() => void) | undefined;
    void listen<ToolApprovalRequest>("tool-approval-requested", (event) => {
      if (!mounted || !sessionId || event.payload.session_id !== sessionId) return;
      setApproval(event.payload);
    }).then((cleanup) => {
      if (mounted) unlisten = cleanup;
      else cleanup();
    });
    return () => {
      mounted = false;
      unlisten?.();
    };
  }, [sessionId]);

  const changed = useMemo(
    () => JSON.stringify(settings) !== JSON.stringify(draft),
    [settings, draft],
  );

  const save = async (next: DesktopToolSettings) => {
    setSaving(true);
    setError(null);
    try {
      const saved = await updateDesktopToolSettings(next);
      const displayValue = desktopToolDisplaySettings(saved);
      setSettings(displayValue);
      setDraft(displayValue);
    } catch (reason) {
      setError(String(reason));
    } finally {
      setSaving(false);
    }
  };

  const chooseMode = (mode: DesktopToolMode) => {
    if (!draft) return;
    const next = { ...draft, mode };
    setDraft(next);
    void save(next);
  };

  const answerApproval = async (approved: boolean) => {
    if (!approval) return;
    const pending = approval;
    setApproval(null);
    try {
      await respondDesktopToolApproval(pending.request_id, approved);
    } catch (reason) {
      setError(String(reason));
    }
  };

  const chooseApprovedFolder = async (replaceIndex?: number) => {
    if (!draft || draft.full_access_override || pickingFolder) return;
    setPickingFolder(true);
    setError(null);
    try {
      const selected = await openDialog({
        directory: true,
        multiple: false,
        title: replaceIndex == null ? "Choose a project folder for IB tools" : "Replace approved project folder",
        defaultPath: replaceIndex == null
          ? draft.allowed_roots[0]
          : draft.allowed_roots[replaceIndex],
      });
      if (typeof selected !== "string" || !selected.trim()) return;
      const roots = [...draft.allowed_roots];
      if (replaceIndex == null) {
        const key = selected.replace(/\//g, "\\").toLowerCase();
        if (!roots.some((root) => root.replace(/\//g, "\\").toLowerCase() === key)) {
          roots.push(selected);
        }
      } else {
        roots[replaceIndex] = selected;
      }
      setDraft({ ...draft, allowed_roots: roots });
    } catch (reason) {
      setError(`Folder picker failed: ${String(reason)}`);
    } finally {
      setPickingFolder(false);
    }
  };

  const rootsReady = !!draft && desktopToolFolderBoundaryReady(draft);
  const activeCount = draft ? desktopToolActiveCount(draft) : 0;
  const currentProjectPath = settings?.allowed_roots[0] ?? null;
  const currentProjectName = currentProjectPath
    ? currentProjectPath.split(/[\\/]/).filter(Boolean).pop() ?? currentProjectPath
    : "No project folder";

  return (
    <>
      <div className="relative flex min-w-0 items-center" ref={rootRef}>
        <button
          type="button"
          onClick={() => setOpen((value) => !value)}
          aria-haspopup="dialog"
          aria-expanded={open}
          title="Configure chat tools"
          className={`flex h-8 items-center gap-1.5 rounded-lg px-2 text-[11px] transition hover:bg-white/5 ${modeTone(settings)}`}
        >
          <Wrench size={15} />
          <span className="hidden sm:inline">{settings ? settings.full_access_override ? "Full access" : modeLabel(settings.mode) : "Tools"}</span>
          {(settings?.mode !== "off" || settings?.full_access_override) && <span className="rounded bg-white/5 px-1 text-[9px]">{activeCount}</span>}
          <ChevronDown size={11} />
        </button>
        <button
          type="button"
          onClick={() => setOpen(true)}
          className={`ml-1 flex h-8 min-w-0 items-center gap-1.5 rounded-lg px-2 text-[10px] transition hover:bg-white/5 ${currentProjectPath ? "text-[var(--text-2)]" : "text-amber-300"}`}
          title={currentProjectPath ? `Current project: ${currentProjectPath}` : "No project folder is approved. Open Chat tools to choose one."}
          aria-label={currentProjectPath ? `Current project folder ${currentProjectPath}` : "Choose a project folder"}
        >
          <FolderOpen size={14} className="shrink-0" />
          <span className="hidden shrink-0 font-semibold sm:inline">Project</span>
          <span className="max-w-[120px] truncate sm:max-w-[180px] lg:hidden">{currentProjectName}</span>
          <span className="hidden max-w-[280px] truncate lg:inline">{currentProjectPath ?? currentProjectName}</span>
          {(settings?.allowed_roots.length ?? 0) > 1 && (
            <span className="shrink-0 rounded bg-white/5 px-1 text-[9px]">+{settings!.allowed_roots.length - 1}</span>
          )}
        </button>

        {open && draft && (
          <section
            role="dialog"
            aria-label="Chat tool permissions"
            className="absolute bottom-full left-0 z-50 mb-2 w-[min(560px,calc(100vw-28px))] overflow-hidden rounded-2xl border border-white/10 bg-[var(--surface-2)] shadow-2xl"
          >
            <header className="flex items-start justify-between gap-3 border-b border-white/[0.07] px-4 py-3">
              <div>
                <div className="flex items-center gap-2 text-sm font-semibold text-[var(--text-0)]">
                  <ShieldCheck size={16} className="text-emerald-300" />
                  Chat tools
                </div>
                <p className="mt-1 text-[11px] leading-4 text-[var(--text-2)]">
                  Tools only receive paths inside approved folders unless you explicitly allow outside access.
                </p>
              </div>
              <button type="button" onClick={() => setOpen(false)} className="rounded p-1 text-[var(--text-2)] hover:bg-white/5" aria-label="Close tools"><X size={15} /></button>
            </header>

            <div className="max-h-[min(620px,70vh)] overflow-y-auto p-4">
              {!modelSupportsTools && (
                <div className="mb-3 rounded-lg border border-amber-400/20 bg-amber-400/[0.06] px-3 py-2 text-[11px] leading-4 text-amber-100/90">
                  The loaded model does not advertise reliable tool calling. Settings are saved, but tools may not be offered to this model.
                </div>
              )}

              <div className="grid gap-2 sm:grid-cols-2">
                {MODE_OPTIONS.map((option) => (
                  <button
                    key={option.id}
                    type="button"
                    disabled={saving || busy}
                    onClick={() => chooseMode(option.id)}
                    className="rounded-xl px-3 py-2 text-left transition"
                    style={{
                      background: draft.mode === option.id ? "rgba(52,211,153,0.09)" : "var(--surface-1)",
                      border: draft.mode === option.id ? "1px solid rgba(52,211,153,0.30)" : "1px solid var(--border)",
                    }}
                  >
                    <span className="flex items-center justify-between text-xs font-semibold text-[var(--text-0)]">
                      {option.label}
                      {draft.mode === option.id && <Check size={13} className="text-emerald-300" />}
                    </span>
                    <span className="mt-1 block text-[10px] text-[var(--text-2)]">{option.detail}</span>
                  </button>
                ))}
              </div>

              <label className={`mt-4 flex cursor-pointer items-start justify-between gap-3 rounded-xl border px-3 py-3 ${draft.full_access_override ? "border-rose-400/35 bg-rose-400/[0.08]" : "border-rose-400/15 bg-rose-400/[0.03]"}`}>
                <span>
                  <span className="block text-[11px] font-semibold text-rose-100">Autonomous full-access override</span>
                  <span className="mt-0.5 block text-[10px] leading-4 text-rose-100/65">
                    Enables every built-in tool, all folder paths, file writes, URL fetches and terminal commands without asking per call. This can change or expose anything your Windows account can access.
                  </span>
                </span>
                <input
                  type="checkbox"
                  checked={draft.full_access_override}
                  onChange={(event) => setDraft({ ...draft, full_access_override: event.target.checked })}
                  className="mt-1 accent-rose-300"
                />
              </label>

              <div className={`mt-4 rounded-xl border border-white/[0.07] bg-black/10 p-3 ${draft.full_access_override ? "opacity-55" : ""}`}>
                <div className="flex items-center justify-between gap-3">
                  <div>
                    <div className="text-xs font-semibold text-[var(--text-0)]">Approved folders</div>
                    <div className="mt-0.5 text-[10px] text-[var(--text-2)]">Filesystem, Git and terminal tools stay inside these roots.</div>
                  </div>
                  <button
                    type="button"
                    onClick={() => void chooseApprovedFolder()}
                    disabled={draft.full_access_override || pickingFolder}
                    className="flex items-center gap-1 rounded-lg border border-white/10 px-2 py-1 text-[10px] text-[var(--text-1)] hover:bg-white/5"
                  >
                    <FolderPlus size={12} /> {pickingFolder ? "Opening…" : "Browse"}
                  </button>
                </div>
                <div className="mt-2 space-y-2">
                  {draft.allowed_roots.length === 0 && (
                    <div className="rounded-lg border border-amber-400/15 bg-amber-400/[0.05] px-2.5 py-2 text-[10px] text-amber-100/80">
                      No folder is approved. Local file tools will not be offered.
                    </div>
                  )}
                  {draft.allowed_roots.map((path, index) => (
                    <div key={index} className="flex gap-2">
                      <input
                        value={path}
                        disabled={draft.full_access_override}
                        onChange={(event) => {
                          const roots = [...draft.allowed_roots];
                          roots[index] = event.target.value;
                          setDraft({ ...draft, allowed_roots: roots });
                        }}
                        placeholder="C:\\Users\\you\\Documents\\Project"
                        className="ib-field h-8 min-w-0 flex-1 px-2 text-[11px]"
                      />
                      <button
                        type="button"
                        disabled={draft.full_access_override || pickingFolder}
                        onClick={() => void chooseApprovedFolder(index)}
                        className="flex h-8 w-8 items-center justify-center rounded-lg border border-white/10 text-[var(--text-1)] hover:bg-white/5 disabled:opacity-40"
                        aria-label={`Browse to replace approved folder ${path || index + 1}`}
                        title="Choose folder in Windows Explorer"
                      >
                        <FolderOpen size={13} />
                      </button>
                      <button
                        type="button"
                        disabled={draft.full_access_override}
                        onClick={() => setDraft({ ...draft, allowed_roots: draft.allowed_roots.filter((_, item) => item !== index) })}
                        className="flex h-8 w-8 items-center justify-center rounded-lg border border-red-400/15 text-red-300 hover:bg-red-400/5"
                        aria-label="Remove approved folder"
                      >
                        <Trash2 size={13} />
                      </button>
                    </div>
                  ))}
                </div>

                <label className="mt-3 flex cursor-pointer items-start justify-between gap-3 rounded-lg border border-amber-400/15 bg-amber-400/[0.04] px-3 py-2">
                  <span>
                    <span className="block text-[11px] font-semibold text-amber-100">Allow paths outside approved folders</span>
                    <span className="mt-0.5 block text-[10px] leading-4 text-amber-100/65">Sensitive credential and environment files remain blocked. Writes and terminal commands still ask first.</span>
                  </span>
                  <input
                    type="checkbox"
                    checked={draft.allow_outside_roots}
                    disabled={draft.full_access_override}
                    onChange={(event) => setDraft({ ...draft, allow_outside_roots: event.target.checked })}
                    className="mt-1 accent-amber-300"
                  />
                </label>
              </div>

              {draft.mode === "custom" && (
                <div className="mt-4">
                  <div className="mb-2 text-[10px] font-semibold uppercase tracking-[0.14em] text-[var(--text-3)]">Custom tools</div>
                  <div className="grid gap-2 sm:grid-cols-2">
                    {CUSTOM_TOOLS.map(({ key, label, risk }) => (
                      <label key={String(key)} className="flex cursor-pointer items-center justify-between gap-2 rounded-lg border border-white/[0.07] bg-black/10 px-3 py-2">
                        <span className={`text-[11px] ${risk ? "text-amber-100" : "text-[var(--text-1)]"}`}>{label}</span>
                        <input
                          type="checkbox"
                          checked={draft[key] === true}
                          onChange={(event) => setDraft({ ...draft, [key]: event.target.checked })}
                          className="accent-emerald-300"
                        />
                      </label>
                    ))}
                  </div>
                </div>
              )}

              <div className="mt-4 grid gap-2 sm:grid-cols-3">
                <label className="text-[10px] text-[var(--text-2)]">Maximum calls
                  <input type="number" min={1} max={16} value={draft.max_tool_calls} onChange={(event) => setDraft({ ...draft, max_tool_calls: Number(event.target.value) })} className="ib-field mt-1 h-8 w-full px-2 text-[11px]" />
                </label>
                <label className="text-[10px] text-[var(--text-2)]">Approval timeout
                  <input type="number" min={5} max={300} value={draft.timeout_seconds} onChange={(event) => setDraft({ ...draft, timeout_seconds: Number(event.target.value) })} className="ib-field mt-1 h-8 w-full px-2 text-[11px]" />
                </label>
                <label className="text-[10px] text-[var(--text-2)]">File limit (MB)
                  <input type="number" min={0.01} max={8} step={0.25} value={(draft.max_file_bytes / 1048576).toFixed(2)} onChange={(event) => setDraft({ ...draft, max_file_bytes: Math.max(4096, Math.round(Number(event.target.value) * 1048576)) })} className="ib-field mt-1 h-8 w-full px-2 text-[11px]" />
                </label>
              </div>

              <div className="mt-4 rounded-lg border border-white/[0.07] px-3 py-2 text-[10px] leading-4 text-[var(--text-2)]">
                MCP server connections are reserved in this policy and will use the same folder, approval, audit, and timeout rules. No MCP server is started merely by enabling chat tools.
              </div>

              {error && <div className="mt-3 rounded-lg border border-red-400/20 bg-red-400/[0.06] px-3 py-2 text-[11px] text-red-200">{error}</div>}

              <footer className="mt-4 flex items-center justify-between gap-3">
                <span className={`text-[10px] ${rootsReady || draft.mode === "off" ? "text-[var(--text-3)]" : "text-amber-300"}`}>
                  {draft.full_access_override ? "Full access is enabled — per-call approval is bypassed" : draft.mode === "off" ? "Tool execution is disabled" : rootsReady ? "Folder boundary ready" : "Add a folder before using local tools"}
                </span>
                <button
                  type="button"
                  disabled={!changed || saving || busy}
                  onClick={() => void save(draft)}
                  className="rounded-lg bg-white px-3 py-1.5 text-[11px] font-semibold text-black disabled:opacity-40"
                >
                  {saving ? "Saving…" : "Save tool settings"}
                </button>
              </footer>
            </div>
          </section>
        )}
      </div>

      {approval && (
        <div className="fixed inset-0 z-[180] flex items-center justify-center bg-black/65 p-4 backdrop-blur-sm" role="dialog" aria-modal="true" aria-label="Approve tool request">
          <section className="w-full max-w-2xl overflow-hidden rounded-2xl border border-amber-300/20 bg-[var(--surface-2)] shadow-2xl">
            <header className="flex items-start gap-3 border-b border-white/[0.07] px-4 py-3">
              <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-amber-300/10 text-amber-200"><AlertTriangle size={18} /></span>
              <div className="min-w-0 flex-1">
                <div className="text-sm font-semibold text-[var(--text-0)]">Approve {approval.tool_name}</div>
                <div className="mt-1 text-[11px] leading-4 text-[var(--text-2)]">{approval.summary}</div>
              </div>
            </header>
            <div className="max-h-[60vh] overflow-y-auto p-4">
              {approval.preview && <pre className="max-h-80 overflow-auto whitespace-pre-wrap break-words rounded-xl border border-white/[0.07] bg-black/20 p-3 text-[11px] leading-5 text-[var(--text-1)]">{approval.preview}</pre>}
              {!approval.preview && <pre className="max-h-64 overflow-auto whitespace-pre-wrap break-words rounded-xl border border-white/[0.07] bg-black/20 p-3 text-[11px] leading-5 text-[var(--text-1)]">{JSON.stringify(approval.arguments, null, 2)}</pre>}
              <p className="mt-3 text-[10px] text-amber-100/70">Approval applies to this call only.</p>
            </div>
            <footer className="flex justify-end gap-2 border-t border-white/[0.07] px-4 py-3">
              <button type="button" onClick={() => void answerApproval(false)} className="rounded-lg border border-white/10 px-4 py-2 text-xs text-[var(--text-1)] hover:bg-white/5">Deny</button>
              <button type="button" onClick={() => void answerApproval(true)} className="rounded-lg bg-amber-200 px-4 py-2 text-xs font-semibold text-black hover:bg-amber-100">Approve once</button>
            </footer>
          </section>
        </div>
      )}
    </>
  );
}

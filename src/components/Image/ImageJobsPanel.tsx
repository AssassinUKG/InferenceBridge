import { useCallback, useEffect, useMemo, useState } from "react";
import { listen } from "@tauri-apps/api/event";
import {
  AlertTriangle,
  CheckCircle2,
  Clock3,
  Copy,
  FolderOpen,
  Image as ImageIcon,
  LoaderCircle,
  MessageSquare,
  RefreshCw,
  Square,
  XCircle,
} from "lucide-react";
import type {
  ImageGenerationCapabilityStatus,
  ImageJobEvent,
  ImageJobRecord,
  ImageQueueSnapshot,
} from "../../lib/types";
import {
  cancelImageJob,
  getImageGenerationStatus,
  getImageJobs,
  showInFolder,
} from "../../lib/tauri";
import { Button } from "../ui/Controls";

interface Props {
  hasChatModel: boolean;
  onOpenSettings: () => void;
  onOpenChat: (sessionId: string) => void;
}

type HistoryFilter = "all" | "completed" | "failed" | "cancelled";

export function ImageJobsPanel({
  hasChatModel,
  onOpenSettings,
  onOpenChat,
}: Props) {
  const [capability, setCapability] =
    useState<ImageGenerationCapabilityStatus | null>(null);
  const [snapshot, setSnapshot] = useState<ImageQueueSnapshot | null>(null);
  const [historyFilter, setHistoryFilter] = useState<HistoryFilter>("all");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [cancelling, setCancelling] = useState<Set<string>>(new Set());
  const [, setClock] = useState(Date.now());

  const refresh = useCallback(async () => {
    setLoading(true);
    try {
      const [nextCapability, nextSnapshot] = await Promise.all([
        getImageGenerationStatus(),
        getImageJobs(),
      ]);
      setCapability(nextCapability);
      setSnapshot((current) =>
        current && current.revision > nextSnapshot.revision
          ? current
          : nextSnapshot,
      );
      setError(null);
    } catch (refreshError) {
      setError(String(refreshError));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refresh();
    let mounted = true;
    let unlisten: (() => void) | undefined;
    void listen<ImageJobEvent>("image-jobs-updated", (event) => {
      if (!mounted) return;
      setSnapshot((current) =>
        current && current.revision > event.payload.revision
          ? current
          : event.payload.snapshot,
      );
      setError(null);
      if (event.payload.job?.done) {
        setCancelling((current) => {
          if (!current.has(event.payload.job!.id)) return current;
          const next = new Set(current);
          next.delete(event.payload.job!.id);
          return next;
        });
      }
    }).then((stop) => {
      if (mounted) unlisten = stop;
      else stop();
    });
    const settingsUpdated = () => {
      void refresh();
    };
    window.addEventListener("ib-image-settings-updated", settingsUpdated);
    return () => {
      mounted = false;
      unlisten?.();
      window.removeEventListener("ib-image-settings-updated", settingsUpdated);
    };
  }, [refresh]);

  useEffect(() => {
    if (!snapshot?.active_job) return undefined;
    const timer = window.setInterval(() => setClock(Date.now()), 1_000);
    return () => window.clearInterval(timer);
  }, [snapshot?.active_job?.id]);

  const availableNow =
    !!capability?.ready &&
    !snapshot?.blocked_reason &&
    (!hasChatModel || capability.automatic_model_swap_enabled);
  const recentJobs = useMemo(
    () =>
      (snapshot?.recent_jobs ?? []).filter(
        (job) => historyFilter === "all" || job.status === historyFilter,
      ),
    [historyFilter, snapshot?.recent_jobs],
  );

  const cancel = async (jobId: string) => {
    setCancelling((current) => new Set(current).add(jobId));
    try {
      await cancelImageJob(jobId);
      setError(null);
    } catch (cancelError) {
      setError(String(cancelError));
      setCancelling((current) => {
        const next = new Set(current);
        next.delete(jobId);
        return next;
      });
    }
  };

  return (
    <div className="ib-scroll-region h-full min-h-0 overflow-y-auto bg-[var(--bg)]">
      <div className="mx-auto w-full max-w-[1180px] px-5 py-6 sm:px-8">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <div className="flex items-center gap-2">
              <ImageIcon size={19} className="text-violet-300" />
              <h1 className="text-lg font-semibold text-[var(--text-0)]">
                Image jobs
              </h1>
            </div>
            <p className="mt-1 max-w-2xl text-sm leading-6 text-[var(--text-2)]">
              One shared queue for Chat, direct generation, Mauler, and every API
              client. Queue positions and job state come from the same runtime.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <Button
              size="sm"
              icon={<RefreshCw size={13} className={loading ? "animate-spin" : ""} />}
              onClick={() => void refresh()}
              disabled={loading}
            >
              Refresh
            </Button>
            <Button size="sm" variant="ghost" onClick={onOpenSettings}>
              Image settings
            </Button>
          </div>
        </div>

        {error && (
          <div className="mt-5 rounded-xl border border-rose-400/20 bg-rose-950/20 px-4 py-3 text-sm text-rose-200">
            {error}
          </div>
        )}

        <div className="mt-6 grid gap-3 sm:grid-cols-2 xl:grid-cols-5">
          <SummaryMetric
            label="Engine"
            value={
              capability?.ready
                ? availableNow
                  ? "Available"
                  : "Standby"
                : "Not ready"
            }
            tone={availableNow ? "success" : capability?.ready ? "warning" : "muted"}
          />
          <SummaryMetric
            label="Active"
            value={snapshot?.active_job ? "1 rendering" : "Idle"}
            tone={snapshot?.active_job ? "active" : "muted"}
          />
          <SummaryMetric
            label="Waiting"
            value={String(snapshot?.queued_jobs.length ?? 0)}
          />
          <SummaryMetric
            label="Queue capacity"
            value={String(snapshot?.capacity ?? (capability ? 4 : 0))}
          />
          <SummaryMetric
            label="Recent"
            value={String(snapshot?.recent_jobs.length ?? 0)}
          />
        </div>

        {!capability?.ready && !loading && (
          <Notice
            tone="warning"
            title="Image engine is not ready"
            message={
              capability?.reasons.join(" · ") ||
              "Enable and configure Qwen image generation in Settings."
            }
          />
        )}
        {capability?.ready &&
          hasChatModel &&
          !capability.automatic_model_swap_enabled && (
            <Notice
              tone="warning"
              title="Automatic model swapping is safety-locked"
              message="Unload the chat model to generate directly, or run the swap certification from Image settings."
            />
          )}
        {snapshot?.blocked_reason && (
          <Notice
            tone="error"
            title="Image queue is blocked"
            message={`${snapshot.blocked_reason}. Load a chat model successfully to clear the restoration fault.`}
          />
        )}

        <section className="mt-7">
          <SectionTitle
            title="Active job"
            detail={
              snapshot?.active_job
                ? "Live stage, progress, timing, and ownership"
                : "The GPU image worker is idle"
            }
          />
          {snapshot?.active_job ? (
            <div className="mt-3">
              <ImageJobCard
                job={snapshot.active_job}
                active
                cancelling={cancelling.has(snapshot.active_job.id)}
                onCancel={cancel}
                onOpenChat={onOpenChat}
              />
            </div>
          ) : (
            <EmptyState text="No image is rendering right now." />
          )}
        </section>

        <section className="mt-7">
          <SectionTitle
            title="Waiting queue"
            detail={`${snapshot?.queued_jobs.length ?? 0}/${snapshot?.capacity ?? 0} waiting · strict FIFO`}
          />
          {snapshot?.queued_jobs.length ? (
            <div className="mt-3 space-y-2.5">
              {snapshot.queued_jobs.map((job) => (
                <ImageJobCard
                  key={job.id}
                  job={job}
                  cancelling={cancelling.has(job.id)}
                  onCancel={cancel}
                  onOpenChat={onOpenChat}
                />
              ))}
            </div>
          ) : (
            <EmptyState text="No image jobs are waiting." />
          )}
        </section>

        <section className="mt-7 pb-8">
          <div className="flex flex-wrap items-end justify-between gap-3">
            <SectionTitle
              title="Recent history"
              detail="Completed, failed, cancelled, and restart-recovered jobs"
            />
            <label className="flex items-center gap-2 text-xs text-[var(--text-2)]">
              Show
              <select
                value={historyFilter}
                onChange={(event) =>
                  setHistoryFilter(event.target.value as HistoryFilter)
                }
                className="h-8 rounded-lg border border-[var(--border)] bg-[var(--surface-2)] px-2 text-xs text-[var(--text-0)] outline-none"
              >
                <option value="all">All results</option>
                <option value="completed">Completed</option>
                <option value="failed">Failed</option>
                <option value="cancelled">Cancelled</option>
              </select>
            </label>
          </div>
          {recentJobs.length ? (
            <div className="mt-3 space-y-2.5">
              {recentJobs.map((job) => (
                <ImageJobCard
                  key={job.id}
                  job={job}
                  cancelling={false}
                  onCancel={cancel}
                  onOpenChat={onOpenChat}
                />
              ))}
            </div>
          ) : (
            <EmptyState text="No matching image jobs in recent history." />
          )}
        </section>
      </div>
    </div>
  );
}

function SummaryMetric({
  label,
  value,
  tone = "default",
}: {
  label: string;
  value: string;
  tone?: "default" | "success" | "warning" | "active" | "muted";
}) {
  const valueColor =
    tone === "success"
      ? "text-emerald-300"
      : tone === "warning"
        ? "text-amber-200"
        : tone === "active"
          ? "text-violet-200"
          : tone === "muted"
            ? "text-[var(--text-2)]"
            : "text-[var(--text-0)]";
  return (
    <div className="rounded-xl border border-[var(--border)] bg-[var(--surface-1)] px-3.5 py-3">
      <div className="text-[10px] font-medium uppercase tracking-[0.14em] text-[var(--text-3)]">
        {label}
      </div>
      <div className={`mt-1 text-sm font-semibold ${valueColor}`}>{value}</div>
    </div>
  );
}

function Notice({
  tone,
  title,
  message,
}: {
  tone: "warning" | "error";
  title: string;
  message: string;
}) {
  const error = tone === "error";
  return (
    <div
      className={`mt-5 flex items-start gap-3 rounded-xl border px-4 py-3 ${
        error
          ? "border-rose-400/20 bg-rose-950/20 text-rose-100"
          : "border-amber-300/15 bg-amber-950/15 text-amber-100"
      }`}
    >
      <AlertTriangle size={16} className="mt-0.5 shrink-0" />
      <div>
        <div className="text-sm font-semibold">{title}</div>
        <div className="mt-1 text-xs leading-5 opacity-80">{message}</div>
      </div>
    </div>
  );
}

function SectionTitle({ title, detail }: { title: string; detail: string }) {
  return (
    <div>
      <h2 className="text-sm font-semibold text-[var(--text-0)]">{title}</h2>
      <p className="mt-0.5 text-xs text-[var(--text-3)]">{detail}</p>
    </div>
  );
}

function EmptyState({ text }: { text: string }) {
  return (
    <div className="mt-3 rounded-xl border border-dashed border-[var(--border)] bg-black/5 px-4 py-7 text-center text-sm text-[var(--text-3)]">
      {text}
    </div>
  );
}

function ImageJobCard({
  job,
  active = false,
  cancelling,
  onCancel,
  onOpenChat,
}: {
  job: ImageJobRecord;
  active?: boolean;
  cancelling: boolean;
  onCancel: (jobId: string) => void;
  onOpenChat: (sessionId: string) => void;
}) {
  const updatedAt = Date.parse(job.updated_at);
  const liveDelta =
    active && Number.isFinite(updatedAt)
      ? Math.max(0, (Date.now() - updatedAt) / 1_000)
      : 0;
  const elapsed = job.elapsed_seconds + liveDelta;
  const eta =
    job.eta_seconds == null ? null : Math.max(0, job.eta_seconds - liveDelta);
  const percentage = Math.round(Math.max(0, Math.min(1, job.progress)) * 100);
  const resultPath = job.result?.output_path ?? null;
  const dimensions =
    job.width > 0 && job.height > 0 ? `${job.width}×${job.height}` : null;
  const statusTone =
    job.status === "completed"
      ? "text-emerald-300"
      : job.status === "failed"
        ? "text-rose-300"
        : job.status === "cancelled"
          ? "text-amber-200"
          : job.status === "queued"
            ? "text-sky-300"
            : "text-violet-200";
  const StatusIcon =
    job.status === "completed"
      ? CheckCircle2
      : job.status === "failed"
        ? XCircle
        : job.status === "cancelled"
          ? AlertTriangle
          : job.status === "queued"
            ? Clock3
            : LoaderCircle;

  return (
    <article
      className={`rounded-xl border bg-[var(--surface-1)] px-4 py-3.5 ${
        active ? "border-violet-300/20 shadow-[0_12px_32px_rgba(0,0,0,0.14)]" : "border-[var(--border)]"
      }`}
    >
      <div className="flex items-start gap-3">
        {job.status === "queued" ? (
          <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-sky-400/10 text-xs font-semibold text-sky-200">
            {job.queue_position}
          </div>
        ) : (
          <div className={`flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-black/15 ${statusTone}`}>
            <StatusIcon
              size={15}
              className={job.status === "running" ? "animate-spin" : ""}
            />
          </div>
        )}

        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div className="min-w-0 flex-1">
              <div className="line-clamp-2 text-sm font-medium leading-5 text-[var(--text-0)]">
                {job.prompt}
              </div>
              <div className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-1 text-[10px] text-[var(--text-3)]">
                <span className={`font-semibold uppercase tracking-[0.1em] ${statusTone}`}>
                  {job.status}
                </span>
                <span>{humanize(job.stage)}</span>
                <span>{job.source === "api" ? job.client || "API client" : humanize(job.source)}</span>
                {job.has_reference_image && <span>Reference image</span>}
                {job.correlation_id && (
                  <span className="max-w-[280px] truncate" title={job.correlation_id}>
                    {job.correlation_id}
                  </span>
                )}
              </div>
            </div>
            <div className="flex shrink-0 items-center gap-1.5">
              <button
                type="button"
                className="rounded-lg border border-[var(--border)] p-2 text-[var(--text-2)] hover:bg-white/5 hover:text-white"
                aria-label="Copy image job ID"
                title={`Copy job ID: ${job.id}`}
                onClick={() => void navigator.clipboard.writeText(job.id)}
              >
                <Copy size={13} />
              </button>
              {job.session_id && (
                <button
                  type="button"
                  className="rounded-lg border border-[var(--border)] p-2 text-[var(--text-2)] hover:bg-white/5 hover:text-white"
                  aria-label="Open job conversation"
                  title="Open conversation"
                  onClick={() => onOpenChat(job.session_id!)}
                >
                  <MessageSquare size={13} />
                </button>
              )}
              {resultPath && (
                <button
                  type="button"
                  className="rounded-lg border border-[var(--border)] p-2 text-[var(--text-2)] hover:bg-white/5 hover:text-white"
                  aria-label="Show generated image in folder"
                  title="Show in folder"
                  onClick={() => void showInFolder(resultPath)}
                >
                  <FolderOpen size={13} />
                </button>
              )}
              {!job.done && (
                <Button
                  size="sm"
                  variant="ghost"
                  icon={
                    cancelling ? (
                      <LoaderCircle size={12} className="animate-spin" />
                    ) : (
                      <Square size={11} />
                    )
                  }
                  disabled={cancelling}
                  onClick={() => onCancel(job.id)}
                >
                  {cancelling ? "Cancelling" : "Cancel"}
                </Button>
              )}
            </div>
          </div>

          {(active || job.status === "queued") && (
            <>
              <div className="mt-3 h-1.5 overflow-hidden rounded-full bg-black/25">
                <div
                  className={`h-full rounded-full transition-[width] duration-300 ${
                    job.status === "queued" ? "bg-sky-400" : "bg-violet-400"
                  }`}
                  style={{
                    width:
                      job.status === "queued"
                        ? `${Math.max(2, 100 / Math.max(1, job.queue_position + 1))}%`
                        : `${percentage}%`,
                  }}
                />
              </div>
              <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-[10px] text-[var(--text-2)]">
                {job.status === "queued" ? (
                  <>
                    <span>Position {job.queue_position}</span>
                    <span>
                      {job.jobs_ahead} {job.jobs_ahead === 1 ? "job" : "jobs"} ahead
                    </span>
                  </>
                ) : (
                  <>
                    <span>{percentage}% complete</span>
                    {job.total_steps > 0 && job.stage === "generating" && (
                      <span>
                        Step {job.current_step} of {job.total_steps}
                      </span>
                    )}
                    <span>Elapsed {formatDuration(elapsed)}</span>
                    <span>
                      {eta == null
                        ? "Estimating time remaining"
                        : `About ${formatDuration(eta)} left`}
                    </span>
                  </>
                )}
              </div>
            </>
          )}

          <div className="mt-3 flex flex-wrap gap-1.5 text-[10px] text-[var(--text-2)]">
            {dimensions && <JobChip>{dimensions}</JobChip>}
            {job.total_steps > 0 && <JobChip>{job.total_steps} steps</JobChip>}
            {job.profile_id && <JobChip>{humanize(job.profile_id)}</JobChip>}
            {job.cfg_scale != null && <JobChip>CFG {job.cfg_scale}</JobChip>}
            {job.sampling_method && <JobChip>{humanize(job.sampling_method)}</JobChip>}
            {job.seed != null && <JobChip>Seed {job.seed}</JobChip>}
            {job.reference_strength != null && (
              <JobChip>Reference {job.reference_strength}</JobChip>
            )}
            {job.chat_restore_required && (
              <JobChip>Chat {humanize(job.chat_restore_status)}</JobChip>
            )}
            {job.done && <JobChip>{formatDuration(job.elapsed_seconds)}</JobChip>}
            <JobChip>{formatDate(job.created_at)}</JobChip>
          </div>

          {job.message && job.status !== "completed" && (
            <div
              className={`mt-2 text-xs leading-5 ${
                job.status === "failed" ? "text-rose-200" : "text-[var(--text-2)]"
              }`}
            >
              {job.error ?? job.message}
            </div>
          )}
        </div>
      </div>
    </article>
  );
}

function JobChip({ children }: { children: React.ReactNode }) {
  return (
    <span className="rounded-md border border-[var(--border)] bg-black/10 px-2 py-1">
      {children}
    </span>
  );
}

function humanize(value: string) {
  return value
    .replace(/_/g, " ")
    .replace(/\b\w/g, (letter: string) => letter.toUpperCase());
}

function formatDuration(seconds: number) {
  const rounded = Math.max(0, Math.round(seconds));
  const hours = Math.floor(rounded / 3_600);
  const minutes = Math.floor((rounded % 3_600) / 60);
  const remainingSeconds = rounded % 60;
  if (hours > 0) return `${hours}h ${minutes}m`;
  if (minutes > 0) return `${minutes}m ${remainingSeconds.toString().padStart(2, "0")}s`;
  return `${remainingSeconds}s`;
}

function formatDate(value: string) {
  const date = new Date(value);
  if (!Number.isFinite(date.getTime())) return "Time unavailable";
  return date.toLocaleString([], {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

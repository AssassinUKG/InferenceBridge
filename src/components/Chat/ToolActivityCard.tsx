import { useMemo, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronRight,
  Clock3,
  Copy,
  Image as ImageIcon,
  Loader2,
  ShieldCheck,
  TerminalSquare,
  Wrench,
} from "lucide-react";
import type { ToolCallInfo } from "../../lib/types";

function prettyJson(value: string | null) {
  if (!value) return "{}";
  try { return JSON.stringify(JSON.parse(value), null, 2); } catch { return value; }
}

type CapabilityRejection = {
  code: "capability_unavailable";
  message: string;
};

function capabilityRejection(value: string | null): CapabilityRejection | null {
  if (!value) return null;
  try {
    const parsed = JSON.parse(value) as Partial<CapabilityRejection>;
    if (parsed.code === "capability_unavailable" && typeof parsed.message === "string") {
      return parsed as CapabilityRejection;
    }
  } catch {
    // Ordinary tool results can be plain text.
  }
  return null;
}

function toolResultStatus(value: string | null) {
  if (!value) return null;
  try {
    const parsed = JSON.parse(value) as { status?: unknown };
    return typeof parsed.status === "string" ? parsed.status : null;
  } catch {
    return null;
  }
}

export function ToolActivityCard({ call }: { call: ToolCallInfo }) {
  const [open, setOpen] = useState(false);
  const argumentsText = useMemo(() => prettyJson(call.arguments), [call.arguments]);
  const rejection = useMemo(() => capabilityRejection(call.result), [call.result]);
  const resultStatus = useMemo(() => toolResultStatus(call.result), [call.result]);
  const resultText = useMemo(() => prettyJson(call.result), [call.result]);
  const failed = resultStatus === "failed" || resultStatus === "cancelled" || resultStatus === "rejected";
  const requested = resultStatus === "requested";
  const approved = resultStatus === "approved";
  const running = resultStatus === "running";
  const complete = call.result != null && rejection == null && !failed && !requested && !approved && !running;
  const toolName = call.name.toLowerCase();
  const imageTool = toolName.includes("image") || toolName.includes("text2im");
  const statusLabel = rejection
    ? "Blocked · capability unavailable"
    : requested
      ? "Requested · awaiting approval"
      : approved
        ? "Approved · running now"
        : running
          ? "Running"
    : failed
      ? resultStatus === "rejected"
        ? "Request denied"
        : resultStatus === "cancelled"
          ? "Cancelled"
          : "Failed"
      : complete && imageTool
        ? "Image generated · chat restored"
        : complete
          ? "Completed"
          : "Requested";

  return (
    <section className={`my-2 overflow-hidden rounded-xl border bg-black/10 ${rejection || failed ? "border-amber-400/20" : "border-white/8"}`}>
      <button
        type="button"
        onClick={() => setOpen((value) => !value)}
        aria-expanded={open}
        className="flex w-full items-center gap-2 px-3 py-2 text-left hover:bg-white/[0.025]"
      >
        <ChevronRight size={13} className={`shrink-0 text-[var(--text-3)] transition-transform ${open ? "rotate-90" : ""}`} />
        <span className={`flex h-6 w-6 shrink-0 items-center justify-center rounded-lg ${rejection || failed ? "bg-amber-400/10 text-amber-300" : imageTool ? "bg-violet-400/10 text-violet-300" : "bg-white/5 text-[var(--text-2)]"}`}>
          {rejection || failed
            ? <AlertTriangle size={13} />
            : requested
              ? <Clock3 size={13} />
              : approved
                ? <ShieldCheck size={13} />
                : running
                  ? <Loader2 size={13} className="animate-spin" />
                  : imageTool
                    ? <ImageIcon size={13} />
                    : toolName.includes("bash") || toolName.includes("command")
                      ? <TerminalSquare size={13} />
                      : <Wrench size={13} />}
        </span>
        <span className="min-w-0 flex-1">
          <span className="block truncate text-xs font-medium text-[var(--text-0)]">{call.name}</span>
          <span className={`block text-[10px] ${rejection || failed ? "text-amber-300/80" : "text-[var(--text-3)]"}`}>
            {statusLabel}
          </span>
        </span>
        {(rejection || failed) && <AlertTriangle size={14} className="text-amber-300" />}
        {complete && <CheckCircle2 size={14} className="text-emerald-300" />}
      </button>
      {open && (
        <div className="border-t border-white/[0.06] p-3">
          {rejection && (
            <div className="mb-3 rounded-lg border border-amber-400/15 bg-amber-400/[0.06] px-3 py-2 text-[11px] leading-5 text-amber-100/90">
              {rejection.message}
            </div>
          )}
          <div className="mb-1 flex items-center justify-between text-[10px] font-semibold uppercase tracking-[0.14em] text-[var(--text-3)]">
            Arguments
            <button type="button" onClick={() => void navigator.clipboard.writeText(argumentsText)} className="rounded p-1 hover:bg-white/5" aria-label="Copy tool arguments"><Copy size={12} /></button>
          </div>
          <pre className="max-h-56 overflow-auto whitespace-pre-wrap break-words rounded-lg bg-black/20 p-2.5 text-[11px] leading-5 text-[var(--text-1)]">{argumentsText}</pre>
          {call.result != null && rejection == null && (
            <>
              <div className="mb-1 mt-3 text-[10px] font-semibold uppercase tracking-[0.14em] text-[var(--text-3)]">Result</div>
              <pre className="max-h-56 overflow-auto whitespace-pre-wrap break-words rounded-lg bg-black/20 p-2.5 text-[11px] leading-5 text-[var(--text-1)]">{resultText}</pre>
            </>
          )}
          {(call.request_id || call.call_id) && (
            <div className="mt-2 space-y-1 font-mono text-[9px] text-[var(--text-3)]">
              {call.request_id && <button type="button" onClick={() => void navigator.clipboard.writeText(call.request_id!)} title="Copy request trace ID" className="block max-w-full truncate rounded px-1 py-0.5 hover:bg-white/5">request {call.request_id}</button>}
              {call.call_id && <div className="truncate px-1">tool {call.call_id}</div>}
            </div>
          )}
        </div>
      )}
    </section>
  );
}

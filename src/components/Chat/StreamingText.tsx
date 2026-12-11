import { memo, useEffect, useMemo, useState } from "react";
import { MarkdownContent } from "./MarkdownContent";
import { ReasoningPanel } from "./ReasoningPanel";
import { stripToolEnvelopesForDisplay } from "../../lib/conversationUi";
import { useThrottledText } from "../../hooks/useThrottledText";

// Re-parsing the whole accumulated reply as markdown on every token is O(n^2);
// while live, coalesce markdown renders. Once interrupted/complete the latest
// text renders immediately, so final output is unchanged.
const STREAM_MARKDOWN_THROTTLE_MS = 120;

interface Props {
  text: string;
  reasoning?: string;
  /** Epoch ms when the stream started; the waiting notice ticks on its own. */
  startedAt?: number | null;
  interrupted?: boolean;
  onOpenHtml?: (html: string) => void;
  onRecover?: () => void;
}

function useElapsedSeconds(startedAt: number | null | undefined, active: boolean) {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!active || !startedAt) return undefined;
    setNow(Date.now());
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [active, startedAt]);
  return active && startedAt ? Math.max(0, Math.floor((now - startedAt) / 1000)) : 0;
}

function WaitingNotice({ startedAt, active, onRecover }: { startedAt?: number | null; active: boolean; onRecover?: () => void }) {
  const elapsedSeconds = useElapsedSeconds(startedAt, active);
  return (
    <div className="flex flex-col gap-1 py-1 text-xs text-[var(--text-2)]" role="status">
      <span>{elapsedSeconds < 15 ? "Waiting for the model's first visible token…" : `No visible output after ${elapsedSeconds}s.`}</span>
      {elapsedSeconds >= 30 && (
        <span className="flex flex-wrap items-center gap-2 text-amber-300">
          The runtime may be stalled.
          {onRecover && <button type="button" onClick={onRecover} className="rounded-md border border-amber-300/30 px-2 py-1 font-semibold hover:bg-amber-300/10">Stop and open safe reload</button>}
        </span>
      )}
    </div>
  );
}

/** Tiny self-ticking label so the 1s clock does not re-render the chat panel. */
export function StreamElapsed({ startedAt }: { startedAt?: number | null }) {
  const elapsedSeconds = useElapsedSeconds(startedAt, true);
  return <span>{elapsedSeconds}s</span>;
}

function StreamingTextImpl({ text, reasoning = "", startedAt = null, interrupted = false, onOpenHtml, onRecover }: Props) {
  const throttledText = useThrottledText(text, STREAM_MARKDOWN_THROTTLE_MS, !interrupted);
  const visibleText = useMemo(() => stripToolEnvelopesForDisplay(throttledText), [throttledText]);
  return (
    <article className="flex gap-3 py-4">
      <div className="ib-brand-mark mt-0.5 h-7 w-7 text-[9px]">IB</div>
      <div className="min-w-0 flex-1">
        <div className="mb-1 flex items-center gap-2 text-[13px] font-semibold text-[var(--text-0)]">
          {interrupted ? "Partial reply" : "InferenceBridge"}
          {!interrupted && <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-emerald-400" />}
        </div>
        {reasoning && <ReasoningPanel reasoning={reasoning} live={!interrupted} />}
        {visibleText ? (
          <div className="relative">
            <MarkdownContent content={visibleText} onOpenHtml={onOpenHtml} />
            {!interrupted && <span className="ml-1 inline-block h-4 w-1.5 animate-pulse rounded-sm bg-white/70 align-text-bottom" />}
            {interrupted && <div className="mt-2 text-xs text-amber-300">This reply stopped before completion.</div>}
          </div>
        ) : !reasoning ? (
          <WaitingNotice startedAt={startedAt} active={!interrupted} onRecover={onRecover} />
        ) : null}
      </div>
    </article>
  );
}

export const StreamingText = memo(StreamingTextImpl);

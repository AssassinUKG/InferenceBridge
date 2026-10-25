import { MarkdownContent } from "./MarkdownContent";
import { ReasoningPanel } from "./ReasoningPanel";
import { stripToolEnvelopesForDisplay } from "../../lib/conversationUi";

interface Props {
  text: string;
  reasoning?: string;
  elapsedSeconds?: number;
  interrupted?: boolean;
  onOpenHtml?: (html: string) => void;
  onRecover?: () => void;
}

export function StreamingText({ text, reasoning = "", elapsedSeconds = 0, interrupted = false, onOpenHtml, onRecover }: Props) {
  const visibleText = stripToolEnvelopesForDisplay(text);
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
          <div className="flex flex-col gap-1 py-1 text-xs text-[var(--text-2)]" role="status">
            <span>{elapsedSeconds < 15 ? "Waiting for the model's first visible token…" : `No visible output after ${elapsedSeconds}s.`}</span>
            {elapsedSeconds >= 30 && (
              <span className="flex flex-wrap items-center gap-2 text-amber-300">
                The runtime may be stalled.
                {onRecover && <button type="button" onClick={onRecover} className="rounded-md border border-amber-300/30 px-2 py-1 font-semibold hover:bg-amber-300/10">Stop and open safe reload</button>}
              </span>
            )}
          </div>
        ) : null}
      </div>
    </article>
  );
}

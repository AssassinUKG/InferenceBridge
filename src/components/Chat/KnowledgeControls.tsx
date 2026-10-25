import { useCallback, useEffect, useRef, useState } from "react";
import { BookOpenText, FilePlus2, RefreshCw, Trash2, X } from "lucide-react";
import type { KnowledgeDocumentInfo } from "../../lib/types";
import {
  addChatKnowledgeDocument,
  deleteChatKnowledgeDocument,
  listChatKnowledgeDocuments,
} from "../../lib/tauri";
import { IconButton } from "../ui/Controls";

export const KNOWLEDGE_TEXT_EXTENSIONS = new Set([
  "txt", "md", "markdown", "rst", "json", "csv", "tsv", "log", "html", "htm",
  "xml", "yaml", "yml", "py", "rs", "ts", "tsx", "js", "jsx", "c", "cpp",
  "h", "hpp", "ps1", "sh",
]);

export function KnowledgeControls({
  sessionId,
  enabled,
  onToggle,
  notes,
  onNotesChange,
  variant = "icon",
}: {
  sessionId: string | null;
  enabled: boolean;
  onToggle: (enabled: boolean) => void;
  notes: string;
  onNotesChange: (notes: string) => void;
  variant?: "icon" | "menu";
}) {
  const [open, setOpen] = useState(false);
  const [documents, setDocuments] = useState<KnowledgeDocumentInfo[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const refresh = useCallback(async () => {
    try {
      setDocuments(await listChatKnowledgeDocuments());
    } catch (reason) {
      setError(String(reason));
    }
  }, []);

  useEffect(() => { void refresh(); }, [refresh]);
  useEffect(() => { if (open) void refresh(); }, [open, refresh]);

  const importFiles = async (files: FileList | null) => {
    if (!files?.length) return;
    setBusy(true);
    setError(null);
    try {
      for (const file of Array.from(files)) {
        const extension = file.name.split(".").pop()?.toLowerCase() ?? "";
        if (!KNOWLEDGE_TEXT_EXTENSIONS.has(extension)) {
          throw new Error(`${file.name}: import text or Markdown; PDF and Word extraction is not available yet.`);
        }
        if (file.size > 8 * 1024 * 1024) {
          throw new Error(`${file.name}: documents must be at most 8 MiB.`);
        }
        const content = await file.text();
        if (!content.trim() || content.includes("\0") || content.includes("\uFFFD")) {
          throw new Error(`${file.name}: this file is empty or is not valid UTF-8 text.`);
        }
        await addChatKnowledgeDocument(file.name, content, file.name);
      }
      await refresh();
      onToggle(true);
    } catch (reason) {
      setError(String(reason));
      await refresh();
    } finally {
      setBusy(false);
      if (inputRef.current) inputRef.current.value = "";
    }
  };

  const remove = async (document: KnowledgeDocumentInfo) => {
    if (!window.confirm(`Remove "${document.name}" from project knowledge? The original file and source excerpts already shown in chats will remain.`)) return;
    setBusy(true);
    setError(null);
    try {
      await deleteChatKnowledgeDocument(document.id);
      await refresh();
    } catch (reason) {
      setError(String(reason));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="relative">
      {variant === "menu" ? (
        <button
          type="button"
          aria-haspopup="dialog"
          aria-expanded={open}
          aria-label={`Project knowledge${enabled ? " on" : " off"}${documents.length ? ` · ${documents.length} documents` : ""}${notes.trim() ? " · chat brief pinned" : ""}`}
          onClick={() => setOpen((current) => !current)}
          disabled={!sessionId}
          className={`flex min-h-9 w-full items-center gap-3 rounded-xl px-3 py-2 text-left text-sm transition hover:bg-white/5 disabled:cursor-not-allowed disabled:opacity-45 ${enabled || open || !!notes.trim() ? "text-[var(--text-0)]" : "text-[var(--text-1)]"}`}
        >
          <BookOpenText size={16} className="shrink-0" />
          <span className="min-w-0 flex-1">
            <span className="block">Project knowledge</span>
            <span className="block text-[10px] text-[var(--text-3)]">Add text files and a chat brief</span>
          </span>
          {documents.length > 0 && <span className="text-[10px] text-[var(--text-3)]">{documents.length}</span>}
        </button>
      ) : (
        <IconButton
          label={`Project knowledge${enabled ? " on" : " off"}${documents.length ? ` · ${documents.length} documents` : ""}${notes.trim() ? " · chat brief pinned" : ""}`}
          size="md"
          selected={enabled || open || !!notes.trim()}
          onClick={() => setOpen((current) => !current)}
          disabled={!sessionId}
        >
          <BookOpenText size={17} />
        </IconButton>
      )}
      {open && (
        <section role="dialog" aria-label="Project knowledge" className="absolute bottom-full left-0 z-50 mb-2 w-[min(390px,calc(100vw-28px))] overflow-hidden rounded-2xl border border-white/10 bg-[var(--surface-2)] shadow-2xl">
          <header className="flex items-start justify-between gap-3 border-b border-white/[0.07] px-4 py-3">
            <div>
              <div className="text-sm font-semibold text-[var(--text-0)]">Project knowledge</div>
              <p className="mt-1 text-[11px] leading-4 text-[var(--text-2)]">Search imported documents for this chat. Replies show the retrieved sources.</p>
            </div>
            <button type="button" onClick={() => setOpen(false)} className="rounded p-1 text-[var(--text-2)] hover:bg-white/5" aria-label="Close project knowledge"><X size={15} /></button>
          </header>
          <div className="ib-scroll-region max-h-[min(500px,65vh)] overflow-y-auto p-4">
            <label className="flex cursor-pointer items-center justify-between rounded-xl border border-white/10 bg-[var(--surface-1)] px-3 py-2.5 text-xs text-[var(--text-0)]">
              <span>Use project knowledge in this chat</span>
              <input type="checkbox" checked={enabled} onChange={(event) => onToggle(event.target.checked)} className="accent-emerald-300" />
            </label>
            <div className="mt-3 rounded-xl border border-white/10 bg-[var(--surface-1)] p-3">
              <label htmlFor="chat-context-brief" className="block text-xs font-semibold text-[var(--text-0)]">Pinned chat brief</label>
              <p className="mt-1 text-[11px] leading-4 text-[var(--text-2)]">Keep durable goals, decisions and constraints here. The current message always takes precedence. This brief is sent on every turn, even when document search is off.</p>
              <textarea
                id="chat-context-brief"
                value={notes}
                onChange={(event) => onNotesChange(event.target.value.slice(0, 2_000))}
                maxLength={2_000}
                rows={4}
                placeholder="Project goal, decisions already made, constraints to preserve..."
                className="ib-field mt-2 w-full resize-y px-2 py-2 text-xs"
              />
              <div className="mt-1 text-right text-[10px] text-[var(--text-3)]">{notes.length}/2,000 characters</div>
            </div>
            {enabled && documents.length === 0 && <p className="mt-2 text-[11px] text-amber-300">No documents imported yet. Add text files below before asking document questions.</p>}
            <div className="mt-4 flex items-center justify-between gap-2">
              <span className="text-[11px] font-semibold text-[var(--text-1)]">Documents · {documents.length}</span>
              <div className="flex items-center gap-1">
                <button type="button" onClick={() => { setError(null); void refresh(); }} disabled={busy} title="Refresh documents" className="rounded-lg border border-white/10 p-1.5 text-[var(--text-2)] hover:bg-white/5 disabled:opacity-40"><RefreshCw size={13} /></button>
                <button type="button" onClick={() => inputRef.current?.click()} disabled={busy} className="flex items-center gap-1 rounded-lg border border-white/10 px-2 py-1.5 text-[11px] text-[var(--text-1)] hover:bg-white/5 disabled:opacity-40"><FilePlus2 size={13} /> {busy ? "Importing..." : "Add text files"}</button>
              </div>
            </div>
            <input ref={inputRef} type="file" multiple accept=".txt,.md,.markdown,.rst,.json,.csv,.tsv,.log,.html,.htm,.xml,.yaml,.yml,.py,.rs,.ts,.tsx,.js,.jsx,.c,.cpp,.h,.hpp,.ps1,.sh" className="hidden" onChange={(event) => void importFiles(event.target.files)} />
            {error && <p className="mt-2 rounded-lg border border-red-400/20 bg-red-400/[0.06] px-2 py-1.5 text-[11px] text-red-200">{error}</p>}
            <div className="mt-2 max-h-44 space-y-1 overflow-y-auto">
              {documents.map((document) => (
                <div key={document.id} className="flex items-center gap-2 rounded-lg border border-white/[0.06] px-2 py-1.5">
                  <span className="min-w-0 flex-1 truncate text-[11px] text-[var(--text-1)]" title={document.name}>{document.name}</span>
                  <span className="shrink-0 text-[10px] text-[var(--text-3)]">{Math.ceil(document.bytes / 1024)} KB</span>
                  <button type="button" onClick={() => void remove(document)} disabled={busy} aria-label={`Remove ${document.name} from knowledge`} title="Remove from knowledge" className="rounded p-1 text-[var(--text-3)] hover:bg-red-400/10 hover:text-red-300 disabled:opacity-40"><Trash2 size={12} /></button>
                </div>
              ))}
            </div>
            <p className="mt-3 text-[10px] leading-4 text-[var(--text-3)]">Imported copies are shared across IB chats; this switch controls only this chat. Text/Markdown and code files up to 8 MiB are supported. PDF and Word files need text extraction first. Removing a copy never deletes the original file.</p>
          </div>
        </section>
      )}
    </div>
  );
}

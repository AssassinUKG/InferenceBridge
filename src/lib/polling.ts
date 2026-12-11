export interface VisiblePollingOptions {
  /** Run the first poll immediately (default true). */
  immediate?: boolean;
  /** Document to watch; defaults to the global document when present. */
  doc?: Pick<Document, "hidden" | "addEventListener" | "removeEventListener"> | null;
}

/**
 * Poll `poll` every `intervalMs` without overlapping runs: the next run is
 * scheduled only after the previous one settles. Polling pauses while the
 * document is hidden and resumes with an immediate refresh when it becomes
 * visible again. Returns a stop function.
 */
export function startVisiblePolling(
  poll: () => unknown,
  intervalMs: number,
  options: VisiblePollingOptions = {},
): () => void {
  const doc = options.doc !== undefined
    ? options.doc
    : typeof document === "undefined" ? null : document;
  let stopped = false;
  let inFlight = false;
  let timer: ReturnType<typeof setTimeout> | undefined;

  const isHidden = () => !!doc?.hidden;
  const clear = () => {
    if (timer !== undefined) clearTimeout(timer);
    timer = undefined;
  };
  const schedule = () => {
    clear();
    if (stopped || isHidden()) return;
    timer = setTimeout(() => { void run(); }, intervalMs);
  };
  const run = async () => {
    timer = undefined;
    if (stopped || inFlight || isHidden()) return;
    inFlight = true;
    try {
      await poll();
    } catch {
      // Callers handle their own errors; a failed poll must not stop polling.
    } finally {
      inFlight = false;
      schedule();
    }
  };
  const onVisibilityChange = () => {
    if (stopped) return;
    if (isHidden()) {
      clear();
    } else if (!inFlight) {
      clear();
      void run();
    }
  };

  doc?.addEventListener("visibilitychange", onVisibilityChange);
  if (options.immediate === false) schedule();
  else void run();

  return () => {
    stopped = true;
    clear();
    doc?.removeEventListener("visibilitychange", onVisibilityChange);
  };
}

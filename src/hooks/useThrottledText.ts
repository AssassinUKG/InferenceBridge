import { useEffect, useRef, useState } from "react";

/**
 * Returns `text`, but while `enabled` is true and the text only grows by
 * appending (a live stream), updates are coalesced to at most one every
 * `intervalMs`. The latest text is returned immediately when throttling is
 * disabled (stream finished/interrupted) or when the text was reset/replaced,
 * so the final render is never stale and a new stream never shows old text.
 */
export function useThrottledText(text: string, intervalMs: number, enabled = true): string {
  const [throttled, setThrottled] = useState(text);
  const lastUpdateRef = useRef(0);
  const latestRef = useRef(text);
  latestRef.current = text;

  useEffect(() => {
    if (!enabled) {
      setThrottled(text);
      return undefined;
    }
    const elapsed = Date.now() - lastUpdateRef.current;
    if (elapsed >= intervalMs) {
      lastUpdateRef.current = Date.now();
      setThrottled(text);
      return undefined;
    }
    const timer = window.setTimeout(() => {
      lastUpdateRef.current = Date.now();
      setThrottled(latestRef.current);
    }, intervalMs - elapsed);
    return () => window.clearTimeout(timer);
  }, [text, intervalMs, enabled]);

  if (!enabled || !text.startsWith(throttled)) return text;
  return throttled;
}

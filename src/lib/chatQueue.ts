import type { SamplingParams } from "./tauri";

export const MAX_DEFERRED_CHAT_TURNS = 16;

export interface DeferredChatTurn {
  id: string;
  sessionId: string;
  content: string;
  status?: "queued" | "failed";
  error?: string | null;
  sampling?: SamplingParams;
  imagesBase64?: readonly string[];
  showThinking?: boolean | null;
}

export function shouldDeferChatTurn(
  imageHandoffBusy: boolean,
  queuedTurnsForSession: number,
) {
  return imageHandoffBusy || queuedTurnsForSession > 0;
}

export function queuedTurnsForSession(
  queue: DeferredChatTurn[],
  sessionId: string | null,
) {
  if (!sessionId) return [];
  return queue.filter((turn) => turn.sessionId === sessionId);
}

export function nextQueuedTurn(
  queue: DeferredChatTurn[],
  sessionId: string | null,
) {
  if (!sessionId) return null;
  return queue.find((turn) => turn.sessionId === sessionId && turn.status !== "failed") ?? null;
}

export function nextGlobalQueuedTurn(queue: DeferredChatTurn[]) {
  return queue.find((turn) => turn.status !== "failed") ?? null;
}

export function pendingQueuedTurns(queue: DeferredChatTurn[]) {
  return queue.filter((turn) => turn.status !== "failed");
}

export function markQueuedTurnFailed(queue: DeferredChatTurn[], turnId: string, error: string) {
  return queue.map((turn) => turn.id === turnId ? { ...turn, status: "failed" as const, error } : turn);
}

export function retryQueuedTurn(queue: DeferredChatTurn[], turnId: string) {
  const turn = queue.find((item) => item.id === turnId && item.status === "failed");
  if (!turn) return queue;
  return [
    ...queue.filter((item) => item.id !== turnId),
    { ...turn, status: "queued" as const, error: null },
  ];
}

export function removeQueuedTurn(queue: DeferredChatTurn[], turnId: string) {
  return queue.filter((turn) => turn.id !== turnId);
}

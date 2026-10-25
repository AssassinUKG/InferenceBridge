import assert from "node:assert/strict";
import test from "node:test";

import {
  MAX_DEFERRED_CHAT_TURNS,
  markQueuedTurnFailed,
  nextGlobalQueuedTurn,
  nextQueuedTurn,
  pendingQueuedTurns,
  queuedTurnsForSession,
  removeQueuedTurn,
  retryQueuedTurn,
  shouldDeferChatTurn,
} from "../src/lib/chatQueue.ts";

const turn = (id, sessionId, content = id) => ({ id, sessionId, content });

test("mid-image chat turns remain FIFO within their conversation", () => {
  const queue = [
    turn("a1", "alpha"),
    turn("b1", "beta"),
    turn("a2", "alpha"),
  ];

  assert.deepEqual(
    queuedTurnsForSession(queue, "alpha").map((item) => item.id),
    ["a1", "a2"],
  );
  assert.equal(nextQueuedTurn(queue, "alpha")?.id, "a1");
  assert.equal(nextQueuedTurn(removeQueuedTurn(queue, "a1"), "alpha")?.id, "a2");
});

test("chat defers for an image handoff or an existing per-chat backlog", () => {
  assert.equal(shouldDeferChatTurn(true, 0), true);
  assert.equal(shouldDeferChatTurn(false, 2), true);
  assert.equal(shouldDeferChatTurn(false, 0), false);
  assert.equal(MAX_DEFERRED_CHAT_TURNS, 16);
});

test("global FIFO survives chat switches and keeps failed turns for manual retry", () => {
  const queue = [
    turn("a1", "alpha"),
    turn("b1", "beta"),
    turn("a2", "alpha"),
  ];
  assert.equal(nextGlobalQueuedTurn(queue)?.id, "a1");

  const failed = markQueuedTurnFailed(queue, "a1", "runtime unavailable");
  assert.equal(failed[0].status, "failed");
  assert.equal(failed[0].error, "runtime unavailable");
  assert.equal(nextGlobalQueuedTurn(failed)?.id, "b1");
  assert.deepEqual(pendingQueuedTurns(failed).map((item) => item.id), ["b1", "a2"]);
  assert.equal(nextQueuedTurn(failed, "alpha")?.id, "a2");

  const retried = retryQueuedTurn(failed, "a1");
  assert.deepEqual(retried.map((item) => item.id), ["b1", "a2", "a1"]);
  assert.equal(retried[2].status, "queued");
  assert.equal(nextGlobalQueuedTurn(retried)?.id, "b1");
});

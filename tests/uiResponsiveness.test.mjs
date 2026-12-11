import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test, { mock } from "node:test";

import { startVisiblePolling } from "../src/lib/polling.ts";

const source = (path) => readFile(new URL(`../src/${path}`, import.meta.url), "utf8");

function fakeDocument() {
  const target = new EventTarget();
  return {
    hidden: false,
    addEventListener: target.addEventListener.bind(target),
    removeEventListener: target.removeEventListener.bind(target),
    setHidden(hidden) {
      this.hidden = hidden;
      target.dispatchEvent(new Event("visibilitychange"));
    },
  };
}

const flush = () => new Promise((resolve) => setImmediate(resolve));

test("visible polling never overlaps a slow poll and reschedules after it settles", async () => {
  mock.timers.enable({ apis: ["setTimeout"] });
  try {
    const doc = fakeDocument();
    let calls = 0;
    let release;
    const stop = startVisiblePolling(() => {
      calls += 1;
      return new Promise((resolve) => { release = resolve; });
    }, 1000, { doc });
    assert.equal(calls, 1);
    mock.timers.tick(5000);
    await flush();
    assert.equal(calls, 1, "no new poll while the previous one is in flight");
    release();
    await flush();
    mock.timers.tick(999);
    assert.equal(calls, 1);
    mock.timers.tick(1);
    await flush();
    assert.equal(calls, 2);
    stop();
    release();
    await flush();
    mock.timers.tick(5000);
    assert.equal(calls, 2, "stopped pollers do not reschedule");
  } finally {
    mock.timers.reset();
  }
});

test("visible polling pauses while hidden and refreshes immediately when shown", async () => {
  mock.timers.enable({ apis: ["setTimeout"] });
  try {
    const doc = fakeDocument();
    let calls = 0;
    const stop = startVisiblePolling(() => { calls += 1; }, 1000, { doc, immediate: false });
    assert.equal(calls, 0);
    doc.setHidden(true);
    mock.timers.tick(10_000);
    await flush();
    assert.equal(calls, 0, "hidden windows do not poll");
    doc.setHidden(false);
    await flush();
    assert.equal(calls, 1, "becoming visible refreshes immediately");
    mock.timers.tick(1000);
    await flush();
    assert.equal(calls, 2);
    stop();
  } finally {
    mock.timers.reset();
  }
});

test("markdown renderer keeps stable component maps and plugin arrays", async () => {
  const markdown = await source("components/Chat/MarkdownContent.tsx");
  assert.match(markdown, /const MARKDOWN_COMPONENTS: Components = \{/);
  assert.match(markdown, /components=\{MARKDOWN_COMPONENTS\}/);
  assert.match(markdown, /remarkPlugins=\{REMARK_PLUGINS\}/);
  assert.doesNotMatch(markdown, /components=\{\{/);
  assert.match(markdown, /export const MarkdownContent = memo\(/);
});

test("chat message list is memoized and isolated from stream ticks", async () => {
  const chat = await source("components/Chat/ChatPanel.tsx");
  const bubble = await source("components/Chat/MessageBubble.tsx");
  const streaming = await source("components/Chat/StreamingText.tsx");
  const reasoning = await source("components/Chat/ReasoningPanel.tsx");
  assert.match(chat, /const ChatMessageList = memo\(/);
  assert.match(chat, /<ErrorBoundary key=\{message\.id\} label="message" compact/);
  assert.doesNotMatch(chat, /setStreamClock/);
  assert.match(bubble, /export const MessageBubble = memo\(/);
  assert.match(streaming, /useThrottledText\(text, STREAM_MARKDOWN_THROTTLE_MS, !interrupted\)/);
  assert.match(reasoning, /\{live \? \(/, "live reasoning renders as plain text");
});

test("stopping a generation always resets streaming state", async () => {
  const useChat = await source("hooks/useChat.ts");
  const block = useChat.slice(useChat.indexOf("const stopGeneration"), useChat.indexOf("const retryFromMessage"));
  assert.match(block, /try \{\s*await api\.stopGeneration/);
  assert.match(block, /finally \{[\s\S]*isStreaming: false/);
});

test("every workspace is wrapped in an error boundary", async () => {
  const app = await source("App.tsx");
  for (const label of ["Chat", "Benchmarks", "Models", "Context", "Logs", "Tools", "Settings"]) {
    assert.match(app, new RegExp(`<ErrorBoundary label="${label}">`));
  }
});

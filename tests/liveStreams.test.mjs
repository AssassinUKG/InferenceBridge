import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

import {
  LIVE_STREAM_EVENT_LIMIT,
  activeLiveStream,
  appendLiveStreamDelta,
  compareLiveStreams,
  formatLiveStreamTranscript,
  liveStreamInputText,
  liveStreamLogLevel,
  liveStreamLogSource,
  liveStreamSummary,
  liveStreamTerminalRows,
  liveStreamToolCalls,
  liveStreamTraceNodes,
  isRedactedLiveStreamArchive,
  mergeLiveStreamArchive,
  parseLiveStreamArchive,
  pinLiveStream,
  reconcileLiveStream,
  reconcileLiveStreams,
  redactLiveStreamForArchive,
  tailLiveStream,
} from "../src/lib/liveStreams.ts";

const appSource = await readFile(new URL("../src/App.tsx", import.meta.url), "utf8");
const globalStylesSource = await readFile(new URL("../src/styles/globals.css", import.meta.url), "utf8");
const tauriSource = await readFile(new URL("../src/lib/tauri.ts", import.meta.url), "utf8");

const snapshot = (requestId, extra = {}) => ({
  request_id: requestId,
  source: "api",
  model: "test.gguf",
  started_at: "2026-07-16T10:00:00.000Z",
  status: "running",
  raw_output: "",
  visible_output: "",
  reasoning_output: "",
  events: [],
  ...extra,
});

const delta = (requestId, kind, text, timestamp = "2026-07-16T10:00:01.000Z") => ({
  request_id: requestId,
  timestamp,
  kind,
  text,
});

test("live deltas update the matching output once", () => {
  const initial = snapshot("request-1");
  const raw = delta("request-1", "raw", "raw token");
  const withRaw = appendLiveStreamDelta(initial, raw);
  const duplicate = appendLiveStreamDelta(withRaw, raw);
  const withContent = appendLiveStreamDelta(
    duplicate,
    delta("request-1", "content", "hello", "2026-07-16T10:00:02.000Z"),
  );
  const withReasoning = appendLiveStreamDelta(
    withContent,
    delta("request-1", "reasoning", "think", "2026-07-16T10:00:03.000Z"),
  );

  assert.equal(withReasoning.raw_output, "raw token");
  assert.equal(withReasoning.visible_output, "hello");
  assert.equal(withReasoning.reasoning_output, "think");
  assert.equal(withReasoning.events.length, 3);
});

test("delta dedupe finds earlier duplicates with the same timestamp and accepts same-text deltas at new times", () => {
  let stream = snapshot("request-dedupe");
  const first = delta("request-dedupe", "content", "a", "2026-07-16T10:00:01.000Z");
  const sameTimeOtherKind = delta("request-dedupe", "raw", "a", "2026-07-16T10:00:01.000Z");
  const later = delta("request-dedupe", "content", "a", "2026-07-16T10:00:02.000Z");
  stream = appendLiveStreamDelta(stream, first);
  stream = appendLiveStreamDelta(stream, sameTimeOtherKind);
  stream = appendLiveStreamDelta(stream, later);
  assert.equal(stream.events.length, 3);
  assert.equal(stream.visible_output, "aa");

  // Replays of already-recorded deltas (e.g. after a snapshot reconcile) are ignored,
  // including ones older than the newest event.
  assert.equal(appendLiveStreamDelta(stream, first), stream);
  assert.equal(appendLiveStreamDelta(stream, sameTimeOtherKind), stream);
  assert.equal(appendLiveStreamDelta(stream, later), stream);

  // A same-text delta at a newer timestamp is a real new token.
  const newer = appendLiveStreamDelta(stream, delta("request-dedupe", "content", "a", "2026-07-16T10:00:03.000Z"));
  assert.equal(newer.visible_output, "aaa");
});

test("logs archive persists on terminal stream changes, not on every delta", () => {
  assert.match(appSource, /archiveSignature/);
  assert.match(appSource, /\}, \[archiveEnabled, archiveSignature\]\);/);
  assert.doesNotMatch(appSource, /\}, \[archiveEnabled, streams\]\);/);
});

test("request inspector data survives stale status snapshots", () => {
  const captured = snapshot("request-data", {
    request_data: '{"method":"POST","body":{"messages":["hello"]}}',
  });
  const stale = snapshot("request-data", { status: "completed" });
  assert.equal(reconcileLiveStream(captured, stale).request_data, captured.request_data);
});

test("local live deltas are capped to the backend history limit", () => {
  let stream = snapshot("request-cap");
  for (let index = 0; index < LIVE_STREAM_EVENT_LIMIT + 25; index += 1) {
    stream = appendLiveStreamDelta(
      stream,
      delta(
        "request-cap",
        "raw",
        String(index),
        `2026-07-16T10:${String(Math.floor(index / 60)).padStart(2, "0")}:${String(index % 60).padStart(2, "0")}.000Z`,
      ),
    );
  }

  assert.equal(stream.events.length, LIVE_STREAM_EVENT_LIMIT);
  assert.equal(stream.events[0].text, "25");
});

test("a stale poll cannot roll back event-driven output or terminal status", () => {
  const local = snapshot("request-2", {
    status: "completed",
    raw_output: "complete local output",
    visible_output: "complete local output",
    events: [delta("request-2", "raw", "complete local output")],
  });
  const stalePoll = snapshot("request-2", {
    status: "running",
    raw_output: "complete",
    visible_output: "complete",
    events: [],
  });

  const merged = reconcileLiveStream(local, stalePoll);
  assert.equal(merged.status, "completed");
  assert.equal(merged.raw_output, "complete local output");
  assert.equal(merged.visible_output, "complete local output");
  assert.equal(merged.events.length, 1);
});

test("a terminal poll can complete a locally running stream without dropping output", () => {
  const local = snapshot("request-3", {
    raw_output: "live token",
    events: [delta("request-3", "raw", "live token")],
  });
  const completedPoll = snapshot("request-3", { status: "completed" });

  const merged = reconcileLiveStreams([local], [completedPoll]);
  assert.equal(merged[0].status, "completed");
  assert.equal(merged[0].raw_output, "live token");
  assert.equal(merged[0].events.length, 1);
});

test("the newest running request is selected and pinned ahead of history", () => {
  const completed = snapshot("completed", {
    status: "completed",
    started_at: "2026-07-16T10:02:00.000Z",
  });
  const olderRunning = snapshot("older-running", {
    started_at: "2026-07-16T10:00:00.000Z",
  });
  const newestRunning = snapshot("newest-running", {
    status: "streaming 4 token(s)",
    started_at: "2026-07-16T10:01:00.000Z",
  });
  const streams = [olderRunning, completed, newestRunning];

  const active = activeLiveStream(streams);
  assert.equal(active?.request_id, "newest-running");
  assert.deepEqual(
    pinLiveStream(streams, active).map((stream) => stream.request_id),
    ["newest-running", "older-running", "completed"],
  );
});

test("terminal logs keep the live request at the chronological tail", () => {
  const active = snapshot("active");
  const streams = [active, snapshot("done-1", { status: "completed" }), snapshot("done-2", { status: "completed" })];

  assert.deepEqual(
    tailLiveStream(streams, active).map((stream) => stream.request_id),
    ["done-1", "done-2", "active"],
  );
  assert.equal(tailLiveStream(streams, null), streams);
});

test("terminal log metadata normalizes levels and source labels", () => {
  assert.equal(liveStreamLogLevel("running"), "LIVE");
  assert.equal(liveStreamLogLevel("streaming 4 token(s)"), "LIVE");
  assert.equal(liveStreamLogLevel("error"), "ERROR");
  assert.equal(liveStreamLogLevel("completed"), "INFO");
  assert.equal(liveStreamLogSource(" gui "), "GUI");
  assert.equal(liveStreamLogSource(""), "UNKNOWN");
});

test("terminal transcript shows user input before model output", () => {
  const stream = snapshot("request-with-input", {
    events: [delta("request-with-input", "input", "what I put")],
  });

  assert.equal(liveStreamInputText(stream), "what I put");
  assert.equal(
    formatLiveStreamTranscript(liveStreamInputText(stream), "the reply"),
    "[INPUT]\nwhat I put\n\n[OUTPUT]\nthe reply",
  );
});

test("structured terminal rows keep input before concise model output", () => {
  const stream = snapshot("request-terminal", {
    status: "completed",
    raw_output: "data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}",
    visible_output: "hello\nthere",
    events: [
      delta("request-terminal", "input", "what I put", "2026-07-16T10:00:01.000Z"),
      delta("request-terminal", "raw", "a large raw payload", "2026-07-16T10:00:02.000Z"),
      delta("request-terminal", "content", "hello", "2026-07-16T10:00:03.000Z"),
    ],
  });

  assert.deepEqual(
    liveStreamTerminalRows(stream).map((row) => [row.kind, row.source, row.direction, row.message]),
    [
      ["INPUT", "USER", "->", "what I put"],
      ["OUTPUT", "MODEL", "<-", "hello"],
      ["OUTPUT", "MODEL", "<-", "there"],
    ],
  );
});

test("structured terminal rows classify reasoning, tools, and errors without dumping raw chunks", () => {
  const stream = snapshot("request-events", {
    status: "error",
    reasoning_output: "checking the request",
    raw_output: "raw SSE should not become an ordinary row",
    events: [
      delta("request-events", "reasoning", "checking", "2026-07-16T10:00:01.000Z"),
      delta("request-events", "tool_call", '{"name":"whoami"}', "2026-07-16T10:00:02.000Z"),
      delta("request-events", "error", "command failed", "2026-07-16T10:00:03.000Z"),
      delta("request-events", "raw", "ignored", "2026-07-16T10:00:04.000Z"),
    ],
  });

  const rows = liveStreamTerminalRows(stream);
  assert.deepEqual(rows.map((row) => row.kind), ["THINK", "TOOL", "ERROR"]);
  assert.equal(rows.some((row) => row.message.includes("raw SSE")), false);
});

test("fragmented tool deltas are reconstructed into one readable call with file paths", () => {
  const toolChunk = (value) => JSON.stringify([value]);
  const stream = snapshot("request-tools", {
    events: [
      delta("request-tools", "tool_call", toolChunk({ id: "call-1", index: 0, function: { name: "search_files", arguments: "{" } }), "2026-07-16T10:00:01.000Z"),
      delta("request-tools", "tool_call", toolChunk({ index: 0, function: { arguments: '"directory":"C:\\\\work\\\\src",' } }), "2026-07-16T10:00:02.000Z"),
      delta("request-tools", "tool_call", toolChunk({ index: 0, function: { arguments: '"pattern":"*.rs"}' } }), "2026-07-16T10:00:03.000Z"),
    ],
  });

  const calls = liveStreamToolCalls(stream);
  assert.equal(calls.length, 1);
  assert.equal(calls[0].name, "search_files");
  assert.deepEqual(calls[0].argumentsValue, { directory: "C:\\work\\src", pattern: "*.rs" });
  assert.deepEqual(calls[0].paths, ["C:\\work\\src"]);
  assert.equal(liveStreamTerminalRows(stream).filter((row) => row.kind === "TOOL").length, 1);
});

test("serial tool turns with reused index zero remain distinct and attach results", () => {
  const toolChunk = (value) => JSON.stringify([value]);
  const result = (callId, name, status, durationMs) => JSON.stringify({
    call_id: callId,
    name,
    duration_ms: durationMs,
    result: { status, content: { ok: status === "completed" } },
  });
  const stream = snapshot("request-serial-tools", {
    events: [
      delta("request-serial-tools", "tool_call", toolChunk({ id: "call-1", index: 0, function: { name: "read_file", arguments: '{"path":"C:\\\\work\\\\one.rs"}' } }), "2026-07-16T10:00:01.000Z"),
      delta("request-serial-tools", "tool_start", JSON.stringify({ call_id: "call-1", name: "read_file" }), "2026-07-16T10:00:02.000Z"),
      delta("request-serial-tools", "tool_result", result("call-1", "read_file", "completed", 35), "2026-07-16T10:00:03.000Z"),
      delta("request-serial-tools", "tool_call", toolChunk({ id: "call-2", index: 0, function: { name: "search_files", arguments: '{"directory":"C:\\\\work","pattern":"*.rs"}' } }), "2026-07-16T10:00:04.000Z"),
      delta("request-serial-tools", "tool_start", JSON.stringify({ call_id: "call-2", name: "search_files" }), "2026-07-16T10:00:05.000Z"),
      delta("request-serial-tools", "tool_result", result("call-2", "search_files", "failed", 91), "2026-07-16T10:00:06.000Z"),
    ],
  });

  const calls = liveStreamToolCalls(stream);
  assert.equal(calls.length, 2);
  assert.deepEqual(calls.map((call) => [call.id, call.name, call.status, call.durationMs]), [
    ["call-1", "read_file", "completed", 35],
    ["call-2", "search_files", "failed", 91],
  ]);
  assert.deepEqual(calls.map((call) => call.paths), [["C:\\work\\one.rs"], ["C:\\work"]]);
  assert.equal(liveStreamTraceNodes(stream).filter((node) => node.kind === "result").length, 1);
  assert.equal(liveStreamTraceNodes(stream).filter((node) => node.kind === "error").length, 1);
  assert.deepEqual(liveStreamTerminalRows(stream).map((row) => row.kind), ["TOOL", "TOOL", "TOOL", "ERROR"]);
  assert.equal(liveStreamSummary(stream).errorCount, 1);
});

test("opt-in trace archive preserves structure and totals without retaining sensitive content", () => {
  const source = snapshot("request-secret", {
    status: "completed",
    request_data: '{"body":{"password":"hunter2"}}',
    raw_output: "raw super-secret-token",
    visible_output: "answer containing super-secret-token",
    reasoning_output: "private chain of thought",
    events: [
      delta("request-secret", "input", "password=hunter2", "2026-07-16T10:00:01.000Z"),
      delta("request-secret", "tool_call", JSON.stringify([{ id: "call-secret", index: 0, function: { name: "read_file", arguments: '{"path":"C:\\\\private\\\\credentials.txt"}' } }]), "2026-07-16T10:00:02.000Z"),
      delta("request-secret", "tool_start", JSON.stringify({ call_id: "call-secret", name: "read_file" }), "2026-07-16T10:00:03.000Z"),
      delta("request-secret", "tool_result", JSON.stringify({ call_id: "call-secret", name: "read_file", duration_ms: 12, result: { status: "completed", content: "api_key=abc123" } }), "2026-07-16T10:00:04.000Z"),
      delta("request-secret", "reasoning", "private chain of thought", "2026-07-16T10:00:05.000Z"),
      delta("request-secret", "content", "answer containing super-secret-token", "2026-07-16T10:00:06.000Z"),
    ],
  });
  const expectedSummary = liveStreamSummary(source);
  const archived = redactLiveStreamForArchive(source);
  const serialized = JSON.stringify(archived);

  assert.equal(isRedactedLiveStreamArchive(archived), true);
  assert.equal(archived.request_data, null);
  assert.deepEqual(liveStreamSummary(archived), expectedSummary);
  for (const secret of ["super-secret-token", "hunter2", "credentials.txt", "abc123", "private chain of thought"]) {
    assert.equal(serialized.includes(secret), false, `archive leaked ${secret}`);
  }
  const parsed = parseLiveStreamArchive(JSON.stringify({ version: 1, streams: [archived] }));
  assert.equal(parsed.length, 1);
  assert.equal(parseLiveStreamArchive("not-json").length, 0);
  assert.deepEqual(mergeLiveStreamArchive(parsed, [snapshot("live-request")]).map((stream) => stream.request_id), ["request-secret", "live-request"]);
});

test("trace comparison reports metric and tool-set differences", () => {
  const left = snapshot("left", {
    status: "completed",
    visible_output: "short",
    events: [delta("left", "tool_call", JSON.stringify([{ id: "one", index: 0, function: { name: "read_file", arguments: "{}" } }]))],
  });
  const right = snapshot("right", {
    status: "completed",
    visible_output: "a longer result",
    events: [
      delta("right", "tool_call", JSON.stringify([{ id: "two", index: 0, function: { name: "read_file", arguments: "{}" } }]), "2026-07-16T10:00:01.000Z"),
      delta("right", "tool_result", JSON.stringify({ call_id: "two", name: "read_file", result: { status: "completed" } }), "2026-07-16T10:00:02.000Z"),
      delta("right", "tool_call", JSON.stringify([{ id: "three", index: 0, function: { name: "search_files", arguments: "{}" } }]), "2026-07-16T10:00:03.000Z"),
    ],
  });
  const comparison = compareLiveStreams(left, right);
  assert.deepEqual(comparison.sharedTools, ["read_file"]);
  assert.deepEqual(comparison.addedTools, ["search_files"]);
  assert.deepEqual(comparison.removedTools, []);
  assert.equal(comparison.deltas.tools, 1);
  assert.equal(comparison.deltas.output, "a longer result".length - "short".length);
});

test("trace explorer exposes request, tool, file and output branches with useful totals", () => {
  const toolChunk = (value) => JSON.stringify([value]);
  const stream = snapshot("request-trace", {
    status: "completed",
    visible_output: "finished",
    events: [
      delta("request-trace", "input", "inspect the source", "2026-07-16T10:00:01.000Z"),
      delta("request-trace", "tool_call", toolChunk({ index: 0, function: { name: "read_file", arguments: '{"path":"C:\\\\work\\\\main.rs"}' } }), "2026-07-16T10:00:02.000Z"),
      delta("request-trace", "content", "finished", "2026-07-16T10:00:03.000Z"),
    ],
  });

  const nodes = liveStreamTraceNodes(stream);
  assert.deepEqual(new Set(nodes.map((node) => node.kind)), new Set(["request", "model", "input", "tool", "file", "output"]));
  assert.equal(nodes.find((node) => node.kind === "file")?.detail, "C:\\work\\main.rs");
  assert.deepEqual(liveStreamSummary(stream), {
    eventCount: 3,
    toolCount: 1,
    fileCount: 1,
    errorCount: 0,
    inputCharacters: 18,
    outputCharacters: 8,
    reasoningCharacters: 0,
  });
});

test("Logs defaults to a connected trace explorer with timeline and cleaned terminal alternatives", () => {
  assert.match(appSource, /useState<LogsWorkspaceView>\("trace"\)/);
  assert.match(appSource, /data-testid="logs-spider-view"/);
  assert.match(appSource, /Exploded request map/);
  assert.match(appSource, /\["timeline", ListTree, "Timeline"\]/);
  assert.match(appSource, /\["compare", Columns3, "Compare"\]/);
  assert.match(appSource, /\["terminal", Terminal, "Terminal"\]/);
  assert.match(appSource, /Reconstructed tools/);
  assert.match(appSource, /call\.durationMs\.toLocaleString/);
  assert.match(appSource, /downloadLiveStreamExport/);
  assert.match(appSource, /LOGS_ARCHIVE_STORAGE_KEY/);
  assert.match(appSource, /data-testid="logs-compare-view"/);
  assert.match(globalStylesSource, /\.ib-trace-explorer[\s\S]*grid-template-columns/);
  assert.match(globalStylesSource, /\.ib-trace-map[\s\S]*background-size: 26px 26px/);
});

test("Logs exposes multi-active state and request-scoped cancellation", () => {
  assert.match(appSource, /activeStreams = streams\.filter/);
  assert.match(appSource, /"Stopping" : "Stop selected"/);
  assert.match(appSource, /api\.stopGenerationRequest\(requestId\)/);
  assert.match(tauriSource, /invoke<boolean>\("stop_generation_request", \{ requestId \}\)/);
  assert.match(globalStylesSource, /\.ib-logs-tool-button\.is-danger/);
});

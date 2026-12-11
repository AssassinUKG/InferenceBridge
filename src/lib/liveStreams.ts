import type { LiveStreamDelta, LiveStreamEvent, LiveStreamSnapshot } from "./types";

export const LIVE_STREAM_EVENT_LIMIT = 500;
export const LIVE_STREAM_HISTORY_LIMIT = 30;
export const LIVE_STREAM_ARCHIVE_VERSION = 1;
export const LIVE_STREAM_ARCHIVE_LIMIT = 30;

function eventKey(event: LiveStreamEvent) {
  return `${event.timestamp}\u0000${event.kind}\u0000${event.text}`;
}

function richerText(current: string, incoming: string) {
  return incoming.length >= current.length ? incoming : current;
}

function isTerminalStatus(status: string) {
  return !isLiveStreamRunningStatus(status);
}

function reconciledStatus(current: string, incoming: string) {
  // A slow status poll must not turn a request that already completed locally
  // back into a running request. A terminal incoming status is authoritative.
  if (isTerminalStatus(current) && !isTerminalStatus(incoming)) return current;
  return incoming;
}

export function isLiveStreamRunningStatus(status: string) {
  const normalized = status.trim().toLowerCase();
  return normalized === "running" || normalized.startsWith("streaming");
}

export function liveStreamHasDelta(stream: LiveStreamSnapshot, delta: LiveStreamDelta) {
  // Events are kept in timestamp order (deltas append in arrival order and
  // reconciliation sorts), so scan backwards and stop at the first strictly
  // older event. A new delta is normally checked against one event: O(1)
  // per delta instead of building up to LIVE_STREAM_EVENT_LIMIT key strings.
  const { events } = stream;
  for (let index = events.length - 1; index >= 0; index -= 1) {
    const event = events[index];
    if (event.timestamp < delta.timestamp) return false;
    if (event.timestamp === delta.timestamp && event.kind === delta.kind && event.text === delta.text) {
      return true;
    }
  }
  return false;
}

export function appendLiveStreamDelta(
  stream: LiveStreamSnapshot,
  delta: LiveStreamDelta,
): LiveStreamSnapshot {
  if (liveStreamHasDelta(stream, delta)) return stream;

  return {
    ...stream,
    raw_output:
      delta.kind === "raw" || delta.kind === "error"
        ? stream.raw_output + delta.text
        : stream.raw_output,
    visible_output:
      delta.kind === "content_replace"
        ? delta.text
        : delta.kind === "content" ? stream.visible_output + delta.text : stream.visible_output,
    reasoning_output:
      delta.kind === "reasoning"
        ? stream.reasoning_output + delta.text
        : stream.reasoning_output,
    events: [...stream.events, delta].slice(-LIVE_STREAM_EVENT_LIMIT),
  };
}

export function reconcileLiveStream(
  current: LiveStreamSnapshot,
  incoming: LiveStreamSnapshot,
): LiveStreamSnapshot {
  if (current.request_id !== incoming.request_id) return incoming;

  const events = [...current.events];
  const seen = new Set(events.map(eventKey));
  for (const event of incoming.events) {
    const key = eventKey(event);
    if (!seen.has(key)) {
      seen.add(key);
      events.push(event);
    }
  }
  events.sort((a, b) => a.timestamp.localeCompare(b.timestamp));

  return {
    ...incoming,
    status: reconciledStatus(current.status, incoming.status),
    raw_output: richerText(current.raw_output, incoming.raw_output),
    visible_output: richerText(current.visible_output, incoming.visible_output),
    reasoning_output: richerText(current.reasoning_output, incoming.reasoning_output),
    request_data: incoming.request_data ?? current.request_data,
    events: events.slice(-LIVE_STREAM_EVENT_LIMIT),
  };
}

export function upsertLiveStream(
  current: LiveStreamSnapshot[],
  incoming: LiveStreamSnapshot,
): LiveStreamSnapshot[] {
  const index = current.findIndex((stream) => stream.request_id === incoming.request_id);
  if (index < 0) {
    return [...current, incoming].slice(-LIVE_STREAM_HISTORY_LIMIT);
  }

  const next = [...current];
  next[index] = reconcileLiveStream(current[index], incoming);
  return next;
}

export function reconcileLiveStreams(
  current: LiveStreamSnapshot[],
  incoming: LiveStreamSnapshot[],
) {
  let next = current;
  for (const stream of incoming) {
    next = upsertLiveStream(next, stream);
  }
  return next.slice(-LIVE_STREAM_HISTORY_LIMIT);
}

export function applyLiveStreamDelta(
  current: LiveStreamSnapshot[],
  delta: LiveStreamDelta,
) {
  return current.map((stream) =>
    stream.request_id === delta.request_id
      ? appendLiveStreamDelta(stream, delta)
      : stream,
  );
}

export function activeLiveStream(streams: LiveStreamSnapshot[]) {
  let active: LiveStreamSnapshot | null = null;
  let activeTime = Number.NEGATIVE_INFINITY;

  for (const stream of streams) {
    if (!isLiveStreamRunningStatus(stream.status)) continue;
    const parsed = Date.parse(stream.started_at);
    const started = Number.isNaN(parsed) ? 0 : parsed;
    if (!active || started >= activeTime) {
      active = stream;
      activeTime = started;
    }
  }

  return active;
}

export function pinLiveStream(
  streams: LiveStreamSnapshot[],
  stream: LiveStreamSnapshot | null,
) {
  if (!stream) return streams;
  const index = streams.findIndex((entry) => entry.request_id === stream.request_id);
  if (index <= 0) return streams;
  return [streams[index], ...streams.slice(0, index), ...streams.slice(index + 1)];
}

export function tailLiveStream(
  streams: LiveStreamSnapshot[],
  stream: LiveStreamSnapshot | null,
) {
  if (!stream) return streams;
  const index = streams.findIndex((entry) => entry.request_id === stream.request_id);
  if (index < 0 || index === streams.length - 1) return streams;
  return [...streams.slice(0, index), ...streams.slice(index + 1), streams[index]];
}

export type LiveStreamLogLevel = "INFO" | "LIVE" | "ERROR";

export type LiveStreamTerminalKind = "INPUT" | "OUTPUT" | "THINK" | "TOOL" | "ERROR";

export interface LiveStreamTerminalRow {
  timestamp: string;
  kind: LiveStreamTerminalKind;
  source: string;
  direction: "->" | "<-";
  message: string;
}

export type LiveStreamTraceKind =
  | "request"
  | "model"
  | "input"
  | "reasoning"
  | "tool"
  | "result"
  | "file"
  | "output"
  | "error";

export interface LiveStreamToolCall {
  id: string;
  name: string;
  argumentsText: string;
  argumentsValue: unknown;
  paths: string[];
  timestamp: string;
  executionStartedAt: string | null;
  completedAt: string | null;
  durationMs: number | null;
  status: "requested" | "running" | "completed" | "failed";
  resultText: string;
  resultValue: unknown;
}

export interface LiveStreamTraceNode {
  id: string;
  parentId: string | null;
  kind: LiveStreamTraceKind;
  label: string;
  detail: string;
  timestamp: string;
  count: number;
}

export interface LiveStreamSummary {
  eventCount: number;
  toolCount: number;
  fileCount: number;
  errorCount: number;
  inputCharacters: number;
  outputCharacters: number;
  reasoningCharacters: number;
}

export interface LiveStreamComparison {
  left: LiveStreamSummary;
  right: LiveStreamSummary;
  deltas: Record<"events" | "tools" | "files" | "errors" | "output" | "reasoning", number>;
  sharedTools: string[];
  addedTools: string[];
  removedTools: string[];
}

export function liveStreamLogLevel(status: string): LiveStreamLogLevel {
  if (isLiveStreamRunningStatus(status)) return "LIVE";
  return status.trim().toLowerCase() === "error" ? "ERROR" : "INFO";
}

export function liveStreamLogSource(source: string) {
  const normalized = source.trim();
  return normalized ? normalized.toUpperCase() : "UNKNOWN";
}

export function liveStreamInputText(stream: LiveStreamSnapshot) {
  return stream.events
    .filter((event) => event.kind === "input")
    .map((event) => event.text.trim())
    .filter(Boolean)
    .join("\n");
}

function terminalLines(text: string) {
  return text
    .replace(/\r\n/g, "\n")
    .split("\n")
    .map((line) => line.trimEnd())
    .filter((line) => line.trim().length > 0);
}

function safeJsonValue(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    return null;
  }
}

function collectPathValues(value: unknown, paths: Set<string>, key = "") {
  if (typeof value === "string") {
    const likelyPathKey = /(?:path|file|folder|directory|cwd|root)$/i.test(key);
    const looksLikePath = /^(?:[a-z]:\\|\\\\|\/)|[\\/]/i.test(value);
    if ((likelyPathKey || looksLikePath) && value.trim()) paths.add(value.trim());
    return;
  }
  if (Array.isArray(value)) {
    value.forEach((item) => collectPathValues(item, paths, key));
    return;
  }
  if (!value || typeof value !== "object") return;
  Object.entries(value as Record<string, unknown>).forEach(([childKey, child]) => {
    collectPathValues(child, paths, childKey);
  });
}

function compactText(text: string, limit = 180) {
  const normalized = text.replace(/\s+/g, " ").trim();
  return normalized.length > limit ? `${normalized.slice(0, limit - 1)}…` : normalized;
}

export function liveStreamToolCalls(stream: LiveStreamSnapshot): LiveStreamToolCall[] {
  type PendingCall = {
    id: string;
    name: string;
    argumentsText: string;
    timestamp: string;
    executionStartedAt: string | null;
    completedAt: string | null;
    durationMs: number | null;
    status: LiveStreamToolCall["status"];
    resultText: string;
    resultValue: unknown;
  };
  const calls: PendingCall[] = [];
  const activeByIndex = new Map<string, PendingCall>();
  const newCall = (timestamp: string, id = "") => {
    const call: PendingCall = {
      id: id || `tool-${calls.length}`,
      name: "",
      argumentsText: "",
      timestamp,
      executionStartedAt: null,
      completedAt: null,
      durationMs: null,
      status: "requested",
      resultText: "",
      resultValue: null,
    };
    calls.push(call);
    return call;
  };

  for (const event of stream.events) {
    if (event.kind === "tool_call") {
      const parsed = safeJsonValue(event.text);
      const chunks = Array.isArray(parsed) ? parsed : parsed && typeof parsed === "object" ? [parsed] : [];
      chunks.forEach((chunk, position) => {
        const item = chunk as {
          id?: unknown;
          index?: unknown;
          name?: unknown;
          arguments?: unknown;
          function?: { name?: unknown; arguments?: unknown };
        };
        const key = String(item.index ?? position);
        const incomingId = typeof item.id === "string" ? item.id : "";
        let current = activeByIndex.get(key);
        if (!current || current.completedAt || (incomingId && current.id !== incomingId && !current.id.startsWith("tool-"))) {
          current = newCall(event.timestamp, incomingId);
          activeByIndex.set(key, current);
        }
        const name = item.function?.name ?? item.name;
        const argumentsChunk = item.function?.arguments ?? item.arguments;
        if (incomingId) current.id = incomingId;
        if (typeof name === "string" && name) {
          current.name = current.name && !name.startsWith(current.name)
            ? `${current.name}${name}`
            : name;
        }
        if (typeof argumentsChunk === "string") current.argumentsText += argumentsChunk;
        else if (argumentsChunk != null) current.argumentsText += JSON.stringify(argumentsChunk);
      });
      continue;
    }

    if (event.kind !== "tool_start" && event.kind !== "tool_result") continue;
    const parsed = safeJsonValue(event.text);
    const envelope = parsed && typeof parsed === "object"
      ? parsed as Record<string, unknown>
      : {};
    const callId = typeof envelope.call_id === "string" ? envelope.call_id : "";
    const name = typeof envelope.name === "string" ? envelope.name : "";
    let call = [...calls].reverse().find((candidate) =>
      (callId && candidate.id === callId) ||
      (!callId && name && candidate.name === name && !candidate.completedAt)
    );
    if (!call) call = newCall(event.timestamp, callId);
    if (name) call.name = name;

    if (event.kind === "tool_start") {
      call.executionStartedAt = event.timestamp;
      call.status = "running";
      continue;
    }

    call.completedAt = event.timestamp;
    call.durationMs = typeof envelope.duration_ms === "number" && Number.isFinite(envelope.duration_ms)
      ? envelope.duration_ms
      : call.executionStartedAt
        ? Math.max(0, Date.parse(event.timestamp) - Date.parse(call.executionStartedAt))
        : null;
    call.resultValue = Object.prototype.hasOwnProperty.call(envelope, "result")
      ? envelope.result
      : parsed ?? event.text;
    call.resultText = typeof call.resultValue === "string"
      ? call.resultValue
      : JSON.stringify(call.resultValue, null, 2);
    const resultRecord = call.resultValue && typeof call.resultValue === "object"
      ? call.resultValue as Record<string, unknown>
      : {};
    const resultStatus = String(resultRecord.status ?? envelope.status ?? "completed").toLowerCase();
    call.status = /(?:fail|error|reject|cancel)/.test(resultStatus) ? "failed" : "completed";
    activeByIndex.forEach((candidate, key) => {
      if (candidate === call) activeByIndex.delete(key);
    });
  }

  return calls.map((call, index) => {
    const argumentsValue = safeJsonValue(call.argumentsText);
    const paths = new Set<string>();
    collectPathValues(argumentsValue, paths);
    return {
      ...call,
      id: call.id || `tool-${index}`,
      name: call.name || "tool call",
      argumentsValue,
      paths: [...paths],
    };
  });
}

export function formatLiveToolCall(call: LiveStreamToolCall) {
  const detail = call.argumentsValue == null
    ? compactText(call.argumentsText || "no arguments")
    : compactText(JSON.stringify(call.argumentsValue));
  return `${call.name}${detail ? ` ${detail}` : ""}`;
}

export function liveStreamSummary(stream: LiveStreamSnapshot): LiveStreamSummary {
  const archiveMetadata = stream.events.find((event) => event.kind === "archive_meta");
  const archived = archiveMetadata ? safeJsonValue(archiveMetadata.text) : null;
  const archivedSummary = archived && typeof archived === "object"
    ? (archived as { summary?: Partial<LiveStreamSummary> }).summary
    : null;
  if (archivedSummary && [
    archivedSummary.eventCount,
    archivedSummary.toolCount,
    archivedSummary.fileCount,
    archivedSummary.errorCount,
    archivedSummary.inputCharacters,
    archivedSummary.outputCharacters,
    archivedSummary.reasoningCharacters,
  ].every((value) => typeof value === "number" && Number.isFinite(value))) {
    return archivedSummary as LiveStreamSummary;
  }
  const tools = liveStreamToolCalls(stream);
  return {
    eventCount: stream.events.length,
    toolCount: tools.length,
    fileCount: new Set(tools.flatMap((call) => call.paths)).size,
    errorCount: stream.events.filter((event) => event.kind === "error").length +
      tools.filter((call) => call.status === "failed").length +
      (stream.status.trim().toLowerCase() === "error" ? 1 : 0),
    inputCharacters: liveStreamInputText(stream).length,
    outputCharacters: stream.visible_output.length || stream.events
      .filter((event) => event.kind === "content_buffered")
      .reduce((total, event) => total + event.text.length, 0),
    reasoningCharacters: stream.reasoning_output.length,
  };
}

function redactedText(label: string, text: string) {
  return `[redacted ${label} · ${text.length.toLocaleString()} chars]`;
}

function redactStructuredValue(value: unknown, key = ""): unknown {
  if (typeof value === "string") {
    if (/^(?:status|state|type)$/i.test(key) && value.length <= 40) return value;
    return redactedText("string", value);
  }
  if (typeof value === "number" || typeof value === "boolean" || value == null) return value;
  if (Array.isArray(value)) return value.map((item) => redactStructuredValue(item, key));
  if (typeof value !== "object") return `[redacted ${typeof value}]`;
  return Object.fromEntries(Object.entries(value as Record<string, unknown>)
    .map(([childKey, child]) => [childKey, redactStructuredValue(child, childKey)]));
}

export function isRedactedLiveStreamArchive(stream: LiveStreamSnapshot) {
  return stream.events.some((event) => event.kind === "archive_meta");
}

export function redactLiveStreamForArchive(stream: LiveStreamSnapshot): LiveStreamSnapshot {
  if (isRedactedLiveStreamArchive(stream)) return stream;
  const summary = liveStreamSummary(stream);
  const events: LiveStreamEvent[] = [{
    timestamp: stream.started_at,
    kind: "archive_meta",
    text: JSON.stringify({ version: LIVE_STREAM_ARCHIVE_VERSION, summary }),
  }];
  const input = liveStreamInputText(stream);
  if (input) events.push({ timestamp: stream.events.find((event) => event.kind === "input")?.timestamp ?? stream.started_at, kind: "input", text: redactedText("prompt", input) });
  for (const [index, call] of liveStreamToolCalls(stream).entries()) {
    events.push({
      timestamp: call.timestamp,
      kind: "tool_call",
      text: JSON.stringify([{
        id: call.id,
        index,
        function: {
          name: call.name,
          arguments: JSON.stringify(redactStructuredValue(call.argumentsValue ?? call.argumentsText)),
        },
      }]),
    });
    if (call.executionStartedAt) {
      events.push({ timestamp: call.executionStartedAt, kind: "tool_start", text: JSON.stringify({ call_id: call.id, name: call.name }) });
    }
    if (call.completedAt) {
      events.push({
        timestamp: call.completedAt,
        kind: "tool_result",
        text: JSON.stringify({
          call_id: call.id,
          name: call.name,
          duration_ms: call.durationMs,
          result: redactStructuredValue(call.resultValue),
          status: call.status,
        }),
      });
    }
  }
  if (stream.reasoning_output) {
    events.push({ timestamp: stream.events.find((event) => event.kind === "reasoning")?.timestamp ?? stream.started_at, kind: "reasoning", text: redactedText("reasoning", stream.reasoning_output) });
  }
  if (stream.visible_output) {
    events.push({ timestamp: stream.events.find((event) => event.kind === "content")?.timestamp ?? stream.started_at, kind: "content", text: redactedText("output", stream.visible_output) });
  }
  stream.events.filter((event) => event.kind === "error").forEach((event) => {
    events.push({ ...event, text: redactedText("error", event.text) });
  });
  events.sort((left, right) => left.timestamp.localeCompare(right.timestamp));
  return {
    ...stream,
    raw_output: "",
    visible_output: stream.visible_output ? redactedText("output", stream.visible_output) : "",
    reasoning_output: stream.reasoning_output ? redactedText("reasoning", stream.reasoning_output) : "",
    request_data: null,
    events,
  };
}

export function parseLiveStreamArchive(raw: string | null): LiveStreamSnapshot[] {
  if (!raw) return [];
  try {
    const parsed = JSON.parse(raw) as { version?: unknown; streams?: unknown };
    if (parsed.version !== LIVE_STREAM_ARCHIVE_VERSION || !Array.isArray(parsed.streams)) return [];
    return parsed.streams.filter((stream): stream is LiveStreamSnapshot => {
      if (!stream || typeof stream !== "object") return false;
      const candidate = stream as Partial<LiveStreamSnapshot>;
      return typeof candidate.request_id === "string" &&
        typeof candidate.source === "string" &&
        typeof candidate.model === "string" &&
        typeof candidate.started_at === "string" &&
        typeof candidate.status === "string" &&
        typeof candidate.raw_output === "string" &&
        typeof candidate.visible_output === "string" &&
        typeof candidate.reasoning_output === "string" &&
        Array.isArray(candidate.events);
    }).slice(-LIVE_STREAM_ARCHIVE_LIMIT);
  } catch {
    return [];
  }
}

export function mergeLiveStreamArchive(
  archived: LiveStreamSnapshot[],
  live: LiveStreamSnapshot[],
) {
  const liveIds = new Set(live.map((stream) => stream.request_id));
  return [...archived.filter((stream) => !liveIds.has(stream.request_id)), ...live]
    .slice(-LIVE_STREAM_HISTORY_LIMIT);
}

export function compareLiveStreams(leftStream: LiveStreamSnapshot, rightStream: LiveStreamSnapshot): LiveStreamComparison {
  const left = liveStreamSummary(leftStream);
  const right = liveStreamSummary(rightStream);
  const leftTools = new Set(liveStreamToolCalls(leftStream).map((call) => call.name));
  const rightTools = new Set(liveStreamToolCalls(rightStream).map((call) => call.name));
  return {
    left,
    right,
    deltas: {
      events: right.eventCount - left.eventCount,
      tools: right.toolCount - left.toolCount,
      files: right.fileCount - left.fileCount,
      errors: right.errorCount - left.errorCount,
      output: right.outputCharacters - left.outputCharacters,
      reasoning: right.reasoningCharacters - left.reasoningCharacters,
    },
    sharedTools: [...leftTools].filter((name) => rightTools.has(name)).sort(),
    addedTools: [...rightTools].filter((name) => !leftTools.has(name)).sort(),
    removedTools: [...leftTools].filter((name) => !rightTools.has(name)).sort(),
  };
}

export function liveStreamTraceNodes(stream: LiveStreamSnapshot): LiveStreamTraceNode[] {
  const rootId = `request:${stream.request_id}`;
  const nodes: LiveStreamTraceNode[] = [{
    id: rootId,
    parentId: null,
    kind: "request",
    label: "Request",
    detail: stream.request_id,
    timestamp: stream.started_at,
    count: stream.events.length,
  }, {
    id: `${rootId}:model`,
    parentId: rootId,
    kind: "model",
    label: stream.model || "Unknown model",
    detail: `${liveStreamLogSource(stream.source)} · ${stream.status}`,
    timestamp: stream.started_at,
    count: 1,
  }];
  const input = liveStreamInputText(stream);
  if (input) {
    nodes.push({
      id: `${rootId}:input`, parentId: rootId, kind: "input", label: "Prompt",
      detail: compactText(input), timestamp: stream.events.find((event) => event.kind === "input")?.timestamp ?? stream.started_at,
      count: input.length,
    });
  }
  if (stream.reasoning_output.trim()) {
    nodes.push({
      id: `${rootId}:reasoning`, parentId: rootId, kind: "reasoning", label: "Reasoning",
      detail: compactText(stream.reasoning_output), timestamp: stream.events.find((event) => event.kind === "reasoning")?.timestamp ?? stream.started_at,
      count: stream.reasoning_output.length,
    });
  }
  liveStreamToolCalls(stream).forEach((call, toolIndex) => {
    const toolId = `${rootId}:tool:${toolIndex}`;
    nodes.push({
      id: toolId, parentId: rootId, kind: "tool", label: call.name,
      detail: formatLiveToolCall(call), timestamp: call.timestamp, count: 1,
    });
    call.paths.slice(0, 8).forEach((path, pathIndex) => {
      nodes.push({
        id: `${toolId}:file:${pathIndex}`, parentId: toolId, kind: "file", label: path.split(/[\\/]/).filter(Boolean).at(-1) ?? path,
        detail: path, timestamp: call.timestamp, count: 1,
      });
    });
    if (call.completedAt || call.resultText) {
      nodes.push({
        id: `${toolId}:result`, parentId: toolId, kind: call.status === "failed" ? "error" : "result",
        label: call.status === "failed" ? "Failed" : "Completed",
        detail: compactText(call.resultText || call.status), timestamp: call.completedAt ?? call.timestamp,
        count: call.durationMs ?? 1,
      });
    }
  });
  if (stream.visible_output.trim()) {
    nodes.push({
      id: `${rootId}:output`, parentId: rootId, kind: "output", label: "Visible output",
      detail: compactText(stream.visible_output), timestamp: stream.events.find((event) => event.kind === "content")?.timestamp ?? stream.started_at,
      count: stream.visible_output.length,
    });
  }
  const errors = stream.events.filter((event) => event.kind === "error");
  errors.forEach((event, index) => {
    nodes.push({
      id: `${rootId}:error:${index}`, parentId: rootId, kind: "error", label: "Error",
      detail: compactText(event.text), timestamp: event.timestamp, count: 1,
    });
  });
  return nodes;
}

export function liveStreamTerminalRows(stream: LiveStreamSnapshot): LiveStreamTerminalRow[] {
  const rows: Array<LiveStreamTerminalRow & { order: number }> = [];
  let order = 0;
  const pushLines = (
    timestamp: string,
    kind: LiveStreamTerminalKind,
    source: string,
    direction: "->" | "<-",
    text: string,
  ) => {
    for (const message of terminalLines(text)) {
      rows.push({ timestamp, kind, source, direction, message, order });
      order += 1;
    }
  };

  for (const event of stream.events) {
    if (event.kind === "input") {
      pushLines(event.timestamp, "INPUT", "USER", "->", event.text);
    } else if (event.kind === "error") {
      pushLines(event.timestamp, "ERROR", "RUNTIME", "<-", event.text);
    }
  }

  for (const call of liveStreamToolCalls(stream)) {
    pushLines(call.timestamp, "TOOL", "MODEL", "->", formatLiveToolCall(call));
    if (call.resultText) {
      const duration = call.durationMs == null ? "" : ` · ${call.durationMs.toLocaleString()} ms`;
      pushLines(
        call.completedAt ?? call.timestamp,
        call.status === "failed" ? "ERROR" : "TOOL",
        call.name.toUpperCase(),
        "<-",
        `${call.status}${duration} ${compactText(call.resultText, 500)}`,
      );
    }
  }

  const reasoning = stream.reasoning_output.trim();
  if (reasoning) {
    const timestamp = stream.events.find((event) => event.kind === "reasoning")?.timestamp
      ?? stream.started_at;
    pushLines(timestamp, "THINK", "MODEL", "<-", reasoning);
  }

  const bufferedOutput = stream.events
    .filter((event) => event.kind === "content_buffered")
    .map((event) => event.text)
    .join("");
  const visibleOutput = stream.visible_output.trim() || bufferedOutput.trim();
  if (visibleOutput) {
    const timestamp = stream.events.find((event) =>
      event.kind === "content" || event.kind === "content_buffered"
    )?.timestamp ?? stream.started_at;
    pushLines(timestamp, "OUTPUT", "MODEL", "<-", visibleOutput);
  }

  if (stream.status.trim().toLowerCase() === "error" && !rows.some((row) => row.kind === "ERROR")) {
    pushLines(
      stream.events.at(-1)?.timestamp ?? stream.started_at,
      "ERROR",
      "RUNTIME",
      "<-",
      stream.raw_output || "Generation failed without an error message.",
    );
  }

  return rows
    .sort((left, right) => {
      const timestampOrder = left.timestamp.localeCompare(right.timestamp);
      return timestampOrder === 0 ? left.order - right.order : timestampOrder;
    })
    .map(({ order: _order, ...row }) => row);
}

export function formatLiveStreamTranscript(
  input: string,
  output: string,
  outputLabel: "OUTPUT" | "RAW OUTPUT" | "REASONING" = "OUTPUT",
) {
  const blocks: string[] = [];
  if (input.trim()) blocks.push(`[INPUT]\n${input.trim()}`);
  if (output.trim()) blocks.push(`[${outputLabel}]\n${output.trim()}`);
  return blocks.join("\n\n");
}

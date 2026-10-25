import assert from "node:assert/strict";
import test from "node:test";

import {
  applyBenchmarkDeletion,
  retainExpandedBenchmarkRows,
  summarizeBenchmarkComparisons,
} from "../src/lib/benchmarkData.ts";

test("benchmark comparison keeps speed separate and penalizes missing quality results", () => {
  const row = (modelKey, testId, score, decodeTokensPerSecond = null) => ({
    modelKey, label: modelKey, cohortKey: "35K::agent::mtp-off", testId, score, decodeTokensPerSecond,
  });
  const comparison = summarizeBenchmarkComparisons([
    row("fast", "coding", 0.8), row("fast", "tool_single", null),
    row("fast", "decode", 1, 120), row("fast", "chat", 1, 80),
    row("steady", "coding", 0.8), row("steady", "tool_single", 0.9),
    row("steady", "decode", 0.2, 40),
  ]);
  assert.equal(comparison[0].label, "steady");
  assert.ok(Math.abs(comparison[0].composite - 0.85) < 1e-10);
  assert.equal(comparison[1].composite, 0.4);
  assert.equal(comparison[1].decode, 100);
  assert.equal(comparison[1].expectedTests, 2);
  assert.equal(summarizeBenchmarkComparisons([row("speed-only", "decode", 1, 100)])[0].expectedTests, 0);
});

const state = () => ({
  results: [{ id: "result-1" }, { id: "result-2" }],
  history: [{ id: "run-1" }, { id: "run-2" }],
});

test("deletes one current result without changing saved run history", () => {
  assert.deepEqual(
    applyBenchmarkDeletion(state(), { scope: "result", id: "result-1" }),
    {
      results: [{ id: "result-2" }],
      history: [{ id: "run-1" }, { id: "run-2" }],
    },
  );
});

test("clears current results without clearing history", () => {
  const next = applyBenchmarkDeletion(state(), { scope: "current-results" });
  assert.deepEqual(next.results, []);
  assert.deepEqual(next.history, [{ id: "run-1" }, { id: "run-2" }]);
});

test("deletes one saved run without changing current results", () => {
  assert.deepEqual(
    applyBenchmarkDeletion(state(), { scope: "history-run", id: "run-2" }),
    {
      results: [{ id: "result-1" }, { id: "result-2" }],
      history: [{ id: "run-1" }],
    },
  );
});

test("clears history independently", () => {
  const next = applyBenchmarkDeletion(state(), { scope: "history" });
  assert.deepEqual(next.results, [{ id: "result-1" }, { id: "result-2" }]);
  assert.deepEqual(next.history, []);
});

test("clears all benchmark records while leaving unrelated state out of scope", () => {
  assert.deepEqual(applyBenchmarkDeletion(state(), { scope: "all" }), {
    results: [],
    history: [],
  });
});

test("missing record deletion is idempotent", () => {
  assert.deepEqual(
    applyBenchmarkDeletion(state(), { scope: "result", id: "missing" }),
    state(),
  );
});

test("expanded row state is pruned after result deletion", () => {
  assert.deepEqual(
    retainExpandedBenchmarkRows(
      { "result-1": true, "result-2": true, collapsed: false },
      new Set(["result-2"]),
    ),
    { "result-2": true },
  );
});

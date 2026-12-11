import assert from "node:assert/strict";
import test from "node:test";
import { QUALITY_CASES, scoreQualityAnswers, summarizeQualityChecks } from "../src/lib/benchmarkQuality.ts";
import { ADVANCED_BENCHMARK_CASES, scoreAdvancedChecks, summarizeAdvancedChecks } from "../src/lib/benchmarkAdvanced.ts";

import {
  applyBenchmarkDeletion,
  retainExpandedBenchmarkRows,
  summarizeBenchmarkComparisons,
  packBenchmarkPrompts,
  unpackBenchmarkPrompts,
} from "../src/lib/benchmarkData.ts";

test("quality percentages require four scored cases and use exact answers only", () => {
  const answers = QUALITY_CASES[0].answers;
  assert.equal(scoreQualityAnswers('<think>reasoning</think>\n["ava","no",365]', answers).score, 1);
  assert.equal(scoreQualityAnswers('["ava","no","365"]', answers).score, 2 / 3);
  assert.equal(scoreQualityAnswers('The answers are ["ava","no",365]', answers).score, 0);
  const rows = QUALITY_CASES.map((test, index) => ({
    modelKey: "test.gguf", model: "Test", context: 8192, testId: test.id, status: "passed", score: index === 0 ? 2 / 3 : 1,
  }));
  const error = { ...rows[0], status: "failed", score: null };
  assert.equal(summarizeQualityChecks([error, ...rows.slice(1)])[0].percent, null);
  assert.equal(summarizeQualityChecks([error, ...rows.slice(1)])[0].checked, 9);
  assert.equal(summarizeQualityChecks(rows)[0].percent, 92);
});

test("advanced results count executable tests and workflow checks without awarding missing grades", () => {
  const checks = count => Array.from({ length: 8 }, (_, index) => ({ name: `check ${index}`, passed: index < count }));
  const rows = ADVANCED_BENCHMARK_CASES.map(test => ({
    modelKey: "test.gguf", model: "Test", context: 8192, testId: test.id, checks: checks(test.kind === "coding" ? 8 : 4),
  }));
  assert.equal(scoreAdvancedChecks(checks(4)).score, .5);
  const [score] = summarizeAdvancedChecks(rows);
  assert.equal(score.percent, 75);
  assert.deepEqual(score.coding, { passed: 24, total: 24, checked: 24 });
  assert.deepEqual(score.agent, { passed: 12, total: 24, checked: 24 });
  const [incomplete] = summarizeAdvancedChecks(rows.slice(1));
  assert.equal(incomplete.percent, null);
  assert.equal(incomplete.checked, 40);
});

test("full sweeps store repeated context prompts once and restore exact prompts across history", () => {
  const prompt = "long-context report\n".repeat(10000);
  const row = { id: "trial", stats: { prompt, response: "ALPHA", completion_tokens: 3 } };
  const data = { version: 1, results: [row, { ...row, id: "trial-2" }], history: [{ id: "run", results: [row] }] };
  const packed = packBenchmarkPrompts(data);
  assert.equal(packed.promptTable.length, 1);
  assert.ok(JSON.stringify(packed).length < JSON.stringify(data).length / 2);
  assert.deepEqual(unpackBenchmarkPrompts(JSON.parse(JSON.stringify(packed))), data);
  assert.deepEqual(unpackBenchmarkPrompts(data), data, "old histories still load");
  assert.equal(data.results[0].stats.prompt, prompt, "export/live data remains complete");
  assert.throws(() => unpackBenchmarkPrompts({ version: 1, promptTable: [], results: [{ stats: {}, promptIndex: 3 }], history: [] }), /Invalid benchmark prompt reference/);
});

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

import assert from "node:assert/strict";
import test from "node:test";
import { percentile, summarizeTuningTrials } from "../src/lib/benchmarkTuning.ts";

const trial = (overrides = {}) => ({ id: "trial", modelKey: "rvn", modelLabel: "RVN", contextSize: 8192,
  settingsKey: "fp16-mtp3", settingsLabel: "FP16 MTP3", testId: "coding", repetitions: 3,
  score: 1, status: "passed", decode: 100, ttft: 200, prefill: 1200, ...overrides });

test("settings ranking uses median speed and p95 latency instead of a lucky best trial", () => {
  const values = [80, 81, 200];
  const rows = values.map((decode, i) => trial({ testId: "decode", decode, ttft: [100, 200, 500][i] }));
  const [summary] = summarizeTuningTrials(rows);
  assert.equal(summary.medianDecode, 81);
  assert.equal(summary.p95Ttft, 470);
  assert.equal(summary.eligible, false, "speed-only tests do not prove quality");
  assert.equal(percentile([NaN, Infinity], 0.5), null);
  assert.equal(summarizeTuningTrials([trial({ testId: "decode", ttft: 0, repetitions: 1 })])[0].medianTtft, 0);
});

test("missing repetitions and failed quality trials cannot win over complete quality", () => {
  const rows = [trial(), trial(), trial(),
    trial({ testId: "decode" }), trial({ testId: "decode" }), trial({ testId: "decode" }),
    trial({ settingsKey: "fast", testId: "decode", decode: 180 }), trial({ settingsKey: "fast", status: "failed", score: null })];
  const summaries = summarizeTuningTrials(rows);
  assert.equal(summaries[0].settingsKey, "fp16-mtp3");
  assert.equal(summaries[0].eligible, true);
  assert.equal(summaries[1].eligible, false);
  assert.ok(summaries[1].coverage < 1);
  assert.equal(summaries[1].qualityScore, 0);
});

test("model and context cohorts stay separate and report limited repeated evidence", () => {
  const rows = [trial({ repetitions: 1 }), trial({ modelKey: "other", modelLabel: "Other", contextSize: 32768, repetitions: 1 })];
  const summaries = summarizeTuningTrials(rows);
  assert.equal(summaries.length, 2);
  assert.ok(summaries.every(row => row.minimumRepeats === 1));
});

test("skipped trials do not count as measured repeats, coverage or evidence for a saved default", () => {
  const rows = [trial(), trial({ status: "skipped", score: null }), trial({ status: "skipped", score: null })];
  const [summary] = summarizeTuningTrials(rows);
  assert.equal(summary.trials, 1);
  assert.equal(summary.minimumRepeats, 1);
  assert.equal(summary.skipped, 2);
  assert.equal(summary.coverage, 1 / 3);
  assert.equal(summary.eligible, false);
});

test("a cancelled sweep cannot promote partial evidence before unstarted quality cases appear", () => {
  const [summary] = summarizeTuningTrials([trial({ repetitions: 1, expectedTestIds: ["coding", "context_recall", "decode_controlled"] })]);
  assert.equal(summary.qualityTests, 2);
  assert.equal(summary.coverage, 0.5);
  assert.equal(summary.minimumRepeats, 0);
  assert.equal(summary.eligible, false);
});

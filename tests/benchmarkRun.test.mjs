import assert from "node:assert/strict";
import test from "node:test";
import { pauseActiveTrial, buildBenchmarkRunPlan, remainingBenchmarkTrials, recoverInterruptedBenchmarkRows, BENCHMARK_SUITE_VERSION } from "../src/lib/benchmarkRun.ts";
import { benchmarkCombinationCount } from "../src/lib/benchmarkMatrix.ts";

test("pause between trials sends no cancellation", async () => {
  assert.equal(await pauseActiveTrial(() => null, () => assert.fail("unexpected cancellation")), true);
});

test("pause retries only the original job, revision and trial during admission", async () => {
  const active = { job: "run", revision: 9, trial: "first" };
  const calls = [];
  await pauseActiveTrial(() => active, async (...args) => {
    calls.push(args);
    return calls.length === 2;
  });
  assert.deepEqual(calls, [["run", 9, "first"], ["run", 9, "first"]]);
});

test("a late pause never cancels a newer trial", async () => {
  let active = { job: "run", revision: 9, trial: "first" };
  let count = 0;
  await pauseActiveTrial(() => active, async () => {
    count++;
    active = { job: "run", revision: 10, trial: "next" };
    return false;
  });
  assert.equal(count, 1);
});

const options = () => ({ runKey: "run-1", models: [
  { filename: "rvn.gguf", supports_mtp: true, supports_vision: true, mmproj_available: true, max_context_window: 32768 },
  { filename: "plain.gguf", supports_mtp: false, supports_vision: false, max_context_window: 8192 },
], contexts: [8192,16384,32768], tests: [
  { id: "decode_controlled", maxTokens: 512, prompt: "copy exactly" },
  { id: "vision", execution: "vision", maxTokens: 48, prompt: "red?" },
  { id: "context_recall", maxTokens: 120, prompt: context => `Recall at ${context}` },
], samplingIds: ["deterministic","coding"], runtimeIds: ["off","mtp-3"], cacheIds: ["f16","f8_e4m3"], repetitions: 3, warmup: true });

test("durable plan matches the advertised matrix and freezes prompts, settings and stable trial IDs", () => {
  const input = options();
  const plan = buildBenchmarkRunPlan(input);
  assert.equal(plan.trials.length, benchmarkCombinationCount(input.models,input.contexts,3,input.samplingIds,input.runtimeIds,input.cacheIds,3,1));
  assert.equal(new Set(plan.trials.map(trial => trial.id)).size, plan.trials.length);
  assert.equal(plan.suiteVersion, BENCHMARK_SUITE_VERSION);
  const snapshot = JSON.parse(JSON.stringify(plan));
  input.models[0].filename = "changed.gguf";
  input.tests[0].prompt = "changed prompt";
  assert.deepEqual(plan, snapshot);
  for (const trial of plan.trials.filter(trial => trial.modelIndex === 1)) {
    assert.equal(plan.runtimes[trial.runtimeIndex].id, "off");
    assert.equal(plan.inputs[trial.inputIndex].contextSize, 8192);
    assert.notEqual(plan.inputs[trial.inputIndex].execution, "vision");
  }
  assert.ok(plan.inputs.length < plan.trials.length / 3, "long prompts are stored once per test/context");
});

test("restart retries only interrupted/unstarted trials and retains recorded failures and skips", () => {
  const plan = buildBenchmarkRunPlan(options());
  const statuses = ["passed","failed","skipped","running","cancelled"];
  const rows = statuses.map((status,index) => ({ id: plan.trials[index].id, status, stats: { response: "old" }, score: 1 }));
  const recovered = recoverInterruptedBenchmarkRows(JSON.parse(JSON.stringify(rows)));
  assert.equal(recovered[3].status, "cancelled");
  assert.equal(recovered[3].stats, null);
  assert.equal(recovered[3].score, null);
  assert.deepEqual(recovered.slice(0,3), rows.slice(0,3));
  const remaining = remainingBenchmarkTrials(plan,recovered);
  assert.equal(remaining.length, plan.trials.length - 3);
  assert.equal(remaining[0].id, plan.trials[3].id);
  assert.equal(rows[3].status, "running", "recovery must not mutate persisted input");
});

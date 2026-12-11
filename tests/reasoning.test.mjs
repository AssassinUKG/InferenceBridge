import assert from "node:assert/strict";
import test from "node:test";
import { REASONING_EFFORTS, supportedEfforts } from "../src/lib/reasoning.ts";
import { buildBenchmarkRunPlan, remainingBenchmarkTrials } from "../src/lib/benchmarkRun.ts";
import { BenchmarkFailureTracker, benchmarkCombinationCount } from "../src/lib/benchmarkMatrix.ts";

test("native advertised levels prune ignored variants without multiplying non-reasoning baselines", () => {
  const models = [
    { filename: "rvn.gguf", supports_mtp: true, supports_reasoning: true, reasoning_effort_levels: ["none", "low", "medium", "xhigh"] },
    { filename: "plain.gguf", supports_mtp: false, supports_reasoning: false },
  ];
  assert.deepEqual(supportedEfforts(REASONING_EFFORTS, models[0]), ["none", "low", "medium", "xhigh"]);
  const plan = buildBenchmarkRunPlan({ runKey:"efforts", models, contexts:[8192], tests:[{id:"instruction_follow",prompt:"exact answer",maxTokens:512}],
    samplingIds:["deterministic"], runtimeIds:["off"],cacheIds:["f16"],reasoningEfforts:[...REASONING_EFFORTS],repetitions:2,warmup:true });
  assert.equal(plan.trials.length, 10);
  assert.equal(plan.trials.length, benchmarkCombinationCount(models,[8192],1,["deterministic"],["off"],["f16"],2,0,[...REASONING_EFFORTS]));
  assert.equal(plan.trials.some(trial => trial.reasoningEffort === "high"), false);
  const frozen = JSON.parse(JSON.stringify(plan));
  const left = remainingBenchmarkTrials(frozen, [{id:frozen.trials[0].id,status:"passed"}]);
  assert.deepEqual(left, plan.trials.slice(1), "restart must retain exact effort selections and IDs");
  assert.deepEqual(supportedEfforts([], models[0]), []);
});

test("unsupported effort skips that model/effort across contexts without poisoning other levels", () => {
  const tracker = new BenchmarkFailureTracker();
  const candidate = {model:"rvn.gguf",context:8192,cache:"f16",runtime:"mtp-3",vision:false,sampling:"deterministic",test:"instruction_follow",reasoningEffort:"high"};
  tracker.record(candidate, "Model test failed: Unsupported reasoning effort: high");
  assert.match(tracker.reason({...candidate,context:16384,cache:"q8_0"}), /Unsupported reasoning/);
  assert.equal(tracker.reason({...candidate,reasoningEffort:"medium"}), undefined);
  tracker.record({...candidate,reasoningEffort:"low"}, "Model test timed out after 120s");
  assert.equal(tracker.reason({...candidate,reasoningEffort:"xhigh"}), undefined);
});

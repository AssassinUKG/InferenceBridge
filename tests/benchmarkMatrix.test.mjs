import assert from "node:assert/strict";
import test from "node:test";

import {
  benchmarkCombinationCount,
  selectedRuntimeCandidates,
  BenchmarkFailureTracker,
  FULL_BENCHMARK_CONTEXTS,
  FULL_BENCHMARK_RUNTIME_IDS,
  FULL_BENCHMARK_SAMPLING_IDS,
  fullBenchmarkCacheIds,
} from "../src/lib/benchmarkMatrix.ts";

test("MTP runtime candidates use detected model metadata, not the filename", () => {
  assert.deepEqual(
    selectedRuntimeCandidates(["auto", "off", "mtp-1", "mtp-2", "mtp-3"], { filename: "Qwen3.8-27B-UD-Q4_K_M.gguf", supports_mtp: true }).map((item) => item.id),
    ["auto", "off", "mtp-1", "mtp-2", "mtp-3"],
  );
  assert.deepEqual(
    selectedRuntimeCandidates(["auto", "off", "mtp-1", "mtp-2", "mtp-3"], { filename: "Gemma-12B-Q4_K_M.gguf", supports_mtp: false }).map((item) => item.id),
    ["auto", "off"],
  );
  assert.deepEqual(
    selectedRuntimeCandidates(["auto", "mtp-3"], { filename: "Qwen3.8-27B-MTP-Q4_K_M.gguf", supports_mtp: false }).map((item) => item.id),
    ["auto"],
  );
});

test("full comparison covers all explicit modes at 8K, 16K and 32K without auto duplicates", () => {
  assert.deepEqual(FULL_BENCHMARK_CONTEXTS, ["8k", "16k", "32k"]);
  assert.deepEqual(FULL_BENCHMARK_RUNTIME_IDS, ["off", "mtp-1", "mtp-2", "mtp-3", "mtp-4"]);
  assert.deepEqual(FULL_BENCHMARK_SAMPLING_IDS, ["deterministic", "instruct", "coding"]);
  assert.deepEqual(fullBenchmarkCacheIds(), ["f16", "bf16", "f8_e4m3", "q8_0", "q4_0"]);
  assert.deepEqual(fullBenchmarkCacheIds(false), ["f16", "bf16", "q8_0", "q4_0"]);
  assert.equal(benchmarkCombinationCount(
    [{ filename: "rvn.gguf", supports_mtp: true, supports_vision: true, mmproj_available: true }],
    [8192, 16384, 32768], 8, FULL_BENCHMARK_SAMPLING_IDS, FULL_BENCHMARK_RUNTIME_IDS, fullBenchmarkCacheIds(), 3, 1,
  ), 5400);
});

const configuration = { model: "rvn", context: 32768, cache: "f16", runtime: "mtp-3", vision: false, sampling: "deterministic", test: "decode_controlled" };

test("load failures skip a configuration without suppressing smaller contexts or alternative modes", () => {
  const failures = new BenchmarkFailureTracker();
  const reason = "Model load timed out after 240s before benchmark";
  failures.record(configuration, reason);
  assert.equal(failures.reason({ ...configuration, sampling: "coding", test: "context_recall" }), reason);
  for (const patch of [{ model: "other" }, { context: 16384 }, { cache: "q8_0" }, { runtime: "off" }, { vision: true }]) {
    assert.equal(failures.reason({ ...configuration, ...patch }), undefined);
  }
});

test("timeouts skip repeats of the same case while quality failures and cancellation do not prune trials", () => {
  const failures = new BenchmarkFailureTracker();
  failures.record(configuration, "Model test timed out after 240s");
  assert.ok(failures.reason(configuration));
  assert.equal(failures.reason({ ...configuration, test: "coding" }), undefined);
  assert.equal(failures.reason({ ...configuration, sampling: "instruct" }), undefined);
  const quality = new BenchmarkFailureTracker();
  quality.record(configuration, "Expected three exact codes; model returned two.");
  quality.record(configuration, "Benchmark cancelled");
  assert.equal(quality.reason(configuration), undefined);
});

test("combination count reflects model-specific runtime candidates", () => {
  assert.equal(
    benchmarkCombinationCount(
      [{ filename: "Qwen3.8-27B-UD-Q4_K_M.gguf", supports_mtp: true }, { filename: "Gemma-12B-Q4_K_M.gguf", supports_mtp: false }],
      [8192, 32768],
      3,
      ["deterministic", "coding"],
      ["auto", "mtp-1", "mtp-2", "mtp-3"],
    ),
    60,
  );
});

test("combination count deduplicates contexts capped by model maximum", () => {
  assert.equal(
    benchmarkCombinationCount(
      [{ filename: "small.gguf", supports_mtp: false, max_context_window: 8192 }],
      [8192, 32768, 65536],
      2,
      ["deterministic"],
      ["auto", "off"],
    ),
    4,
  );
});

test("cache precisions and measured repetitions multiply only supported model combinations", () => {
  assert.equal(benchmarkCombinationCount(
    [{ filename: "rvn.gguf", supports_mtp: true }, { filename: "plain.gguf", supports_mtp: false }],
    [8192], 2, ["deterministic"], ["off", "mtp-3"], ["f16", "f8_e4m3", "f16"], 3,
  ), 36);
  assert.equal(benchmarkCombinationCount([{ filename: "rvn.gguf", supports_mtp: true }], [8192], 2, ["deterministic"], ["off"], [], 3), 0);
  assert.equal(benchmarkCombinationCount([
    { filename: "vision.gguf", supports_mtp: false, supports_vision: true, mmproj_available: true },
    { filename: "text.gguf", supports_mtp: false },
  ], [8192], 2, ["deterministic"], ["off"], ["f16"], 1, 1), 3);
});

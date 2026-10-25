import assert from "node:assert/strict";
import test from "node:test";

import {
  benchmarkCombinationCount,
  selectedRuntimeCandidates,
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

import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

import {
  isCustomKvCachePrecision,
  normalizeKvCacheSelection,
  stripKvCacheTypeArgs,
} from "../src/lib/kvCache.ts";

const modelSelectorSource = await readFile(
  new URL("../src/components/Model/ModelSelector.tsx", import.meta.url),
  "utf8",
);
const contextPanelSource = await readFile(
  new URL("../src/components/Context/ContextPanel.tsx", import.meta.url),
  "utf8",
);

test("old model settings without KV precision migrate to automatic", () => {
  assert.deepEqual(
    normalizeKvCacheSelection({
      kvCacheTypeK: "q8_0",
      kvCacheTypeV: "q8_0",
    }),
    {
      kvCachePrecision: "auto",
      kvCacheTypeK: "q8_0",
      kvCacheTypeV: "q8_0",
    },
  );
});

test("unknown KV precision resets to automatic and invalid custom types reset safely", () => {
  assert.deepEqual(
    normalizeKvCacheSelection({
      kvCachePrecision: "q2_k",
      kvCacheTypeK: "f32",
      kvCacheTypeV: "q4_1",
    }),
    {
      kvCachePrecision: "auto",
      kvCacheTypeK: "f16",
      kvCacheTypeV: "f16",
    },
  );
});

test("manual cache flags are removed without touching unrelated launch arguments", () => {
  assert.deepEqual(
    stripKvCacheTypeArgs([
      "--temp",
      "0.7",
      "--cache-type-k",
      "q8_0",
      "--cache-type-v=f16",
      "--top-p",
      "0.9",
    ]),
    ["--temp", "0.7", "--top-p", "0.9"],
  );
});

test("custom K and V controls are enabled only for custom precision", () => {
  assert.equal(isCustomKvCachePrecision("custom"), true);
  for (const precision of ["auto", "f16", "bf16", "q8_0", "q4_0"]) {
    assert.equal(isCustomKvCachePrecision(precision), false);
  }
});

test("model settings render custom K and V controls only in custom mode", () => {
  assert.match(
    modelSelectorSource,
    /isCustomKvCachePrecision\(config\.kvCachePrecision\) && \([\s\S]*data-testid="custom-kv-cache-controls"/,
  );
});

test("KV precision is persisted inside each model-specific load configuration", () => {
  assert.match(
    modelSelectorSource,
    /inference-bridge:model-load:\$\{modelKey\(model\)\}/,
  );
  assert.match(
    modelSelectorSource,
    /const stored: StoredModelLoadConfig = \{ version: 3, config \};[\s\S]*localStorage\.setItem\(loadDialogStorageKey\(model\), JSON\.stringify\(stored\)\)/,
  );
});

test("new model launches default to FP16 while explicit saved choices remain available", () => {
  assert.match(
    modelSelectorSource,
    /settings\?\.kv_cache_precision === "auto"[\s\S]*\? "f16"[\s\S]*settings\?\.kv_cache_precision \?\? "f16"/,
  );
  assert.match(
    modelSelectorSource,
    /<option value="auto">Automatic<\/option>/,
  );
});

test("runtime KV card displays the resolved active K and V precision", () => {
  assert.match(
    contextPanelSource,
    /formatKvCacheType\(preview\.cache_type_k\)/,
  );
  assert.match(
    contextPanelSource,
    /title="Active llama\.cpp key\/value cache precision"/,
  );
});

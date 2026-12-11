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
const globalStylesSource = await readFile(
  new URL("../src/styles/globals.css", import.meta.url),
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

test("FP8 survives saved settings and mixed custom cache selections", () => {
  assert.deepEqual(
    normalizeKvCacheSelection({
      kvCachePrecision: "f8_e4m3",
      kvCacheTypeK: "f8_e4m3",
      kvCacheTypeV: "f8_e4m3",
    }),
    { kvCachePrecision: "f8_e4m3", kvCacheTypeK: "f8_e4m3", kvCacheTypeV: "f8_e4m3" },
  );
  assert.deepEqual(
    normalizeKvCacheSelection({
      kvCachePrecision: "custom",
      kvCacheTypeK: "f8_e4m3",
      kvCacheTypeV: "f16",
    }),
    { kvCachePrecision: "custom", kvCacheTypeK: "f8_e4m3", kvCacheTypeV: "f16" },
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
  for (const precision of ["auto", "f16", "bf16", "f8_e4m3", "q8_0", "q4_0"]) {
    assert.equal(isCustomKvCachePrecision(precision), false);
  }
});

test("model settings render custom K and V controls only in custom mode", () => {
  assert.match(
    modelSelectorSource,
    /isCustomKvCachePrecision\(config\.kvCachePrecision\) && \([\s\S]*data-testid="custom-kv-cache-controls"/,
  );
});

test("KV precision is persisted in the shared per-model launch configuration", () => {
  assert.match(
    modelSelectorSource,
    /const stored: StoredModelLoadConfig \| null = remember[\s\S]*\? \{ version: 4, config, runtime: options \}[\s\S]*: null/,
  );
  assert.match(
    modelSelectorSource,
    /await api\.setModelRememberedLaunchConfig\(model\.filename, stored\)/,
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

test("Context provides a dedicated emergency stop for the active generation", () => {
  assert.match(contextPanelSource, /data-testid="context-stop-generation"/);
  assert.match(contextPanelSource, /aria-label="Stop active generation"/);
  assert.match(contextPanelSource, /disabled=\{!activeGeneration \|\| stopRequested\}/);
  assert.match(contextPanelSource, /await onStopGeneration\(\)/);
  assert.match(contextPanelSource, /without unloading the model/);
});

test("Context offers persistent overview, telemetry, and compact dashboard views", () => {
  assert.match(contextPanelSource, /data-testid="context-view-switcher"/);
  assert.match(contextPanelSource, /id: "overview"/);
  assert.match(contextPanelSource, /id: "telemetry"/);
  assert.match(contextPanelSource, /id: "compact"/);
  assert.match(contextPanelSource, /window\.localStorage\.setItem\(CONTEXT_VIEW_STORAGE_KEY, view\)/);
  assert.match(contextPanelSource, /data-testid="context-telemetry-view"/);
  assert.match(contextPanelSource, /data-testid="context-compact-view"/);
  assert.match(contextPanelSource, /return "telemetry"/);
  assert.match(contextPanelSource, /id: "telemetry"[\s\S]*id: "overview"[\s\S]*id: "compact"/);
  assert.match(contextPanelSource, /className="h-full w-full max-w-none/);
  assert.doesNotMatch(contextPanelSource, /xl:max-w-7xl/);
});

test("Context telemetry uses bounded vector history rather than a heavy canvas renderer", () => {
  assert.match(contextPanelSource, /current\.slice\(-71\)/);
  assert.match(contextPanelSource, /<svg/);
  assert.doesNotMatch(contextPanelSource, /<canvas/);
});

test("Context telemetry shares the app surface palette while keeping vector accents", () => {
  assert.match(
    globalStylesSource,
    /\.ib-context-telemetry-shell[\s\S]*?border: 1px solid var\(--border\);[\s\S]*?background: var\(--surface-0\);/,
  );
  assert.match(
    globalStylesSource,
    /\.ib-context-chart-card[\s\S]*?border: 1px solid var\(--border\);[\s\S]*?background: var\(--surface-1\);/,
  );
  assert.doesNotMatch(
    globalStylesSource,
    /\.ib-context-telemetry-shell[\s\S]*?radial-gradient\(/,
  );
  assert.match(contextPanelSource, /fill="var\(--surface-0\)" stroke="var\(--border\)"/);
});

test("Context telemetry panels can be rearranged accessibly and persist their order", () => {
  assert.match(contextPanelSource, /data-testid="context-arrange-panels"/);
  assert.match(contextPanelSource, /draggable=\{arranging\}/);
  assert.match(contextPanelSource, /window\.localStorage\.setItem\(TELEMETRY_LAYOUT_STORAGE_KEY/);
  assert.match(contextPanelSource, /aria-label=\{`Move \$\{id\} panel earlier`\}/);
  assert.match(contextPanelSource, /Restore the original telemetry panel order/);
});

test("Context controls and visual telemetry expose explanatory hints", () => {
  assert.match(contextPanelSource, /Switching views does not interrupt the loaded model/);
  assert.match(contextPanelSource, /telemetryPanelHints/);
  assert.match(contextPanelSource, /title="Open Benchmarks and run a measured performance test/);
  assert.match(contextPanelSource, /title="Reports context compaction or pressure-management actions/);
});

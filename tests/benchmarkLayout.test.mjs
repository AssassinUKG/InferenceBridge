import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

const benchmarkSource = await readFile(
  new URL("../src/components/Benchmark/BenchmarkPanel.tsx", import.meta.url),
  "utf8",
);
const globalStyles = await readFile(
  new URL("../src/styles/globals.css", import.meta.url),
  "utf8",
);

test("benchmark results keep horizontal scrolling inside the visible results pane", () => {
  assert.match(
    benchmarkSource,
    /activeView === "results" \? "overflow-hidden" : "overflow-y-auto"/,
  );
  assert.match(
    benchmarkSource,
    /className="flex h-full min-h-0 min-w-0 flex-col overflow-hidden rounded"/,
  );
  assert.match(
    benchmarkSource,
    /data-testid="benchmark-results-scroller"[\s\S]*className="ib-benchmark-results-scroll min-h-0 min-w-0 flex-1 overflow-auto"/,
  );
});

test("benchmark table stays wide enough for every metric and keeps headings visible", () => {
  assert.match(benchmarkSource, /min-w-\[2000px\]/);
  assert.match(benchmarkSource, /<thead className="sticky top-0 z-10"/);
});

test("benchmark horizontal scrollbar is deliberately visible", () => {
  assert.match(globalStyles, /\.ib-benchmark-results-scroll::\-webkit-scrollbar\s*\{/);
  assert.match(globalStyles, /height:\s*10px/);
  assert.match(globalStyles, /scrollbar-gutter:\s*stable/);
});

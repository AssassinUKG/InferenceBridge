import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

const appSource = await readFile(new URL("../src/App.tsx", import.meta.url), "utf8");
const contextSource = await readFile(
  new URL("../src/components/Context/ContextPanel.tsx", import.meta.url),
  "utf8",
);
const chatSource = await readFile(
  new URL("../src/components/Chat/ChatPanel.tsx", import.meta.url),
  "utf8",
);
const modelBrowserSource = await readFile(
  new URL("../src/components/Model/ModelBrowser.tsx", import.meta.url),
  "utf8",
);
const imageJobsSource = await readFile(
  new URL("../src/components/Image/ImageJobsPanel.tsx", import.meta.url),
  "utf8",
);
const globalStyles = await readFile(
  new URL("../src/styles/globals.css", import.meta.url),
  "utf8",
);
const statusBarSource = await readFile(
  new URL("../src/components/common/StatusBar.tsx", import.meta.url),
  "utf8",
);

test("every app workspace is height-bounded so its panel can own scrolling", () => {
  assert.match(
    appSource,
    /className="flex min-w-0 min-h-0 flex-1 flex-col overflow-hidden"/,
    "the main app column must shrink within the native window instead of clipping scrollable tabs",
  );
  for (const tab of ["chat", "browse", "benchmark", "models", "context", "logs", "tools", "images", "debug", "settings"]) {
    assert.ok(
      appSource.includes(`className={\`h-full min-h-0 overflow-hidden \${activeTab === "${tab}"`),
      `${tab} workspace must retain the h-full/min-h-0/overflow-hidden contract`,
    );
  }
});

test("context and long document-style panels expose dedicated vertical scrollers", () => {
  assert.match(
    contextSource,
    /className="h-full w-full max-w-none min-h-0[^\"]*overflow-y-auto[^\"]*ib-scroll-region" data-testid="context-scroll-region"/,
  );
  assert.match(
    modelBrowserSource,
    /className="flex h-full min-h-0 flex-col overflow-hidden"/,
  );
  assert.match(
    modelBrowserSource,
    /className="ib-scroll-region h-full min-h-0 overflow-y-auto pr-1"/,
  );
  assert.match(
    imageJobsSource,
    /className="ib-scroll-region h-full min-h-0 overflow-y-auto/,
  );
  assert.match(
    chatSource,
    /className="ib-scroll-region absolute bottom-full[^"]*overflow-y-auto/,
  );
  assert.match(chatSource, /maxHeight: "min\(680px, calc\(100vh - 32px\)\)"/);
});

test("chat separates model reasoning generation from reasoning display", () => {
  assert.match(chatSource, />Reasoning generation</);
  assert.match(chatSource, />Show reasoning output</);
  assert.match(chatSource, /onReasoningModeChange\(mode === "on"\)/);
  assert.match(chatSource, /onThinkingChange\(!showThinking\)/);
});

test("shared scroll regions reserve a visible, contained scrollbar gutter", () => {
  assert.match(globalStyles, /\.ib-scroll-region,[\s\S]*scrollbar-gutter:\s*stable/);
  assert.match(globalStyles, /\.ib-scroll-region::\-webkit-scrollbar,[\s\S]*width:\s*10px/);
  assert.match(globalStyles, /overscroll-behavior:\s*contain/);
});

test("the global footer exposes one model selector and one universal stop", () => {
  assert.match(statusBarSource, /onOpenModelPicker\(event\.currentTarget\)/);
  assert.match(statusBarSource, /aria-controls="rich-model-picker"/);
  assert.match(statusBarSource, /aria-expanded=\{modelPickerOpen\}/);
  assert.match(statusBarSource, /aria-label="Universal stop: stop all model work and unload model runtimes"/);
  assert.match(statusBarSource, /"Stop all"/);
  assert.match(appSource, /const result = await api\.universalStop\(\)/);
});

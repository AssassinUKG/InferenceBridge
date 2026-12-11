import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { existsSync } from "node:fs";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { promisify } from "node:util";
import test from "node:test";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import postcss from "postcss";
import tailwindcss from "tailwindcss";
import { createServer } from "vite";
import tailwindConfig from "../tailwind.config.js";

const browser = [
  process.env.IB_LAYOUT_BROWSER,
  "C:/Program Files/Google/Chrome/Application/chrome.exe",
  "/usr/bin/chromium",
  "/usr/bin/chromium-browser",
  "/usr/bin/google-chrome",
].find((candidate) => candidate && existsSync(candidate));

test("all Context views scroll to their final section without clipping telemetry cards", {
  skip: browser ? false : "Set IB_LAYOUT_BROWSER to a Chromium executable to run browser layout checks",
  timeout: 60_000,
}, async () => {
  const server = await createServer({ server: { middlewareMode: true, hmr: false }, appType: "custom" });
  const profile = await mkdtemp(join(tmpdir(), "ib-context-layout-"));
  const originalWindow = globalThis.window;
  try {
    const { ContextPanel } = await server.ssrLoadModule("/src/components/Context/ContextPanel.tsx");
    const styles = await readFile(new URL("../src/styles/globals.css", import.meta.url), "utf8");
    const { css } = await postcss([tailwindcss(tailwindConfig)]).process(styles, { from: undefined });
    const fixtures = [];
    for (const view of ["telemetry", "overview", "compact"]) {
      globalThis.window = { localStorage: { getItem: (key) => key.endsWith("context-view") ? view : null } };
      const panel = renderToStaticMarkup(createElement(ContextPanel, {
        status: { total_tokens: 35072, used_tokens: 1024, pinned_tokens: 0, rolling_tokens: 0, fill_ratio: 1024 / 35072 },
        processStatus: { model: "RVN-Q4_K_M-multilingual-mtp.gguf", state: "Running", api_state: "Running" },
        gpuStats: null,
        model: null,
      }));
      // The same CSS and real component run in independent viewports, including
      // a short window and the large screenshot size that exposed the clipping.
      for (const [width, height] of [[800, 600], [1200, 800], [2344, 1160]]) {
        const document = `<style>${css}</style><div style="height:${height - 100}px">${panel}</div>`;
        fixtures.push(`<iframe data-view="${view}" width="${width}" height="${height}" srcdoc="${document.replaceAll("&", "&amp;").replaceAll('"', "&quot;")}"></iframe>`);
      }
    }
    const html = `<!doctype html><html><body>${fixtures.join("")}<pre id="layout-result"></pre><script>
      window.onload = () => {
        const results = Array.from(document.querySelectorAll('iframe'), frame => {
          const doc = frame.contentDocument;
          const region = doc.querySelector('[data-testid="context-scroll-region"]');
          const telemetry = doc.querySelector('[data-testid="context-telemetry-view"]');
          const clipped = telemetry ? Array.from(telemetry.querySelectorAll('[data-panel-id]')).filter(card => {
            const bounds = card.getBoundingClientRect();
            const parent = telemetry.getBoundingClientRect();
            return bounds.bottom > parent.bottom + 1 || bounds.top < parent.top - 1;
          }).map(card => card.dataset.panelId) : [];
          region.scrollTop = region.scrollHeight;
          const last = region.lastElementChild.getBoundingClientRect();
          const bounds = region.getBoundingClientRect();
          return { view: frame.dataset.view, width: frame.width, height: frame.height,
            clipped, scrollTop: region.scrollTop, scrollHeight: region.scrollHeight,
            clientHeight: region.clientHeight,
            finalVisible: last.bottom <= bounds.bottom + 1 && last.top >= bounds.top - 1,
            horizontalOverflow: region.scrollWidth > region.clientWidth + 1 };
        });
        document.getElementById('layout-result').textContent = JSON.stringify(results);
      };
    </script></body></html>`;
    const fixture = join(profile, "context-layout.html");
    await writeFile(fixture, html);
    const { stdout, stderr } = await promisify(execFile)(browser, [
      "--headless", "--disable-gpu", "--no-first-run", "--disable-extensions", "--disable-background-networking",
      `--user-data-dir=${profile}`, "--dump-dom", "--virtual-time-budget=2000", pathToFileURL(fixture).href,
    ], { timeout: 45_000, maxBuffer: 20 * 1024 * 1024, windowsHide: true });
    const match = stdout.match(/<pre id="layout-result">([^<]+)<\/pre>/);
    if (!match) console.log("Browser diagnostics:", stdout.slice(-2000), stderr.slice(-1500));
    assert.ok(match, "the browser must complete all layout measurements");
    const results = JSON.parse(match[1]);
    assert.equal(results.length, 9);
    for (const result of results) {
      const label = `${result.view} at ${result.width}×${result.height}`;
      assert.deepEqual(result.clipped, [], `${label}: cards clipped inside telemetry`);
      assert.ok(result.finalVisible, `${label}: the final section must be reachable by scrolling`);
      assert.equal(result.horizontalOverflow, false, `${label}: no horizontal clipping`);
      if (result.scrollHeight > result.clientHeight) assert.ok(result.scrollTop > 0, `${label}: scrolling must move the pane`);
      console.log(label, JSON.stringify(result));
    }
  } finally {
    globalThis.window = originalWindow;
    await server.close();
    assert.equal(dirname(resolve(profile)), resolve(tmpdir()));
    assert.ok(profile.includes("ib-context-layout-"));
    await rm(profile, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 });
  }
});

import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { existsSync } from "node:fs";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { promisify } from "node:util";
import test from "node:test";
import { createServer } from "vite";

const browser = [process.env.IB_LAYOUT_BROWSER,
  "C:/Program Files/Google/Chrome/Application/chrome.exe", "/usr/bin/chromium",
  "/usr/bin/chromium-browser", "/usr/bin/google-chrome",
].find(candidate => candidate && existsSync(candidate));

test("benchmark workspace remains lazy and retains live task state across tab switches", {
  skip: browser ? false : "Set IB_LAYOUT_BROWSER to run browser lifecycle checks",
  timeout: 60_000,
}, async () => {
  const appSource = await readFile(new URL("../src/App.tsx", import.meta.url), "utf8");
  assert.match(appSource, /<RetainedWorkspace active=\{activeTab === "benchmark"\}>[\s\S]*?<BenchmarkPanel[\s\S]*?<\/RetainedWorkspace>/,
    "the app must use the tested retention boundary around Benchmarks");
  const profile = await mkdtemp(join(tmpdir(), "ib-workspace-lifecycle-"));
  const server = await createServer({ server: { host: "127.0.0.1", port: 0, hmr: false }, appType: "custom" });
  try {
    server.middlewares.use("/__workspace-lifecycle", async (_request, response, next) => {
      try {
        const html = await server.transformIndexHtml("/__workspace-lifecycle", '<!doctype html><html><body><div id="fixture"></div><pre id="lifecycle-result">pending</pre><script type="module" src="/tests/fixtures/workspaceLifecycle.tsx"></script></body></html>');
        response.setHeader("Content-Type", "text/html");
        response.end(html);
      } catch (error) { next(error); }
    });
    await server.listen();
    const address = server.httpServer.address();
    assert.ok(address && typeof address === "object");
    const { stdout, stderr } = await promisify(execFile)(browser, ["--headless", "--disable-gpu", "--no-first-run",
      "--disable-extensions", "--disable-background-networking", `--user-data-dir=${profile}`,
      "--dump-dom", "--virtual-time-budget=5000", `http://127.0.0.1:${address.port}/__workspace-lifecycle`,
    ], { timeout: 45_000, maxBuffer: 1024 * 1024, windowsHide: true });
    const match = stdout.match(/<pre id="lifecycle-result">([^<]+)<\/pre>/);
    assert.ok(match, `Browser must complete lifecycle checks: ${stderr.slice(-1000)}`);
    assert.notEqual(match[1], "pending", `React must finish its tab-switch scenario: ${stderr.slice(-1000)}`);
    assert.deepEqual(JSON.parse(match[1]), { passed: true, mounts: 1, unmounts: 0, retainedCount: 1 });
  } finally {
    await server.close();
    assert.equal(dirname(resolve(profile)), resolve(tmpdir()));
    assert.ok(profile.includes("ib-workspace-lifecycle-"));
    await rm(profile, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 });
  }
});

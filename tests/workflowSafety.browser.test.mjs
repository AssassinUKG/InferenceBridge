import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { existsSync } from "node:fs";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { promisify } from "node:util";
import test from "node:test";
import { createServer } from "vite";

const browser = [process.env.IB_LAYOUT_BROWSER, "C:/Program Files/Google/Chrome/Application/chrome.exe", "/usr/bin/google-chrome", "/usr/bin/chromium"].find(path => path && existsSync(path));
const scenarios = {
  cancelled_review: "cancelled recovery decisions never admit an action",
  stale_resume: "a stale resume reports failure and requires the current revision",
  selection_race: "a delayed response cannot show another workflow's review controls",
  verified_failure: "a verified failed effect defaults to failure and is reused without execution",
};

for (const [scenario, title] of Object.entries(scenarios)) {
  test(title, { skip: browser ? false : "Set IB_LAYOUT_BROWSER", timeout: 60000 }, async () => {
    const profile = await mkdtemp(join(tmpdir(), "ib-workflow-safety-"));
    const server = await createServer({ server: { host: "127.0.0.1", port: 0, hmr: false }, appType: "custom" });
    try {
      server.middlewares.use("/__workflow-safety", async (_request, response, next) => {
        try {
          response.setHeader("Content-Type", "text/html");
          response.end(await server.transformIndexHtml("/__workflow-safety", '<!doctype html><html><body><div id="fixture"></div><pre id="safety-result">pending</pre><script type="module" src="/tests/fixtures/workflowSafety.tsx"></script></body></html>'));
        } catch (error) { next(error); }
      });
      await server.listen();
      const address = server.httpServer.address();
      assert.ok(address && typeof address === "object");
      const { stdout, stderr } = await promisify(execFile)(browser, ["--headless", "--disable-gpu", "--no-first-run", "--disable-extensions", "--disable-background-networking", `--user-data-dir=${profile}`, "--dump-dom", "--virtual-time-budget=15000", `http://127.0.0.1:${address.port}/__workflow-safety?scenario=${scenario}`], { timeout: 45000, maxBuffer: 4 * 1024 * 1024, windowsHide: true });
      const match = stdout.match(/<pre id="safety-result">([^<]+)<\/pre>/);
      assert.ok(match, stderr.slice(-1500));
      assert.notEqual(match[1], "pending", stdout.slice(-2500));
      assert.deepEqual(JSON.parse(match[1]), { passed: true, scenario });
    } finally {
      await server.close();
      assert.equal(dirname(resolve(profile)), resolve(tmpdir()));
      assert.ok(profile.includes("ib-workflow-safety-"));
      await rm(profile, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 });
    }
  });
}

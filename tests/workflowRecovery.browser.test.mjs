import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { existsSync } from "node:fs";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname,join,resolve } from "node:path";
import { promisify } from "node:util";
import test from "node:test";
import { createServer } from "vite";
const browser=[process.env.IB_LAYOUT_BROWSER,"C:/Program Files/Google/Chrome/Application/chrome.exe","/usr/bin/google-chrome","/usr/bin/chromium"].find(path=>path&&existsSync(path));

test("workflow recovery blocks uncertain actions, uses reviewed revisions and replays fixtures without real tools",{skip:browser?false:"Set IB_LAYOUT_BROWSER",timeout:60000},async()=>{
  const profile=await mkdtemp(join(tmpdir(),"ib-workflow-recovery-"));
  const server=await createServer({server:{host:"127.0.0.1",port:0,hmr:false},appType:"custom"});
  try {
    server.middlewares.use("/__workflow-recovery",async(_request,response,next)=>{
      try {response.setHeader("Content-Type","text/html");response.end(await server.transformIndexHtml("/__workflow-recovery",'<!doctype html><html><body><div id="fixture"></div><pre id="workflow-result">pending</pre><script type="module" src="/tests/fixtures/workflowRecovery.tsx"></script></body></html>'));}catch(error){next(error);}
    });
    await server.listen();const address=server.httpServer.address();assert.ok(address&&typeof address==="object");
    const {stdout,stderr}=await promisify(execFile)(browser,["--headless","--disable-gpu","--no-first-run","--disable-extensions","--disable-background-networking",`--user-data-dir=${profile}`,"--dump-dom","--virtual-time-budget=15000",`http://127.0.0.1:${address.port}/__workflow-recovery`],{timeout:45000,maxBuffer:4*1024*1024,windowsHide:true});
    const match=stdout.match(/<pre id="workflow-result">([^<]+)<\/pre>/);assert.ok(match,stderr.slice(-1500));assert.notEqual(match[1],"pending",stdout.slice(-2500));
    assert.deepEqual(JSON.parse(match[1]),{passed:true,reviewed:true,pendingExecutions:1,completedActions:2});
  }finally{
    await server.close();assert.equal(dirname(resolve(profile)),resolve(tmpdir()));assert.ok(profile.includes("ib-workflow-recovery-"));await rm(profile,{recursive:true,force:true,maxRetries:10,retryDelay:200});
  }
});

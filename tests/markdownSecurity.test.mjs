import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

import { safeMarkdownUrl } from "../src/lib/markdownSecurity.ts";

const markdownSource = await readFile(
  new URL("../src/components/Chat/MarkdownContent.tsx", import.meta.url),
  "utf8",
);
const lockfile = JSON.parse(
  await readFile(new URL("../package-lock.json", import.meta.url), "utf8"),
);

test("markdown links reject executable and local protocols", () => {
  for (const hostile of [
    "javascript:alert(1)",
    "JaVaScRiPt:alert(1)",
    "data:text/html,<script>alert(1)</script>",
    "file:///C:/Windows/System32/calc.exe",
    "vbscript:msgbox(1)",
  ]) {
    assert.equal(safeMarkdownUrl(hostile), null);
  }
  assert.equal(safeMarkdownUrl("https://example.com/path"), "https://example.com/path");
  assert.equal(safeMarkdownUrl("#local-heading"), "#local-heading");
});

test("markdown images accept bounded image data types but reject active SVG and HTML data", () => {
  assert.equal(
    safeMarkdownUrl("data:image/png;base64,AAAA", true),
    "data:image/png;base64,AAAA",
  );
  assert.equal(safeMarkdownUrl("data:image/svg+xml,<svg onload=alert(1)>", true), null);
  assert.equal(safeMarkdownUrl("data:text/html,<img src=x onerror=alert(1)>", true), null);
});

test("Mermaid output is strict and sanitized before DOM insertion", () => {
  assert.match(markdownSource, /securityLevel:\s*"strict"/);
  assert.match(markdownSource, /DOMPurify\.sanitize\(result\.svg/);
  assert.match(markdownSource, /FORBID_TAGS:\s*\["script", "foreignObject", "iframe", "object", "embed"\]/);
  assert.match(markdownSource, /FORBID_ATTR:\s*\[[^\]]*"href", "xlink:href"\]/);
  assert.match(markdownSource, /ALLOW_UNKNOWN_PROTOCOLS:\s*false/);
  assert.doesNotMatch(markdownSource, /rehypeRaw/);
});

test("the production lockfile resolves only patched DOMPurify and KaTeX versions", () => {
  assert.equal(lockfile.packages["node_modules/dompurify"].version, "3.4.17");
  const katexVersions = Object.entries(lockfile.packages)
    .filter(([path]) => /(?:^|\/)node_modules\/katex$/.test(path))
    .map(([, pkg]) => pkg.version);
  assert.ok(katexVersions.length > 0);
  assert.deepEqual([...new Set(katexVersions)], ["0.19.1"]);
});

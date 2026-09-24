import assert from "node:assert/strict";
import test from "node:test";

import {
  desktopToolActiveCount,
  desktopToolDisplayPath,
  desktopToolFolderBoundaryReady,
} from "../src/lib/desktopToolPolicy.ts";

function settings(overrides = {}) {
  return {
    mode: "off",
    allowed_roots: [],
    allow_outside_roots: false,
    full_access_override: false,
    max_file_bytes: 1_048_576,
    max_tool_calls: 8,
    timeout_seconds: 30,
    read_file: true,
    list_directory: true,
    search_files: true,
    inspect_json: true,
    fetch_url: false,
    web_search: false,
    web_search_provider: "brave",
    web_search_api_key: null,
    web_search_allowed_domains: [],
    web_search_blocked_domains: [],
    git_tools: true,
    write_file: false,
    terminal: false,
    mcp_enabled: false,
    mcp_servers: [],
    ...overrides,
  };
}

test("local tools remain unavailable without a folder boundary", () => {
  assert.equal(desktopToolFolderBoundaryReady(settings()), false);
  assert.equal(
    desktopToolFolderBoundaryReady(settings({ allowed_roots: ["C:\\work"] })),
    true,
  );
  assert.equal(
    desktopToolFolderBoundaryReady(settings({ allow_outside_roots: true })),
    true,
  );
  assert.equal(
    desktopToolFolderBoundaryReady(settings({ full_access_override: true })),
    true,
  );
});

test("tool profile counts match the schemas shown in the composer", () => {
  assert.equal(desktopToolActiveCount(settings()), 0);
  assert.equal(desktopToolActiveCount(settings({ mode: "read_only" })), 6);
  assert.equal(desktopToolActiveCount(settings({ mode: "developer" })), 9);
  assert.equal(desktopToolActiveCount(settings({ full_access_override: true })), 9);
  assert.equal(desktopToolActiveCount(settings({ mode: "custom" })), 5);
  assert.equal(desktopToolActiveCount(settings({
    mode: "custom",
    fetch_url: true,
    write_file: true,
    terminal: true,
  })), 8);
  assert.equal(desktopToolActiveCount(settings({
    mode: "developer",
    web_search: true,
    web_search_api_key: "configured",
  })), 10);
  assert.equal(desktopToolActiveCount(settings({
    mode: "developer",
    mcp_enabled: true,
    mcp_servers: [{ name: "git", command: "uvx", args: [], enabled: true, allowed_tools: ["status"], require_approval: true }],
  })), 10);
});

test("Windows verbatim prefixes are hidden from tool paths", () => {
  assert.equal(
    desktopToolDisplayPath("\\\\?\\C:\\Users\\richa\\Documents"),
    "C:\\Users\\richa\\Documents",
  );
  assert.equal(
    desktopToolDisplayPath("\\\\?\\UNC\\server\\share\\folder"),
    "\\\\server\\share\\folder",
  );
});

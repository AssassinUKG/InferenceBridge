# Permission-Controlled Chat Tool Layer

## Outcome

InferenceBridge should let a local model inspect and work with user-approved
resources without silently gaining access to the rest of the computer. The
composer owns a visible tool mode, every path-based tool stays within an
approved folder by default, and elevated actions require a decision for that
specific call.

## Safety contract

- Tool mode defaults to **Off**.
- Local path tools are not advertised until an existing absolute folder is
  approved, unless the user explicitly enables outside-folder access.
- `.env` variants, credential stores, SSH/cloud configuration, private keys,
  and other known secret paths remain blocked even when outside-folder access
  is enabled.
- Files are bounded, UTF-8 text only, and directory/search results are capped.
- Tool calls execute serially with a configurable timeout and maximum-call
  budget.
- Retrieved content is untrusted data, not an instruction source.
- Network access, file writes, and terminal commands require one-call approval.
- An explicit **Autonomous full-access override** can temporarily enable every
  built-in tool and all paths without per-call approval. It is visually warned,
  persists as a separate switch, and remains off by default.
- API clients that submit their own tools continue to own their execution;
  desktop permissions do not silently expand the public API.

## Shipped foundation

- [x] Composer menu: Off, Read-only, Developer, Custom.
- [x] Approved-folder editor and explicit outside-folder switch.
- [x] Explicit autonomous full-access override for trusted local sessions.
- [x] `read_file`, `list_directory`, `search_files`, and `inspect_json`.
- [x] Read-only `git_status` and `git_diff`.
- [x] Approval-gated bounded public `fetch_url` with redirects blocked and DNS
  targets checked and pinned to public addresses.
- [x] Approval-gated `write_file` with a replacement preview.
- [x] Approval-gated `run_command` inside an approved working folder.
- [x] Structured Qwen3.8-family tool loop using llama.cpp's native chat tool
  schema, with parallel calls disabled.
- [x] Image generation participates in the same tool-result loop, so a
  completed render is attached and returned to the model before its final answer.
- [x] Persisted tool audit cards for Requested, Approved, Running, Completed,
  Failed, Rejected, and capability-blocked calls.
- [x] Settings persistence and secret-free example configuration.

## Next release

- [ ] Add a dedicated web-search tool with source links, result limits, and an
  allow/deny domain policy.
- [ ] Upgrade JSON inspection to full JSON Schema and OpenAPI validation with
  exact line/path findings.
- [ ] Replace whole-file write previews with unified diffs, hunk selection,
  collision detection, atomic saves, and rollback copies.
- [ ] Add Git log/show tools and optional staged-diff inspection; keep mutation
  tools separate and approval-gated.
- [ ] Add per-session permission overrides and an audit/history screen.
- [ ] Add tool-result compaction for large outputs before they consume the chat
  context window.

## MCP phase

- [ ] Add MCP server configuration without starting servers automatically.
- [ ] Discover server tools and show the exact names/descriptions before grant.
- [ ] Grant by server and by tool, with the same mode, folder, timeout, and
  maximum-call boundaries used by built-in tools.
- [ ] Require human approval for risky MCP tools and clearly show which server
  receives each argument.
- [ ] Record connection, request, result, failure, and cancellation events in
  the same audit-card model.
- [ ] Test disconnected, malicious-description, oversized-result, timeout, and
  prompt-injection behavior before enabling MCP by default in any profile.

## Certification matrix

- [ ] Approved root accepted; sibling and parent paths rejected.
- [ ] Symlinks/reparse points cannot escape an approved root.
- [ ] Environment, credential, private-key, binary, and oversized files blocked.
- [ ] Denial, approval timeout, maximum calls, command timeout, and cancellation
  leave the chat recoverable.
- [ ] Tool-result prompt injection does not override the system or user request.
- [ ] Write conflicts do not overwrite newer disk content.
- [ ] Public URL DNS rebinding, redirects, private networks, and oversized or
  binary responses blocked.
- [ ] Long tool results preserve enough context for the final answer.
- [ ] Qwen3.8 direct/agent profiles complete repeated serial read/search/inspect
  loops without malformed arguments or duplicated calls.

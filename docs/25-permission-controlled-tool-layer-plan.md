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
- [x] Read-only `git_status`, unstaged/staged diff, recent log, and commit show.
- [x] Approval-gated bounded public `fetch_url` with redirects blocked and DNS
  targets checked and pinned to public addresses.
- [x] Approval-gated `write_file` with a replacement preview.
- [x] Approval-gated `run_command` inside an approved working folder.
- [x] Structured Qwen3.8-family tool loop using llama.cpp's native chat tool
  schema, with parallel calls disabled.
- [x] Duplicate-call detection and budget-boundary finalization, so completed
  tool evidence is synthesized instead of ending in a hard maximum-call error.
- [x] One-pass bounded Swagger/OpenAPI review for common operation, response,
  identifier, path-parameter, server, and security-definition issues.
- [x] Image generation participates in the same tool-result loop, so a
  completed render is attached and returned to the model before its final answer.
- [x] Persisted tool audit cards for Requested, Approved, Running, Completed,
  Failed, Rejected, and capability-blocked calls.
- [x] Settings persistence and secret-free example configuration.
- [x] Large tool results are compacted before returning to the model while the
  bounded full result remains available in the audit record. Every returned
  payload is labelled as untrusted tool data.
- [x] Optional Brave web search returns bounded title, URL, domain, and snippet
  evidence; the model is explicitly required to cite returned URLs.

## Next release

- [x] Add a dedicated web-search tool with source links, result limits, and an
  allow/deny domain policy.
- [x] Add optional JSON Schema validation with exact instance/schema paths and
  local `$ref` validation for JSON, Swagger, and OpenAPI documents. Invalid JSON
  and schema syntax retains exact line/column reporting; external references are
  identified but deliberately not fetched.
- [ ] Add opt-in, permission-bounded loading of external OpenAPI/JSON Schema
  references and complete dialect-level validation beyond the currently
  supported common 2020-12 keywords.
- [x] Replace whole-file write previews with unified diffs, hunk selection,
  collision detection, atomic saves, and rollback copies.
- [x] Add Git log/show tools and staged-diff inspection; keep mutation
  tools separate and approval-gated.
- [x] Add per-session permission overrides and a searchable audit/history screen.
- [x] Add tool-result compaction for large outputs before they consume the chat
  context window.

## MCP phase

- [x] Add MCP server configuration without starting servers automatically.
- [x] Discover server tools and show the exact names/descriptions before grant.
- [x] Grant by server and by tool, with the same mode, folder, timeout, and
  maximum-call boundaries used by built-in tools.
- [x] Require human approval for MCP calls by default and clearly show which server
  receives each argument.
- [x] Record connection, request, result, failure, and cancellation events in
  the same audit-card model.
- [ ] Complete live certification against disconnected and deliberately hostile
  third-party MCP servers. The official Rust SDK stdio negotiation, explicit
  grant, timeout, oversized-result, and prompt-injection boundaries are covered
  locally; MCP remains off by default in every profile.

## Certification matrix

- [x] Approved root accepted; sibling and parent paths rejected.
- [x] Symlinks/reparse points cannot escape an approved root.
- [x] Environment, credential, private-key, binary, and oversized files blocked.
- [x] Denial, approval timeout, maximum calls, command timeout, and cancellation
  leave the chat recoverable.
- [x] Tool-result prompt injection does not override the system or user request.
- [x] Write conflicts do not overwrite newer disk content.
- [x] Public URL DNS rebinding, redirects, private networks, and oversized or
  binary responses blocked.
- [x] Long tool results preserve enough context for the final answer.
- [x] Qwen3.8 direct/agent profiles complete repeated serial read/search/inspect
  loops without malformed arguments or duplicated calls.

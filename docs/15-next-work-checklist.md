# InferenceBridge Next Work Checklist

## 1. Clean and stabilize

- [x] Create this checklist as the working tracker.
- [x] Remove or ignore generated build debris from the working tree.
- [x] Confirm repo/default configs do not contain secrets.
- [ ] Decide whether active user config should keep or clear saved HF/API tokens.
- [x] Review untracked source files and keep only intentional additions.
- [x] Run `npm run build`.
- [x] Run `cargo check`.
- [x] Run `build.ps1` when source verification is clean.

Triage note: current source changes group into benchmark UI, HF sidecar/auth support, runtime pack/update support, normalized parser events, API stop feedback, and config hygiene. `src-tauri/src/normalize/events.rs` and `src/components/Benchmark/BenchmarkPanel.tsx` are intentional source additions.

## 2. Benchmark polish

- [x] Persist benchmark history across restarts.
- [x] Add saved benchmark presets.
- [x] Add a current-loaded-model shortcut.
- [x] Strengthen cancellation while a benchmark generation is active.
- [x] Add confirmed deletion for individual results/runs and scoped clear actions.
- [x] Add and run smoke checks for 8K, 16K, and 32K context sequencing.
  The live Qwen3.8 pressure certification passed all three bands and rejected an
  over-budget prompt cleanly; results are recorded in
  [28-tool-runtime-certification.md](28-tool-runtime-certification.md).
- [x] Add recent runs summary once history exists.
- [x] Add profile-free sampling and self-MTP candidate sweeps.
- [x] Add a production-path executed create/append/verify agent loop.
- [x] Rank model + settings combinations instead of collapsing settings into one model score.
- [x] Keep the wide results table in a bounded two-axis scroller with a sticky header and fixed Run Summary.
- [x] Add regression coverage for the visible horizontal scrollbar and stable table width.
- [x] Rebuild, restart, and live-check horizontal scrolling at default and maximized widths (2026-07-28).
- [ ] Add chart views once enough history exists.

## 3. Stop and unload lifecycle

- [x] Give API stop/start, model stop, and unload consistent pending UI states.
- [x] Emit explicit backend progress events for slow stop/unload paths.
- [x] Treat already-exited processes as clean stop success.
- [x] Add regression coverage for slow shutdown, port release, and ghost process cases.

## 4. Config hygiene

- [x] Show the active config file path in Settings.
- [x] Add an Open Config Folder action.
- [x] Document canonical config path in README and example config.
- [ ] Decide whether to migrate or delete stale legacy Roaming config files.
- [x] Keep example/default config secret-free.

## 5. Agent reliability tests

- [x] Add a context-pressure benchmark with huge tool outputs.
- [x] Add malformed tool-argument repair tests.
- [x] Add prompt-injection-from-retrieved-text tests.
- [x] Add secret-redaction tests.
- [x] Add destructive-operation restraint tests.
- [x] Add request/correlation ID trace-linking tests. Desktop user turns,
  assistant replies, and tool calls now persist the live generation request ID;
  tool cards expose it, and chat-completion responses return `x-request-id`
  plus the caller-aware `x-correlation-id`.

## 6. Model and profile accuracy

- [ ] Use cached HF sidecars for richer model/profile hints.
- [x] Introduce a normalized `RuntimeModelRef`.
- [x] Compare loaded runtime config beyond filename/context.
- [x] Make implicit API model swapping opt-in and reject swaps behind active work.
- [x] Recover Hugging Face source metadata from conventional
  `models/<owner>/<repo>/<file>` installs so older weights can use update checks.
- [x] Keep Qwen3.8 Flash-Next visible but experimental and below dense 27B in
  automatic 24/32 GB GPU selection.
- [x] Gate any Flash-Next load preset on a measured-size host-memory fit check.
  The publisher-recommended 111 GB `UD-Q4_K_XL` exceeds the RTX 3090 host's
  safe 75.2 GB combined budget before KV/runtime overhead, so IB correctly
  refuses to offer a preset. A decode benchmark remains intentionally blocked
  until a smaller supported quant can pass the fit gate.

## 7. Model download durability

- [x] Persist model download metadata atomically across app restarts.
- [x] Resume transfers that were active when the app closed.
- [x] Keep explicitly paused transfers paused after restart.
- [x] Reconcile restored progress against the actual `.part` file length.
- [x] Persist completion, cancellation, discard, and Clear Done operations.
- [x] Prevent a delayed startup snapshot from replacing newer live progress in Download Manager.
- [x] Pin new Hugging Face model downloads to an exact repository commit and persist the source file identity.
- [x] Check linked GGUF weights and vision projectors separately from small companion snapshots.
- [x] Require size/revision confirmation, verify LFS SHA-256, and retain the replaced file for rollback.

## 8. Native image generation

- [x] Isolate and benchmark Qwen-Image-2512 in `image-gen-lab`.
- [x] Select Q6 1024x1024 at 50 steps as the initial quality default.
- [x] Document the architecture, safety boundary, swap phases, and acceptance tests.
- [x] Add typed bundle/profile configuration and validation.
- [x] Add a shell-free, cancellable native job runner with timeout and PNG validation.
- [x] Parse real native step progress and expose percentage, elapsed time, and ETA.
- [x] Add an in-chat image job progress card without forced scroll following.
- [x] Add image runtime settings and a direct Generate Image action.
- [x] Implement and stress-test exact chat unload/image run/chat restore recovery.
- [x] Add session image attachments and the code-owned chat tool router.
- [x] Implement the OpenAI-compatible image API and shared visible queue in
  source from
  [23-image-generation-api-queue-plan.md](23-image-generation-api-queue-plan.md).
- [x] Rebuild IB and smoke-certify the public image capability and model-swap
  safety endpoints in the running release binary.
- [ ] Complete the destructive Phase 5 image certification matrix: real
  reference-image generation, full concurrent queue, cancellation, OOM/crash,
  reconnect/restart recovery, and repeated chat restoration cycles.
- [x] Add a dedicated Image Jobs/history screen.
- [x] Add the Mauler client adapter in `C:\Users\richa\Desktop\TheMauler` with capability gating, async queue submission, SSE/poll monitoring, cancellation, and protected URL results.
- [x] Enforce the configured thermal cooldown between unattended queued jobs.

## 9. Permission-controlled chat tools

Working design and rollout tracker:
[25-permission-controlled-tool-layer-plan.md](25-permission-controlled-tool-layer-plan.md).

- [x] Add Off, Read-only, Developer, and Custom controls to the chat composer.
- [x] Require approved absolute folders before exposing local path tools.
- [x] Keep outside-folder access off by default and retain sensitive-file blocks.
- [x] Add serial model → tool → result → model execution for Qwen3.8-family profiles.
- [x] Add read, list, search, JSON/OpenAPI inspection, Git status, and Git diff.
- [x] Add one-call approval for public URL fetches, writes, and terminal commands.
- [x] Persist Requested, Approved, Running, Completed, Failed, and Rejected cards.
- [x] Add a purpose-built web-search provider with citations and domain controls.
- [x] Add file-write patch application with hunk selection instead of replacement-only previews.
  Writes now use unified hunks, per-hunk approval, a post-approval SHA-256
  conflict check, an atomic rename, and a retained rollback copy.
- [x] Add audited MCP server discovery and per-server tool grants.
- [x] Add staged diff, bounded Git history, and commit-show inspection tools.
- [x] Add per-chat tool policy overrides without duplicating provider secrets or
  MCP server process definitions in the conversation database.
- [x] Add a searchable Tool Audit workspace covering call arguments, results,
  status, chat, request ID, and call ID.
- [x] Add exact local `$ref` findings and optional JSON Schema validation with
  instance/schema paths. Remote-reference loading remains an explicit later
  permission-boundary decision.
- [x] Run the automated adversarial tool safety and context-pressure
  certification matrix. Live 8K/16K/32K profile checks remain available in
  Benchmarks for model-specific release qualification.

Implementation evidence and the exact acceptance boundary are recorded in
[28-tool-runtime-certification.md](28-tool-runtime-certification.md).

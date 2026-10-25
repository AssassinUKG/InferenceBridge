# InferenceBridge Next Work Checklist

## Managed runtime platform (October 2026)

- [x] Add JIT single-GPU model lanes with Qwen3.8-first quality, agent, coder,
  unrestricted and fast aliases.
- [x] Add persistent project-document ingestion and bounded local retrieval for
  opt-in Responses RAG.
- [x] Add durable local background Responses with polling, cancellation and
  restart recovery.
- [x] Add Prometheus export suitable for an OpenTelemetry Collector receiver.
- [x] Add persistent llama.cpp slot/KV and opt-in GGUF LoRA launch controls.
- [x] Add prompt-aware tool-schema routing without widening permissions.
- [x] Add an optional, isolated embedding/reranker knowledge runtime with a
  CPU-first RTX 3090-safe profile, bounded hybrid retrieval, lexical fallback,
  lifecycle controls, and a visible acceptance benchmark.
- [x] Install and certify Qwen3 Embedding 0.6B Q8_0 plus a classifier-head
  Qwen3 Reranker 4B Q4_K_M on CPU/system RAM. Embedding relevance separation,
  reranker separation, throughput, hashes and rejected broken conversions are
  recorded in [32-knowledge-embedding-runtime.md](32-knowledge-embedding-runtime.md).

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
- [x] Scope release rebuild shutdown to the matching IB process and its
  managed llama-server child; leave unrelated llama-server processes alone.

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

- [x] Use cached HF sidecars for richer model/profile hints. The scanner now
  reads the bounded local `config.json`, `generation_config.json`, and
  `tokenizer_config.json` snapshots without network I/O. Model details expose
  upstream/base identity, architecture, context, Transformers version,
  generation hints, and the active revision while keeping GGUF headers and
  explicit settings authoritative. Applying a sidecar update triggers a scan
  so the new facts appear immediately, and `/v1/models` plus model detail
  responses expose the same fields to HelixClaw and other API clients.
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
- [x] Replace the legacy Qwen-Image-2512 default with the validated Unsloth
  Qwen-Image 2.1 Q4_K_M stack at 1024x1024, 20 steps, CFG 6, Euler, and
  resolution-dependent flow scheduling.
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
- [x] Complete the remaining Qwen-Image 2.1 Phase 5 fault matrix.
  Current evidence is recorded in
  [30-qwen-image-21-phase5-certification.md](30-qwen-image-21-phase5-certification.md).
  - [x] Real reference-image generation.
  - [x] Full FIFO queue, overflow, queue-position, and idempotency checks.
  - [x] Queued and active cancellation with one native process maximum.
  - [x] SSE reconnect/poll parity and client-disconnect continuation.
  - [x] Abrupt app restart, interrupted-job recovery, and orphan cleanup.
  - [x] Exact Qwen3.8 restoration between the completed queue cycles.
  - [x] Preserve midway desktop chat input in a visible per-conversation FIFO,
    then drain it serially only after the image FIFO is empty and Qwen3.8 is
    restored.
  - [x] Qwen-Image 2.1 timeout, native crash, CUDA OOM, and invalid-output
    injections.
  - [x] Longer repeated Qwen-Image 2.1 swap soak (ten exact restoration cycles).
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

## 10. Inference observability and logs

- [x] Replace the raw event wall with a default exploded request trace map.
- [x] Add searchable request history, a semantic timeline, and a cleaned
  terminal view without losing raw/JSON diagnostics.
- [x] Reconstruct fragmented OpenAI tool-call deltas into one logical call.
- [x] Keep serial tool calls distinct when each model turn reuses tool index 0.
- [x] Emit correlated desktop-tool start/result events with completion status
  and elapsed time, and attach results to their tool nodes.
- [x] Add request, event, tool, file, and error totals plus JSON trace export.
- [x] Allow older traces to be inspected while a different request continues
  generating without snapping selection back on every token.
- [x] Add a bounded, explicitly enabled redacted trace archive in the desktop
  WebView's on-disk application storage. It retains structural metadata,
  counters, tool names, statuses, and durations across restarts while removing
  prompts, visible output, reasoning, paths, arguments, results, and errors.
- [x] Add side-by-side trace comparison for live and archived requests,
  including metric deltas and shared/added/removed tool sets.

## 11. Long-context and selective knowledge

- [x] Measure Qwen3.8-27B Q4_K_M at 35K/65K/96K/131K on the RTX 3090,
  checking effective K/V precision, VRAM, latency and early/middle/late recall.
  See [33-qwen38-long-context-3090-2026-10-19.md](33-qwen38-long-context-3090-2026-10-19.md).
- [x] Offer opt-in 65K/96K/131K Q8 text-only load profiles without changing
  the normal 35K/FP16/vision default.
- [x] Add a per-chat pinned brief for durable goals and decisions, improve
  follow-up retrieval queries, and exclude generic words from lexical matches.
- [ ] Run repeated real-document synthesis, contradiction and coding probes
  at 65K/96K/131K before calling any quant equally capable across the window.

## 12. Image runtime refresh and local voice

Working plan and acceptance gates:
[35-image-voice-upgrade-2026-10-19.md](35-image-voice-upgrade-2026-10-19.md).

- [x] Stage and SHA-256-verify a post-September-25 stable-diffusion.cpp CUDA
  runtime alongside the current pinned binary; retain the old runtime for
  rollback.
- [x] Prevent Settings detection and startup migration from silently
  selecting a merely newer staged runtime before visual certification.
- [ ] Compare same-seed Qwen-Image 2.1 generations at 1024 px for bright
  highlights, RGBA output, reference editing, speed, and VRAM. Certify the
  chat unload/image generation/exact restore path before promoting the binary.
  Highlight and RGBA old/new lab runs passed on 20 October; the new build is
  faster/lower-VRAM but darker in the highlight sample. Reference editing and
  the app's swap/cancel/restore path remain open, so production stays pinned.
- [ ] Benchmark FLUX.2 Klein 4B as an optional fast-image preset. Keep
  Qwen-Image 2.1 as the quality default unless local evidence justifies a
  change.
- [x] Add an isolated, pinned, CPU-only Qwen3-ASR/Qwen3-TTS voice lab with
  download integrity checks and non-destructive smoke commands.
- [x] Verify both voice model/projector pairs by SHA-256 and pass a local
  TTS-to-ASR English sentence round trip without unloading the 27B chat model.
- [ ] Implement local push-to-talk transcription with Qwen3-ASR and explicit
  recording/permission/error states, then test accuracy and cancellation.
- [ ] Implement opt-in read-aloud using Qwen3-TTS, with voice preview,
  interruption, and clear user consent for any voice-cloning workflow.
- [ ] Serialize image, speech, and 27B chat GPU ownership; cover mid-turn
  input, failure recovery, and no ghost process/port leakage.

# InferenceBridge Agent Reliability Tracker

Source plan: `C:\Users\richa\Desktop\Ai master plan\ai updates.md`

## Direction

InferenceBridge is the reliability gateway. It should clean, repair, validate,
measure, and route model responses so orchestrators do not have to trust raw
model text.

## Current Status

| ID | Task | Status | Notes |
| --- | --- | --- | --- |
| IB-001 | Canonical model response wrapper | Done First Pass | Added `CanonicalModelResponse` for chat/responses API replay records with raw/visible/reasoning text, tool calls, usage, timings, backend, and correlation IDs. GUI chat can adopt it next. |
| IB-002 | Think-tag cleaner | Done | `normalize::think_strip` handles standard/Qwen tags and orphan closing tags; streaming and saved-message display also hide leaks. |
| IB-003 | JSON extractor | Done | `normalize::agent_action::extract_first_json_value` extracts first object/array from noisy model output. |
| IB-004 | JSON repair pipeline | Done | `normalize::json_repair::repair_json` is reused by the new action validator. |
| IB-005 | Schema validator | Done | Added strict AgentAction schema validation in `normalize::agent_action`. |
| IB-006 | Retry formatter prompt | Done First Pass | Tool-argument repair prompt is now built by a testable formatter with deterministic sampling and strict JSON-only instructions. |
| IB-007 | Backend fallback router | Not Started | LM Studio proxy exists, but automatic fallback routing is not implemented. |
| IB-008 | True token/sec metrics | In Progress | Context tab now shows live prefill/decode/end-to-end rates, active request age, scheduler pressure, KV pressure, and GPU memory. Stream latency and perceived UI speed still need backend event timing. |
| IB-009 | Timeout and cancellation | In Progress | Streaming has first/inter-token timeouts and `/v1/inference/cancel`; non-stream request timeout policy still needs tightening. |
| IB-010 | Streaming stabiliser | Not Started | Need buffered flush control. |
| IB-011 | Replay logs | Done First Pass | Non-stream and streaming `/v1/chat/completions` plus `/v1/responses` append JSONL replay records under the user data `InferenceBridge/replay/api-replay.jsonl` path. |
| IB-012 | Model health endpoint | In Progress | `/v1/health`, `/v1/metrics`, `/v1/runtime/status`, and `/v1/runtime/doctor` exist; `/health/models` and `/health/backend` aliases remain. |
| IB-013 | Completion failure diagnostics | Done First Pass | On `/completion` send/stream failures, capture backend port/model/ctx, post-failure `/health`/`/slots`/`/props` probes, active slot state, and last llama-server stderr lines. |
| IB-014 | Same-model context reuse | Done First Pass | If the same model is already loaded with equal or larger ctx, reuse it and log the skipped lower-ctx request instead of reloading down and mutating parent agent runs. |
| IB-015 | Request correlation IDs | Done First Pass | Replay records include internal request ID plus optional client correlation IDs from `x-request-id`, `x-correlation-id`, `x-trace-id`, Mauler headers, top-level body, `metadata`, or `extra`. |
| IB-016 | Log marker assertions | Done First Pass | Added replay-level tests that flag `<|tool_call>`, `<channel|>`, `<turn|>`, and doubled native tool blobs. Next: assert UI/live log visible text exports. |
| IB-017 | Tool schema torture tests | Done First Pass | Added typed tool tests for string integer/boolean/array/object coercion plus enum and required-field validation errors. |
| IB-018 | Context pressure regression | Planned | Inject huge tool outputs before the next model turn and assert deterministic compaction or clear preflight failure. |
| IB-019 | Browser benchmark verification | Planned | Verify DOM load, console cleanliness, search, type filter, duplicate team blocking, and max-team rejection for benchmark apps. |
| IB-020 | Stop/unload lifecycle hardening | Done First Pass | Stop/unload uses one serialized lifecycle path, publishes pending/finalizing progress without holding the shared state lock, and treats an already-exited child as clean success. Follow-up: add subprocess regression coverage for slow shutdown, port release, and ghost-process cases. |
| IB-021 | Audit #3 context/override sniffing | Done | Unknown numeric/nested fields no longer trigger context-size or load overrides; explicit top-level/options fields still work. |
| IB-022 | Audit #4 API auth bypass | Done | API key middleware now covers `/api/v1/*` and proxy fallback; only exact health routes and OPTIONS are exempt. |
| IB-023 | Audit #5 safe port eviction | Done | Startup eviction only kills recognized `llama-server` / `inference-bridge` owners and refuses unknown/self PIDs. |
| IB-024 | Audit #1/#2/#22 request cancellation lifecycle | Done | Per-request cancellation tokens, stream-lifetime scheduler permits, disconnect drop guards, and receiver-closed shutdown are complete. `POST /v1/inference/cancel/:request_id` and the Logs **Stop selected** action cancel one request without interrupting others; Logs reports the total live-request count and retains the all-request emergency stop separately. Isolation tests prove a sibling request remains registered and running. |
| IB-025 | Audit #6 Windows process/RAM queries | Done First Pass | Replaced WMIC calls with PowerShell `Get-CimInstance` for managed process cleanup, llama-server process listing, and system RAM detection; process listing keeps its `tasklist` fallback. |
| IB-026 | Audit #7 `/v1/completions` streaming flag | Done First Pass | `/v1/completions` now rejects `stream: true` with a clear 400 instead of returning non-stream JSON to streaming clients. Full SSE support remains a follow-up. |
| IB-027 | Audit #8 non-stream request timeout | Done First Pass | Added a 600s overall timeout around non-stream llama `/completion` and `/v1/chat/completions` calls while leaving streaming on its dedicated timeout path. |
| IB-028 | Audit #9 finish reason length mapping | Done First Pass | Propagates llama.cpp `stopped_limit` / limit-like `stop_type` through non-stream and streaming paths and maps it to OpenAI `finish_reason: "length"` unless tool calls take precedence. |
| IB-029 | Audit #14 stream usage semantics | Done First Pass | `stream_options.include_usage` now defaults false and, when true, emits a separate usage chunk with `choices: []` before `[DONE]`. |
| IB-030 | Audit #27 unknown model status | Done First Pass | Unknown plain cloud/API model names now return OpenAI-style 404 `model_not_found`; active-model aliases still reuse the loaded model and plausible local GGUF/path requests may still attempt JIT load. |
| IB-031 | Audit #10 safer API model matching | Done | API model resolution no longer uses registry substring matching; active models carry a normalized `RuntimeModelRef`; completion-request autoload/swap is opt-in and refuses to race active generation. Explicit `/v1/models/load` remains available. |
| IB-032 | Audit #12 stream replay trace cleanup | Done First Pass | Streaming replay traces no longer duplicate reasoning deltas as synthetic `<think>...</think>` blocks because raw backend deltas are already captured. Follow-up: gate parser hiding/truncation heuristics by model profile. |
| IB-033 | Audit #11 API compaction visibility | Done First Pass | Chat completion compaction returns metadata and surfaces `x-inference-bridge-compacted`, `x-inference-bridge-compacted-messages`, and `x-inference-bridge-compaction` response headers. Follow-up: add a config switch/default policy for API compaction. |
| IB-034 | Audit #13 tool-argument repair control | Done First Pass | Tool-argument repair is controlled by `server.tool_argument_repair_enabled` (default true), remains bounded to one pass, and logs when repair is disabled or attempted. |
| IB-035 | Audit #16 default context wiring | Done First Pass | The shared backend load path now applies `server.default_ctx_size` when no explicit request context is provided, so GUI loads and API-triggered loads inherit the configured default. |
| IB-036 | Audit #17 session-only startup port fallback | Done First Pass | Startup fallback still uses a free session port when configured 8800 is unavailable, but no longer rewrites or saves `server.port` in config. |
| IB-037 | Audit #18 safe mmproj auto-pairing | Done | Strongly named projectors still require a matching model-family token score. Standard generic files such as `mmproj-F32.gguf` are also accepted when they are colocated in an unambiguous dedicated model directory; recursive cross-repository pairing remains strict. Regression tests cover both the valid Qwen3.6 layout and an ambiguous mixed-model directory. Live validation on 2026-07-15 loaded `Qwen3.6-27B-UD-IQ3_XXS.gguf` with its colocated `mmproj-F32.gguf`; llama.cpp reported vision/video modalities and correctly read a controlled image. |
| IB-038 | Audit #19 UI stream render coalescing | Done First Pass | GUI chat stream deltas now buffer in refs and flush on `requestAnimationFrame`, removing per-token `flushSync` renders while flushing immediately on done/error. |
| IB-039 | Audit #20 frontend poll cadence | Done First Pass | Expensive frontend polls now run on a gentler 5s cadence for model status, context status, and GPU stats while existing model/API events still trigger immediate refreshes. |
| IB-040 | Audit #23 preserve launch model stats | Done First Pass | GUI chat no longer rewrites `model_stats` after each turn; launch-derived model context stays intact and chat speed is stored in `last_generation_metrics`. |
| IB-041 | Audit #24 deferred GUI user persistence | Done First Pass | GUI chat appends the user turn to the prompt in memory and only persists the user/assistant pair after generation succeeds, preventing failed sends from duplicating on retry. |
| IB-042 | Audit #28 health wait watches child | Done First Pass | `wait_for_healthy` now takes `&mut self` and calls `poll_exited()` inside the health loop so it returns immediately if llama-server exits before becoming healthy. |
| IB-043 | Audit #26 constant-time API-key comparison | Done First Pass | API key comparison uses the local `constant_time_eq` helper and has regression coverage. |
| IB-044 | Audit #25 transparent proxy quality | Done First Pass | Backend proxy reuses a shared reqwest client, forwards non-hop-by-hop request/response headers, raises the body cap to 128 MiB, and streams backend response bodies instead of buffering them. |
| IB-045 | Audit #21 keyed live stream status | Done First Pass | Process status exposes keyed `live_streams`, derives the current stream from the latest running/streaming snapshot, and the Logs page seeds from the full stream list instead of only the legacy singleton. |
| IB-046 | Audit #15 shared headless model load | Done First Pass | Headless `--model` now routes through `backend_load_model_with_overrides`, so launch preview, model stats, loading generation, and context tracking follow the same path as GUI/API loads. Follow-up: remove the quarantined legacy duplicate loader after smoke testing. |
| IB-047 | Audit #29 parse trace helper consolidation | Done First Pass | Parse-trace construction is centralized in `normalize::parse_trace` and reused by GUI chat, chat completions, text completions, and responses. Follow-up: continue consolidating quant/name matching and process-port parser helpers. |
| IB-048 | Audit #30 first structural split | Done First Pass | Moved parser/parse-trace policy out of `api/completions.rs` and `commands/chat.rs` into `normalize::parse_trace`; larger transport/UI splits remain follow-up work. |
| IB-049 | Qwen3.6 unified multimodal detection | Done | Backend and frontend offline fallbacks now classify every Qwen3.6 variant as multimodal, including plain 27B GGUF filenames without `VL`, `vision`, or cached Hugging Face metadata. Runtime readiness remains a separate mmproj check. |
| IB-050 | Native multimodal API routing | Done | Image-bearing `/v1/chat/completions` requests now remain OpenAI content-part requests and proxy to llama.cpp's native multimodal endpoint. This avoids the obsolete `/completion` `[img-N]` plus `image_data` path that silently dropped visual input on current libmtmd builds. The route preserves scheduling, cancellation, status/content type, SSE, live traces, and usage metrics. Live JSON and SSE tests through public port 8800 both read `GREEN | HELIX 73` exactly with 252 prompt tokens. The original image-free control used the normalized route; IB-051 subsequently moved all effective `Qwen3_5` chat semantics to native Jinja. |
| IB-051 | Native Tess/Qwen3.5 chat routing | Done | Tess and all effective `Qwen3_5` chat-semantic surfaces now use llama.cpp's native `/v1/chat/completions` route. Desktop Chat preserves structured text/image history and reasoning; Chat Completions, Responses, and Messages additionally preserve structured tools and tool results. Embedded Jinja and load-time `--reasoning on/off` therefore apply consistently, while InferenceBridge records live Text, Think, tool-call, raw, usage, and completion events. Raw `/v1/completions` remains a raw-prompt compatibility surface. |
| IB-052 | Startup-safe context polling | Done | Context polling now verifies llama-server health before requesting `/slots`, so model startup/reload no longer emits a misleading 503 fallback warning while the backend is still loading. Healthy runtimes can still fall back to `/props` when `/slots` is genuinely unavailable. |
| IB-053 | Strict native 32K compaction | Done | Native Chat, Responses, Messages, and desktop Qwen3.5 routes compact complete conversation turns without orphaning assistant/tool exchanges, pin system/developer instructions and the newest turn, reserve the real requested output budget, account for images/tool schemas/response formats, and reject irreducible overflow clearly. |
| IB-054 | Public model-load control parity | Done | `/v1/models/load` now maps the load dialog's runtime controls, including GPU layers, threads/batches, Flash Attention, slots, Q8 KV types, unified KV, context shift, Jinja/reasoning/template choices, mmproj attachment, and explicit reload. Unknown flattened fields are no longer silently mistaken for active overrides. |
| IB-055 | Restart-safe model downloads | Done | Model Hub download metadata is written atomically to the app support directory. Startup reconciles saved jobs with the real `.part` length, automatically resumes transfers that were active at exit, preserves explicit pauses, and persists cancel, completion, discard, and Clear Done state. Download Manager merges restored state without overwriting newer live progress events. |
| IB-056 | Per-request template kwargs do not force a model reload | Done | Standard llama.cpp `chat_template_kwargs` stays attached to the completion request and is no longer classified as a managed-runtime launch override. Only the explicit IB extension `chat_template_kwargs_json` participates in launch-preview matching. Regression tests cover both cases. A rebuilt desktop release reused the already-loaded Qwen3.6 model and returned `HELIX_READY` for the exact HelixClaw request shape that previously returned 503 while Automatic model changes was off. |
| IB-057 | Reconcile abandoned SSE stream status | Done | Dropping an SSE response before polling, before upstream headers, or after its first output now reaches request-scoped cleanup through `GenerationDropGuard`. Runtime-status collection additionally treats the cancellation registry as authoritative: any legacy `running`/`streaming` history without a registered request is reconciled to `disconnected`, stale `active_generation` and session ownership are cleared, and genuine registered work remains untouched. Focused regressions cover all of those boundaries. |
| IB-058 | Gemma 4 long native tool-string normalization | Done | Gemma 4 native `<|"|>...<|"|>` arguments are scanned as opaque strings, so HTML/JS commas, colons, braces, quotes, Unicode, and newlines no longer become fake argument keys. A conservative recovery also accepts the observed upstream malformed boundary where a long `<|"|>` value is closed by a Markdown backtick immediately before one valid trailing argument. Arbitrary malformed calls remain suppressed. Regression fixtures cover both the valid multiline form and the exact backtick-closed form. A rebuilt release returned a real 5,944-character `append_file_chunk` call with exactly `content,path`, and HelixClaw then passed the 6,648-byte production file-readiness path twice. |
| IB-059 | Windows headless tray and instance handoff | Done | Windows `serve` now uses the same hidden Tauri host, app state, tray icon, and named singleton as the GUI. The tray opens the full UI and provides explicit exit; window close hides to tray; launching IB again restores/focuses the existing HelixClaw-owned instance instead of binding a second API on the same port. |

## Done This Pass

- Added strict AgentAction extraction, repair, and validation module.
- Added `POST /v1/reliability/agent-action/validate`.
- Added tests for noisy output extraction, think-tag stripping, invalid text rejection, and confidence bounds.
- Upgraded the Context tab into a live runtime stats view using runtime status, context status, generation metrics, scheduler pressure, and GPU memory.

## Recent Related Work Already In Tree

- Fixed orphan `</think>` leaks in streaming and saved chat rendering.
- Improved managed-model API reuse so external apps do not reload the same GGUF on every chat/tool-call turn.

## HelixClaw project smoke (2026-08-09)

- Rebuilt and visibly restarted the desktop app on port 8800, then explicitly
  loaded `Huihui-Qwen3.6-27B-abliterated-ggml-model-Q4_K.gguf` for the saved
  `QWEN3.6-CODER` profile. The requested 35,000-token context was loaded as
  35,072 tokens by the runtime.
- Before IB-056, a normal HelixClaw request containing per-completion
  `chat_template_kwargs` was rejected with 503 because it was incorrectly
  treated as requiring a managed model reload. After the fix and release
  restart, that same request completed normally without a reload.
- `cargo fmt --all -- --check`, `cargo check`, the release build, and all 63
  frontend tests passed. Rust test targets compiled, but Windows could not start
  the test executables because of the repository's existing
  `STATUS_ENTRYPOINT_NOT_FOUND (0xc0000139)` loader problem.
- A real HelixClaw project then generated a runnable Three.js artifact through
  InferenceBridge. Its independent browser gate passed all 18 checks at desktop
  and mobile sizes with working WebGL/orbit interaction and no console or page
  errors. Visual inspection still found the roof-tile strips misaligned and
  extending beyond the roof. HelixClaw's verifier found that issue too, but its
  corrective Coder was forced into a read-only tool scope. HelixClaw therefore
  correctly remains failed; its tool-scope and orchestration-state defects are
  recorded in `AGENTIC_RELIABILITY_ISSUES.md`, not as InferenceBridge failures.
- Final post-check inference returned `FINAL_READY`; the scheduler reported zero
  active and queued requests. The same check exposed the non-blocking stale
  stream-status defect now tracked as IB-057.

## Gemma 4 26B tool stabilization (2026-08-09)

- Exact model: `Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf`.
  The installed GGUF and colocated BF16 projector match the current HauhauCS
  repository revision/files. No newer sidecar template is published, so the
  embedded `gemma4` Jinja template remains authoritative.
- The local runtime remains llama.cpp `b10273`. The current `b10333` release is
  newer but does not contain a documented fix for the still-open upstream
  Gemma 4 long multiline tool-argument issue. Stability testing therefore kept
  MTP/drafting off, Jinja on, reasoning off, one slot, Flash Attention on, and
  F16 K/V cache. Tool sampling was deterministic (`temperature 0.1`, `top_p
  0.9-0.95`, `top_k 20-64`, `min_p 0`) without repetition penalty.
- Live direct regression: a model-generated 5,944-character HTML tool argument
  normalized to one `append_file_chunk` call with exactly two keys,
  `content,path`; the content retained DOCTYPE, Three.js, and closing HTML.
- Live HelixClaw readiness runs
  `3e54b51f-d19a-44e9-9437-e60ead9a63ac` and
  `c61181de-2407-4a23-90bb-d2df9ad0fc64` each passed all eight mandatory stages.

### Saved Qwen3.6/Gemma4 sampler defaults

- Qwen3.6 and Gemma4 direct-chat/API fallbacks now use the locally proven agent sampler:
  35,000 requested context, 8,192 maximum output, temperature `0.1`, `top_p 0.95`,
  `top_k 20`, `min_p 0`, and thinking disabled for tool turns.
- Presence pressure is disabled (`0.0`). HelixClaw supplies neutral repetition behavior
  for Qwen3.6 and omits repetition pressure for Gemma4.
- Qwen3.6 keeps these defaults when its GGUF architecture is reported as `qwen35`, while
  preserving the qwen35 parser/renderer selected from authoritative metadata.
  Both appended and exactly verified 6,648 bytes through the real create,
  append, verify, finalize, thinking-separation, and cleanup paths.
- A bounded real project then produced a 7,016-byte HTML dashboard with three
  clean tool calls and zero tool errors. HelixClaw's independent live browser
  check rendered 3 cards and 24 rows, changed the counter from 0 to 1, and
  reported no console errors.

## New Endpoint

`POST /v1/reliability/agent-action/validate`

Request:

```json
{
  "text": "raw model output",
  "think_tag_style": "qwen"
}
```

Response:

```json
{
  "object": "agent_action.validation",
  "valid": true,
  "action": {
    "step_id": "uuid",
    "role": "worker",
    "goal": "current objective",
    "action": "registered_tool_name_or_final_answer",
    "arguments": {},
    "expected_outcome": "what should change",
    "success_check": "how progress is verified",
    "confidence": 0.9,
    "next_step": "continue"
  },
  "repaired_json": {},
  "visible_text": "cleaned model output",
  "errors": []
}
```

## Next Implementation Order

1. Audit #30 follow-up: split request parsing, prompt build, streaming, tool extraction, selector list, load options, and advanced flags into dedicated modules/components.
2. Audit #29 follow-up: consolidate `extract_quant`, `names_match`, launch-preview matching, and process-port parsers.
3. Audit #15 follow-up: remove `legacy_headless_load_model` after smoke testing shared headless loads.
4. Audit #12 follow-up: stream parser profile gating for hidden/control markers.
5. Audit #11 follow-up: add a config switch/default policy for API compaction.
6. Audit #10 follow-up: make implicit API JIT load opt-in and queue swaps behind active generations.
7. IB-016 follow-up: assert UI/live log visible text exports for leaked native markers and doubled tool blobs.
8. IB-018: context pressure regression around huge tool outputs.
9. IB-020: stop/unload lifecycle hardening.

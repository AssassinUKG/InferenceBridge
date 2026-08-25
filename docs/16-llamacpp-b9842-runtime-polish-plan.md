# llama.cpp Runtime Compatibility Plan (through b10273)

Status: current; CUDA engine probe passed, model-level smoke test pending
Last reviewed: 2026-08-04

## Context

Current managed llama-server observed in `%LOCALAPPDATA%/InferenceBridge/bin`:

- Installed: `b10273` (`a6aa6f545`)
- Latest official release checked: `b10273`, published 2026-08-04
- Local GPU probe: CUDA backend sees the RTX 3090 with 24 GB VRAM

The downloader still matches the current official Windows packages:

- Windows x64 CUDA 12 server archive plus the matching CUDA 12.4 DLL archive
- Windows x64 CUDA 13 server archive plus the matching CUDA 13.3 DLL archive
- Windows x64 CPU fallback archive (`win-cpu-x64`; legacy AVX2 name also accepted)

## Goals

- [x] Keep the managed llama.cpp update flow compatible with current release assets.
- [x] Make speculative decoding clearer in Settings.
- [x] Expose self-MTP and DFlash as first-class spec presets.
- [x] Add an explicit `--reasoning-preserve` setting, off by default.
- [x] Keep quality-first defaults for Qwen on RTX 3090: CUDA, flash attention on, continuous batching on, parallel slots 1, q8_0 KV.
- [x] Adapt memory loading controls to the modern `--load-mode` interface while retaining compatibility with older runtimes.
- [x] Install `b10273` through IB and confirm version, feature flags, CUDA DLL loading, and RTX 3090 discovery.
- [ ] Complete a chat, tool, vision, and stop/reload model smoke test on `b10273`.

## July 2026 Release Audit

- `b10093`: DeepSeek4 chat-template/parser and tool-result ordering fixes. This is an upstream behavior improvement; IB needs compatibility coverage, not a new launch flag.
- `b10094`: llama.cpp can infer speculative type from Hugging Face draft-repo sidecars supplied with `-hfd`. IB already supports explicit local draft GGUFs; remote draft-repo convenience remains optional follow-up work.
- `b10098`, `b10099`, `b10103`, `b10106`, and `b10107`: backend-specific Hexagon, CUDA, and Metal fixes. These require no IB API changes.
- `b10105`: `--mmap`, `--no-mmap`, `--mlock`, and direct-I/O controls were consolidated under `-lm/--load-mode`.
- `b10142`: adds MiniMax-M3 text, sparse-attention, MTP, and mmproj vision support. This is optional model-family coverage for IB rather than a general runtime requirement.
- `b10144`: fixes resumable stream routing and cancellation during router-managed model loading. IB does not currently depend on llama.cpp's resumable WebUI routes.
- `b10145`: splits lock-only `mlock` from combined `mmap+mlock`; IB must detect the advertised combined mode to preserve its existing Memory Map + Memory Lock settings.
- `b10148`: fixes explicit draft-model precedence over automatic Hugging Face draft sidecars. IB's explicit local draft workflow benefits from the upstream fix without new arguments.
- `b10149`: test-only cleanup; no IB integration change.

## August 2026 Release Audit

- `b10152` and `b10212`: improve MTP/next-token tensor accounting and avoid loading MTP tensors when they are not used. IB's explicit `draft-mtp` workflow benefits without new arguments.
- `b10227`: adds llama.cpp's specialized Qwen3 parser. IB retains its own Qwen response normalization, while the embedded-template/native-server path benefits automatically.
- `b10238`: adds MTP support for Qwen3-Next. IB already probes MTP metadata and exposes `draft-mtp`; exact compatibility still must be checked against each released GGUF.
- `b10240`: announces a future llama-server default-port change from 8080 to 9931. IB is insulated because every managed launch supplies an explicit `--port`.
- `b10241` and `b10247`: fix a CUDA reduction race and dynamic split-graph input allocation, including wide MoE models. These are runtime fixes with no IB interface change.
- `b10242` and `b10273`: revise backend/history sampler behavior. IB never emits `--repeat-last-n=-1`; current launch profiles explicitly set repeat penalty and therefore need no migration.
- `b10259` and `b10269`: permit load-time tensor reshaping and fix DFlash reshape loading. Existing explicit DFlash support benefits automatically.
- `b10270`: adds Qwen3-TTS and changes the separate `llama-tts` binary. IB uses `llama-server`, so no integration change is required.

## Implemented Compatibility

1. [x] Probe the selected llama-server for `--load-mode`.
2. [x] Emit `--load-mode mmap`, `none`, or `mlock` on b10105+ builds.
3. [x] Detect b10145's `mmap+mlock` mode from runtime help and preserve combined mapping plus locking.
4. [x] Fall back to `--no-mmap` and `--mlock` when an older or unprobeable runtime is selected.
5. [x] Store effective mmap/mlock state in launch preview so UI parsing is not ambiguous across b10105 and b10145 semantics.
6. [x] Keep memory-lock and memory-map UI state consistent.
7. [x] Keep the earlier runtime polish:
   - `reasoning_preserve` in config, launch preview, and llama-server args.
   - Disabled speculation uses an empty `spec_type` and empty draft token settings.
   - Self MTP uses `spec_type=draft-mtp`, a blank draft model path, and `spec_draft_n_max=2`.
   - DFlash uses `spec_type=draft-dflash`, a user-selected draft model, and `spec_draft_n_max=8`.
   - Speculation remains off unless self-MTP metadata or a compatible draft model is present.
8. [x] Prefer the CUDA 12.4 Windows package deliberately rather than relying on upstream asset ordering.
9. [x] Pair CUDA runtime DLLs to the exact selected release and CUDA flavor; never mix CUDA 12 and CUDA 13 archives.
10. [x] Recognize the current `win-cpu-x64` fallback archive while retaining the legacy AVX2 name.
11. [x] Keep unknown future `Qwen3.x-27B` filenames on the safe Qwen parser/tool profile, defer context to GGUF metadata, and let authoritative `qwen35` architecture metadata upgrade unified-multimodal behavior.

## Qwen 27B Forward Readiness

As of 2026-08-04, the official Qwen model catalog and Qwen3 repository do not
announce a `Qwen3.8-27B` model. Treat the name as unconfirmed until an official
model card, config, tokenizer/chat template, and GGUF architecture are published.

InferenceBridge is prepared conservatively:

- any `Qwen3.x-27B` filename already receives the Qwen parser/renderer, reasoning, parallel-tool, and 262K safety ceiling;
- the GGUF's native context remains authoritative rather than guessing a new default;
- vision is not inferred from a rumored version number; it activates from known markers or authoritative unified architecture metadata and still requires a matching mmproj;
- MTP and DFlash remain opt-in and require model-compatible tensors/sidecars;
- when an official release appears, audit its architecture key, chat template, context length, mmproj naming, tool syntax, and recommended sampler values before adding a version-specific preset.

## Validation on 2026-08-04

- `llama-server --version`: `b10273` / `a6aa6f545`.
- `llama-server --list-devices`: RTX 3090 detected through CUDA with 24 GB VRAM.
- Explicit-port router smoke: `/health` returned HTTP 200 with `{"status":"ok"}` and shutdown was clean.
- Runtime help advertises `--load-mode`, quantized K/V cache types, `draft-mtp`, `draft-dflash`, and `--reasoning-preserve`.
- `cargo check --lib`, Rust formatting, and diff whitespace checks pass.
- Focused model-profile and KV-cache UI tests pass (14/14).
- Rust unit-test executables compile, but this Windows environment still exits before the harness with the existing `STATUS_ENTRYPOINT_NOT_FOUND` loader issue.
- TypeScript compilation and the full Vite production bundle pass after restoring the accidentally deleted `index.html`. Vite reports only a non-blocking large-chunk advisory.

## Runtime Recommendation

For Qwen3.6 27B on RTX 3090:

- Keep CUDA 12.4 unless the newer 13.3 stack is deliberately tested.
- Keep `flash_attn=true`.
- Keep `cont_batching=true`.
- Keep `parallel_slots=1` for agent stability.
- Keep `cache_type_k=q8_0` and `cache_type_v=q8_0` for quality.
- Keep speculative decoding disabled by default. For Tess-4-27B, use
  `draft-mtp` only with a matching separate `mtp-Tess-4-27B-*.gguf` draft; do
  not enable self-MTP on the ordinary main GGUF.
- Test DFlash only with a matching Qwen DFlash draft GGUF:
  `spec_type=draft-dflash`, `spec_draft_n_max=8-15`, draft model path set.

The current Tess-specific 32K, reasoning, tools, vision, and MTP decisions are
canonical in [docs/20-tess-4-27b-runtime-guide.md](20-tess-4-27b-runtime-guide.md).

## Next Work

1. Complete the b10273 chat, tool, vision/mmproj, and stop/reload smoke matrix with a known-good Qwen3.6/Tess GGUF.
2. ~~Keep one previous managed runtime and expose a rollback action.~~ Completed in source with install metadata and SHA-256 package identity; the next real update will create the first rollback snapshot.
3. Store the installed asset name, backend flavor, install date, SHA256, and feature-probe result.
4. Show concise managed-runtime release notes separately from InferenceBridge app updates.
5. Add regression smoke coverage for DeepSeek4 tool ordering and existing vision/mmproj reload behavior.
6. Re-run the model-family audit when Qwen publishes the rumored successor; do not pre-download weights or invent a model-specific template.
7. Consider `-hfd` only when IB adds remote Hugging Face draft-repository loading; explicit local drafts remain the safer default.

Do not enable `--reasoning-preserve` or speculative decoding by default. They
are model- and workflow-specific controls, not general quality improvements.

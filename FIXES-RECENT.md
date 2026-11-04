# InferenceBridge — FIXES-RECENT

Date: 2026-10-26
Status: **SOURCE UPDATE IMPLEMENTED — LIVE CORE PASSED; FINAL UI/CROSS-CLIENT/CANDIDATE GATES REMAIN**

## Qwen and speculative-decoding audit (2026-11-03)

The current installed-model and llama.cpp audit is captured in
`docs/37-qwen-speculative-decoding-audit-2026-11-03.md`. All four installed chat GGUFs whose tensor
tables contain native MTP heads—RVN, OrcaCyber Nano, Qwen3.8 Q4_K_M and Qwen3.8 UD-Q4_K_M—now have
explicitly verified, filename-independent self-MTP coverage. Tess has no MTP tensor evidence and
correctly remains disabled; the embedding model is not applicable.

IB now emits llama.cpp's current `--spec-draft-n-max`, `--spec-draft-n-min` and
`--spec-draft-p-min` arguments. The pre-refactor persisted maximum is migrated to the current maximum
field, while capability probing retains compatibility with an older custom runtime. CLI model output
now exposes `vision`, `self-mtp`, and `mtp-draft` capabilities for operator verification.
The common `mxbai-embed-*` filename form is also excluded from the chat-model list instead of being
misreported as a tool-capable chat model.

The rebuilt release app is now running against the operator-restored b11981 CUDA 12.4 package; the
b11981 CPU package is preserved in `bin-previous` as rollback. All four compatible models passed a
live RTX 3090 MTP x2 versus disabled comparison with byte-identical deterministic output. Decode
throughput improved from 39.36 to 73.79 tok/s for RVN (1.87x), 41.43 to 72.90 tok/s for OrcaCyber
(1.76x), 40.48 to 75.80 tok/s for Qwen3.8 Q4_K_M (1.87x), and 40.96 to 75.05 tok/s for Qwen3.8
UD-Q4_K_M (1.83x). Each launch used CUDA, one slot, the expected context, its vision projector and
native `draft-mtp` x2 without an external draft model.

RVN is restored as the final live model at 35,072 effective context with CUDA, self-MTP x2 and
`vision-ready` projector state. The exact `GPU MTP OK` control and API health both passed. The
official release channel had advanced from the initially reported b12102 to b12110, so b12110 was
downloaded, digest-verified and tested in IB's isolated candidate slot.

b12110 improved the projector-attached MTP path for OrcaCyber (93.20 versus 44.35 tok/s), Qwen3.8
Q4_K_M (86.06 versus 41.50 tok/s), and Qwen3.8 UD-Q4_K_M (89.97 versus 42.75 tok/s). All 154 draft
tokens were accepted and every output matched the exact deterministic control. RVN regressed,
however: b12110 MTP delivered only 25.59 tok/s versus 42.69 tok/s with MTP disabled and 73.66 tok/s
on the active b11981 MTP runtime. b12110 is therefore retained in `bin-candidate` and was not
promoted. b11981 CUDA remains active with RVN at 35,072 effective context, MTP x2 and `vision-ready`
projector state. The application-specific IDA Pro/Burp vision samples remain outstanding.

Final checkpoint validation passed 116 frontend tests, 455 Rust tests, strict all-target Clippy,
Rust formatting, the TypeScript/Vite production build and `git diff --check`.

## Upstream framework audit and first capability slice (2026-10-29)

The current llama.cpp, Unsloth Studio, LM Studio, Jan, Ollama, vLLM, and SGLang audit is captured in
`docs/36-upstream-runtime-and-framework-updates-2026-10-29.md`. It orders structured MCP image
results, a non-promoting llama.cpp candidate qualification, complete capability discovery, prompt
progress, conservative new-family profiles, a decision-model endpoint, probed runtime-efficiency
controls, and voice integration.

The first source slice is implemented: `/v1/models` now returns
`architecture.input_modalities`/`output_modalities`, preserves compatible upstream provider metadata
when supplied, and advertises image input for managed models only when the scanned model profile is
vision-capable. External providers with no modality metadata remain unknown rather than being
misreported as non-vision.
This does not replace `vision_runtime_ready`, so clients can still distinguish static model ability
from an attached projector. No runtime binary, live model, config, credential, or service state was
changed.

## Structured MCP image results — source slice (2026-10-29)

MCP image content is no longer flattened into base64 JSON text. IB now extracts PNG, JPEG, and WebP
blocks into a separate model-facing channel, validates base64 plus the declared file signature,
limits each image to 10 MiB and each result/tool loop to four images and 20 MiB, and passes them to a
vision-ready chat model as explicit multimodal evidence. Static model vision support and the active
projector must both be ready; otherwise the model receives a structured non-delivery reason.

Persisted tool cards and live `tool_result` events contain only MIME type, decoded size, SHA-256, and
an omission marker—not raw image base64. MCP error results use the same sanitization. Audio blocks
are also metadata-only until the separate audio runtime is implemented. Synthetic image evidence is
appended only after every tool result in the batch, preserving OpenAI tool-call/result ordering, and
is labelled as untrusted data that cannot expand permissions or scope.

Focused unit and real stdio MCP fixtures pass for preserved image delivery, hostile text containment,
MIME/signature mismatch, excessive image count, error-result redaction, and multimodal follow-up
construction. The complete Rust gate also passes (455 tests), together with
`cargo clippy --all-targets -- -D warnings`, `cargo fmt --check`, and `git diff --check`. A rebuilt
desktop plus live IDA Pro and Burp Suite screenshot test remains required before this slice is
production-qualified. No live runtime, model, config, credential, or service was changed.

## Implementation result (2026-10-25)

The source-controlled and safely testable work in this document has been implemented on
`codex/ib-recent-updates`. The pre-existing working tree was preserved first in checkpoint commit
`ebbe94b` and rollback branch `codex/ib-recent-checkpoint`. No Local AppData/Roaming configuration,
credential, model, active runtime, rollback runtime, database, or generated evidence was changed.

Completed in independently revertible commits:

- `f8535ec` — patched Markdown/Math/Mermaid dependencies and hostile-rendering coverage.
- `5dcd9e6` — pinned the known-good toolchain and added npm/Rust advisory CI gates.
- `8deb587` — exact reviewed cross-client aliases, content/profile identity binding, and coded auth
  and Runtime Doctor diagnostics.
- `a40b2c9` — coordinated Tauri 2.12.3 candidate and successful Windows release build.
- `460d6a8` — Rust 1.99.1 qualification, strict Clippy, formatting, and locked tests.

The final product slice adds the shared GPU owner, isolated llama.cpp candidate slot,
configuration-discovery hygiene, scroll containment, and UI code splitting. The complete final
suite below passed before this slice was committed.

## Chat reasoning control update (2026-10-26)

Chat's Generation controls now provide an explicit **Reasoning generation: On / Off** control for
reasoning-capable managed models. This is separate from **Show reasoning output**, which only
controls whether emitted reasoning is displayed. Changing generation mode reloads the active model
through a dedicated Tauri command, using the exact current launch snapshot and changing only the
reasoning mode. The control is disabled while a model, image handoff, active generation, or queued
request is in progress; the backend also rejects an active request instead of silently changing it.
The controls popup is height-bounded and vertically scrollable at smaller window sizes.

The focused snapshot tests prove that On/Off changes only `reasoning_mode`, forces a real reload,
and rejects unsupported modes. The complete validation passed with 115 frontend tests and 440 Rust
tests, plus TypeScript/Vite build, Rust formatting, strict all-target Clippy, and the Windows Tauri
release build. The rebuilt desktop app was restarted and NanoCyber restored at 32,768 context with
one slot and its vision projector attached. API health returned HTTP 200, while the canonical config
remained byte-for-byte unchanged at SHA-256
`3C61DB2B98DFB6711CEB5F0D454C636C7E4691E5594139223E13CFE2471ECEDB` and retained its original
2026-10-19 modification time. The live runtime intentionally remains at its prior `Auto` reasoning
mode until the operator chooses On or Off in Chat.

## Abandoned stream-state reconciliation (2026-10-26)

Runtime status no longer reconstructs an active generation from an orphaned historical SSE record.
Before reporting status, IB now checks every `running`/`streaming` record against the authoritative
request cancellation registry. Orphans become `disconnected`, stale singleton/session ownership is
cleared, and registered work remains active. This complements the existing response-body drop guard,
which already closes requests dropped before upstream headers, before the body is polled, or after
the first output. Focused regressions cover orphan repair, active-request preservation, and the
unpolled-body disconnect path. `IB-057` is closed in the reliability tracker.

## Request-scoped cancellation (2026-10-26)

IB can now cancel one generation without stopping unrelated Chat or API work. The new authenticated
`POST /v1/inference/cancel/:request_id` route and Tauri command share the same request-scoped state
transition. Logs shows the number of concurrent live requests and provides **Stop selected** for the
request currently being inspected; the existing unscoped stop remains the deliberate emergency stop.
The cancellation metric increments once, the selected stream becomes `cancelled`, and sibling
request tokens, registry entries, and running status remain intact. This completes `IB-024`.
The combined batch passed 116 frontend tests, 443 Rust tests, strict all-target Clippy, the Vite
production build, and the Windows Tauri release build. After restart, the scoped and emergency
cancel routes both passed their idle safety smoke, NanoCyber returned healthy at 32,768 context with
one slot and vision attached, and the canonical config hash/timestamp remained unchanged.

## Live qualification update (2026-10-25)

The rebuilt release executable was launched directly from
`src-tauri/target/release/inference-bridge.exe`. Startup preserved the canonical Local AppData
configuration byte-for-byte: SHA-256 remained
`3C61DB2B98DFB6711CEB5F0D454C636C7E4691E5594139223E13CFE2471ECEDB`, and its modification time
remained 2026-10-19 19:19:47. No live setting or credential was rewritten.

Live checks completed against port 8804 and active llama.cpp b11218:

- Unauthenticated health and authenticated model discovery passed; six installed models were
  returned and authentication remained enforced on protected routes.
- The exact `OrcaCyber-Nano-1.0-AI-Defense-Mix-15.7G.gguf` artifact loaded in 17.6 seconds at the
  preserved 32,768-token profile. Active model detail reported `supports_vision: true`,
  `vision_runtime_ready: true`, and `mmproj_status: vision-ready`.
- A real 267,517-byte InferenceBridge screenshot completed through `/v1/chat/completions` in 8.63
  seconds with 2,251 prompt/image tokens. NanoCyber identified the InferenceBridge Context view,
  its telemetry/Compact controls, and the clipped right edge. This qualifies the API/projector path
  with an ordinary UI screenshot; it does not replace the still-required IDA and Burp samples.
- Text generation returned the exact `IB_TEXT_OK` control. Streaming returned HTTP 200
  `text/event-stream`, 33 SSE events, a clean `[DONE]`, and the exact reconstructed sequence.
- Cancellation stopped one active long stream, health remained `ok`, unload changed health to
  `no_model`, and reload restored `ok` plus vision readiness. The configuration hash remained
  unchanged throughout.
- Explicit `force_reload` restored the backend after client testing to an actual and advertised
  32,768-token slot; the load response, model stats, launch preview, and `--ctx-size` argument all
  agreed.
- Runtime Doctor, the agent-action validator, and Anthropic `/v1/messages` were reachable with
  authenticated HTTP 200 responses. The validator correctly rejected the non-UUID Doctor fixture
  step ID rather than accepting malformed action identity.
- HelixClaw Doctor passed against its existing config when supplied through
  `HELIXCLAW_CONFIG_PATH`; a real direct, one-iteration call authenticated through IB and streamed
  `HELIX_IB_OK`. HelixClaw's selected agent requested its configured 35K context temporarily, and
  IB was restored to 32,768 afterward. The tested HelixClaw binary does not discover the existing
  config without that explicit environment path, which remains a HelixClaw-side follow-up.
- After explicit approval, the existing IB credential was copied without printing it into Mauler's
  provider secret store under `inference-bridge`. The previous secret file is preserved as
  `provider-secrets.json.bak-20261025-201045`; IB authentication and every protected live setting
  remained unchanged.
- Mauler's real `llamacpp` client initially proved the stored credential was present but returned
  HTTP 401 because that constructor bypassed the provider-secret resolver. The constructor now uses
  the same environment-first/stored-secret resolution path as the other clients, with a regression
  test for both stored-secret use and environment precedence. The full backend package passed and
  `build/bin/TheMauler.exe` was rebuilt.
- The authenticated Mauler-to-IB smoke then passed model discovery (six models), exact NanoCyber
  model reuse at 32,768 context, streamed text (`MAULER_IB_OK`), cancellation, and vision using the
  same 267,517-byte screenshot. Through Mauler's multimodal message path NanoCyber identified the
  application and the vertically clipped `Compaction and Pressure` area. No credential value was
  logged or included in test output.

Still requiring operator-visible or separately authorised evidence:

- Scroll every affected native GUI workspace at the target window size and confirm the bottom
  controls are reachable. Source tests and the rebuilt app are ready, but native visual inspection
  is not represented as completed automatically.
- Send representative IDA Pro and Burp Suite screenshots through the normal Chat attachment path:
  `+` (Add to chat) → `Attach image`.
- Run the long-context quality repetitions and isolated llama.cpp candidate matrix before any
  candidate promotion.

What remains intentionally external/live rather than silently claimed complete:

- Download and repeatedly qualify the isolated llama.cpp candidate against the full matrix. The
  official llama.cpp release channel currently uses `bNNNN` tags (the latest observed during this
  update was `b11873`), not a `v0.7.0` release tag. The source now stages the selected compatible
  release into `bin-candidate`; it does not promote it automatically.
- Keep Mauler's provider-secret regression in its backend test suite; the approved credential
  transfer and authenticated text/vision/cancellation smoke now pass.
- Run real-model 65K/96K/131K quality repetitions and the live IDA/Burp vision and reference-edit
  swap/cancel/restore matrix. The ordinary screenshot projector smoke now passes, but it cannot
  substitute for those application-specific GPU tests.

## Purpose

This document is now both the staged plan and the implementation/qualification record for the
2026-10-25 audit. Source changes remain reversible, and no phase may modify the active application
configuration or replace the working runtime without an explicit promotion step.

## User settings that must remain unchanged

The canonical live configuration is the user's Local AppData configuration. Preserve its exact
values, including:

- Port `8804` and the configured `0.0.0.0` bind address.
- Local/LAN accessibility choice, API key, allowed origins, and CORS behaviour.
- Model scan directories, default context, one-slot configuration, GPU layers, Flash Attention,
  chat template/Jinja, reasoning preservation, KV-cache types, image settings, knowledge models,
  desktop-tool settings, paths, and saved tokens.
- API model-autoload and full-access choices. They may be discussed as optional security/reliability
  changes, but they are not part of an automatic dependency migration.

Do not copy defaults from the repository configuration over the live configuration. If a new
version requires a migration, present an exact field-by-field diff and obtain separate approval.

## Current verified baseline

- Implementation branch: `codex/ib-recent-updates` (baseline was `master`).
- Last committed baseline observed: `cb07fc4047ea7bd655101e883b4bda698d687d8f`.
- Working tree at audit time: 83 modified/staged entries and 18 untracked entries. Treat them as
  user work.
- Frontend/Node tests: 114 passed after the security and scroll additions.
- Rust tests: 438 passed after the GPU-owner and candidate-slot tests.
- Production frontend build passed. The startup chunk fell from approximately 1.49 MB to 311 KB;
  heavy workspaces are lazy chunks. Chat is a separate approximately 589 KB chunk and Mermaid's
  optional ELK renderer remains a separate approximately 1.47 MB on-demand chunk.
- Live API smoke was skipped because InferenceBridge was not running during the audit.
- Managed llama.cpp current slot: b11218 (`33c923db1`). The directory named `bin-previous` contains
  b11379, which is newer than the active build; retain it until the rollback/candidate naming is
  deliberately reconciled.
- NVIDIA Studio driver 616.92 is current and appropriate for the RTX 3090/CUDA llama.cpp path.

## Cleanup already completed

On 2026-10-25, five stale `.part` model downloads were moved to the Windows Recycle Bin after their
paths were verified under the LM Studio model cache. Total removed size: 2,875,767,909 bytes
(approximately 2.68 GiB). They covered an old DeepSeek Coder fragment, two incomplete Qwen3.5 4B
files, and two incomplete uncensored Qwen3.8 files.

No `.part` or `.old` files were found in the repositories or Mauler's private config. The following
were intentionally retained because they are not safely classifiable as junk:

- `bin-previous` and all runtime rollback material.
- Roaming/Local configuration and `.bak-*` files.
- Untracked repository files and build evidence.
- Complete GGUFs, projectors, download metadata, and live state databases.

Any further deletion requires an explicit target list and approval.

## Immediate issues

### IB1 — Protect the dirty working tree — **complete**

Before an update:

1. Create a checkpoint branch or verified archive.
2. Separate existing functional work from generated output.
3. Record the current config path, active runtime version, model inventory, hashes, and passing
   test commands without copying secrets into the repository.
4. Retain the current executable/runtime as a rollback slot throughout every candidate phase.

### IB2 — Fix critical frontend dependency advisories — **complete**

The production tree resolved DOMPurify 3.4.12 and vulnerable KaTeX versions. The audit reported six
production findings: one critical, one moderate, and four low.

Plan:

1. Update direct DOMPurify to 3.4.17 or newer patched 3.4.x.
2. Move direct KaTeX to a patched 0.19.x release.
3. Review Mermaid, `rehype-katex`, `remark-math`, and their transitive KaTeX constraints. Prefer
   compatible package upgrades; use an override only if their tests prove the newer KaTeX works.
4. Run `npm audit --omit=dev`, all 110 frontend tests, TypeScript, the production build, and manual
   hostile Markdown/SVG/MathML/Mermaid rendering probes.
5. Commit this security fix separately from Tauri or UI refactoring.

Acceptance: no high/critical production advisories and no raw or sanitized model output can execute
script/event/navigation payloads in the WebView.

### IB3 — Repair cross-app model identity contracts — **source complete; live clients pending**

- HelixClaw expects an exact Qwen3.5 4B fast-model filename that is absent from the configured scan
  directory.
- Mauler's unrestricted profile names a generic uncensored Qwen3.8 artifact, while the verified
  installed artifact uses the RVN filename.

Plan:

1. Define exact stable aliases in one reviewed place or install the exact configured artifacts.
2. Never treat a merely similar filename as the requested model.
3. Validate model, projector, family template, context, thinking, native tool calls, streaming,
   cancellation, unload, and restoration for every alias.
4. Make readiness bind to the effective model/profile/hash, not only a display name.

### IB4 — Preserve authentication compatibility — **IB, HelixClaw, and Mauler live paths complete**

The live server keeps its API key enabled. HelixClaw has a matching configured credential. After
explicit approval, Mauler now has a stored `inference-bridge` credential while its provider retains
an empty `api_key_env`; the code correctly prefers a non-empty environment override when configured
and otherwise uses the stored provider secret.

Plan:

1. Do not weaken or remove server authentication.
2. [x] After user approval, store the matching credential through Mauler's provider secret store
   while retaining environment-variable precedence.
3. Add a diagnostic that distinguishes network failure, invalid key, missing key, missing model,
   and model-not-loaded states without displaying the credential.
4. Test authenticated health, models, chat, stream, cancel, load, and unload from both clients.

## Dependency and runtime update phases

### Phase IB-A — Pin and audit the existing toolchain — **complete**

- Add a repository `rust-toolchain.toml` so local builds and CI do not drift with `stable`.
- Add Rust advisory scanning (`cargo audit` or `cargo deny`) and production `npm audit` to CI.
- Preserve Node 24 compatibility and the current lockfile.
- Establish the old-version test baseline before changing versions.

The initial pin should match the known-good compiler. A Rust 1.99.1 bump is a separate phase.

### Phase IB-B — Tauri 2.12 candidate — **build-qualified; live UI smoke pending**

Update the coordinated Tauri set rather than mixing versions:

- Rust `tauri` to 2.12.3.
- JavaScript `@tauri-apps/api` to 2.12.3.
- CLI to 2.12.2.
- Compatible `tauri-build` and plugins after changelog review.

Verification:

- 430 Rust tests and 110 frontend tests.
- Production frontend and Tauri application builds.
- Startup, tray, window lifecycle, settings round-trip, file dialogs, shell permissions, API server,
  model load/unload, cancellation, updater/restart, and clean shutdown.
- Confirm no existing live setting is rewritten simply by launching the new build.

### Phase IB-C — Rust 1.99.1 candidate — **build/test-qualified; live smoke pending**

After Tauri is stable, change only the compiler pin and CI reference. Run formatting, Clippy,
locked builds/tests, Windows packaging, and the live application smoke. Keep this revertable without
reverting the Tauri security/dependency work.

### Phase IB-D — isolated current llama.cpp candidate — **staging implemented; qualification pending**

Do not overwrite b11218. Settings can now stage the newest compatible official `bNNNN` release in
`bin-candidate` while keeping the active and previous binaries. The former `v0.7.0` label was not an
official llama.cpp release tag and has been corrected. Candidate metadata records the server/CUDA
assets, hashes, backend flavour, install time, and probed flags. Promotion is deliberately absent
until the qualification matrix passes.

Qualification matrix:

- Preserve InferenceBridge's configured port; never inherit llama.cpp's new default port.
- Qwen3.8 aligned and RVN models, exact templates, thinking/non-thinking, preserved thinking.
- Required and automatic tool choice, parallel-call rejection/repair, malformed-argument repair.
- Streaming text/reasoning/tool deltas and final-message reconciliation.
- Request cancellation during prompt ingestion and generation, process cleanup, restart, and
  restoration of the previously loaded model.
- Image/projector input, reference edit, MTP interaction, and text-only operation.
- One slot at 35K plus opt-in 65K/96K/131K long-context profiles.
- Prompt-cache correctness and deterministic ownership. Do not enable multiple slots merely because
  the new runtime supports them.
- HelixClaw and Mauler end-to-end tests against the candidate.

Promote only after the full matrix passes repeatedly. Otherwise retain b11218 and record the exact
blocking regression.

## RTX 3090 model and GPU plan

- Retain one parallel slot as the stable default.
- Retain aligned Qwen3.8-27B Q4-class as the daily reliability profile.
- Retain RVN as an explicit unrestricted lane rather than a silent global default.
- Retain 35K/F16 as the normal profile.
- Keep 65K/Q8 as the faster long-context option, 96K/Q8 as the balanced long-document profile, and
  131K/Q8 only for cases where complete material is essential. All are text-only, one-slot, and MTP
  off until separately qualified.
- Complete real synthesis, contradiction, and coding repetitions at 65K, 96K, and 131K. Synthetic
  marker recall is not sufficient.
- [x] Add a single typed GPU ownership arbiter for LLM, image, embedding/reranking, ASR, and TTS
  lanes. LLM/image transitions are explicit swaps; GPU-backed knowledge cannot steal a resident
  workload and its error recommends the existing CPU/system-RAM lane. ASR/TTS owner identities are
  reserved before those product surfaces are implemented.
- Preserve the user's active image-generation settings. Certify reference editing and
  swap/cancel/restore before promoting the new image runtime.

## Configuration and state hygiene — source review complete; live files untouched

The repository config, Local AppData config, old Roaming config, and Mauler smoke fixture disagree on
ports/defaults. The live Local AppData values remain authoritative.

Proposed review process:

1. Label sample/test configs clearly and keep them out of live discovery.
2. Compare the Roaming file field by field with the canonical Local file.
3. Archive or remove a stale config only after proving no installed build reads it.
4. Never merge old defaults into live values.
5. Keep saved API/Hugging Face tokens only if required; any rotation/clearing is a separate user
   decision.

Repository and current-working-directory TOML files are no longer auto-discovered. The canonical
app-support config remains first, legacy OS app-support paths remain read-only fallbacks, and an
alternate development config now requires explicit `INFERENCE_BRIDGE_CONFIG`. The tracked example
is labelled as non-discovered and secret-free. No live file was archived, merged, or rewritten.

## Remaining product work

- Finish long-context quality certification.
- Complete the image reference-edit and restore certification.
- Implement ASR/TTS UI only after shared GPU ownership exists.
- Consider FLUX.2 Klein only as an optional benchmark, not an automatic replacement.
- [x] Code-split the heavy UI. Startup is approximately 311 KB and operational workspaces/chat are
  lazy chunks; Mermaid renderers remain on demand.
- [x] Begin the next behaviour-preserving Rust slice with the standalone typed GPU ownership module
  and focused transition/conflict tests. Further control-module splitting remains incremental work,
  not a release-blocking bulk rewrite.

## Required final verification

```powershell
npm ci
npm audit --omit=dev
npm test
npm run build
cargo fmt --manifest-path src-tauri/Cargo.toml --all -- --check
cargo clippy --manifest-path src-tauri/Cargo.toml --all-targets -- -D warnings
cargo test --manifest-path src-tauri/Cargo.toml --locked
npm run tauri build
```

Final source verification on 2026-10-25:

- `npm ci`: 369 packages installed from the lockfile; zero reported vulnerabilities.
- `npm audit` and `npm audit --omit=dev`: zero reported vulnerabilities.
- `npm test`: 114 frontend/Node tests passed; live API smoke was correctly skipped because no
  running API URL was supplied.
- `npm run build`: passed under Vite 8.3.5; the startup chunk is 311.01 KB and heavy optional
  Mermaid/ELK renderers remain lazy chunks.
- Rust formatting and strict all-target Clippy (`-D warnings`): passed.
- `cargo test --locked`: 438 tests passed, zero failed.
- `npm run tauri build`: passed under Rust 1.99.1 and produced the release executable at
  `src-tauri/target/release/inference-bridge.exe`.

The direct authenticated live API/model/image/stream/cancellation/load/unload matrix, HelixClaw
call, and Mauler authenticated text/vision/cancellation smoke are recorded above. Redact
credentials from all further evidence. Native GUI inspection, application-specific vision/reference
editing, long-context repetitions, and candidate qualification remain the production boundary and
are not represented as passing.

## Explicitly out of scope until separately approved

- Changing port 8804, `0.0.0.0`, local/LAN exposure, CORS, or authentication values.
- Changing model-autoload, desktop full-access, roots, saved tokens, or image defaults.
- Deleting complete models, rollback runtimes, live configs, backups, databases, or evidence.
- Promoting any staged llama.cpp `bNNNN` candidate without the qualification matrix.
- Bulk-updating all Rust/npm dependencies in one commit.

## Approval checklist

- [x] Checkpoint/backup created and verified.
- [x] Frontend security dependency patch implemented and tested.
- [x] Cross-app exact model alias strategy implemented and tested.
- [x] Mauler credential storage and authenticated text/vision/cancellation live test.
- [x] Tauri 2.12 source/build candidate qualified.
- [x] Rust 1.99.1 source/build candidate qualified.
- [x] Isolated llama.cpp candidate-slot workflow implemented.
- [ ] Candidate download, full runtime matrix, and promotion decision.
- [x] Repository config discovery made safe; no live config/archive mutation performed.
- [x] Live IB health/auth/models/text/stream/cancel/load/unload and ordinary screenshot vision
  checks passed on the rebuilt executable.
- [x] HelixClaw direct authenticated IB call passed with explicit existing config path.
- [ ] Native GUI scroll-bottom inspection and IDA/Burp vision samples.


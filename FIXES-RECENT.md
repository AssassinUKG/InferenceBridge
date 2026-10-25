# InferenceBridge — FIXES-RECENT

Date: 2026-10-25  
Status: **PLAN ONLY — USER REVIEW REQUIRED BEFORE IMPLEMENTATION**

## Purpose

This is the staged, reversible update plan for InferenceBridge and its managed inference runtimes.
It records the security fixes, dependency candidates, model/runtime qualification, and remaining
features found in the 2026-10-25 audit. No phase may modify the active application configuration or
replace the working runtime until the user approves it.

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

- Repository branch: `master`.
- Last committed baseline observed: `cb07fc4047ea7bd655101e883b4bda698d687d8f`.
- Working tree at audit time: 83 modified/staged entries and 18 untracked entries. Treat them as
  user work.
- Frontend/Node tests: 110 passed.
- Rust tests: 430 passed.
- Production frontend build passed. The main JavaScript chunk was approximately 1.49 MB before
  compression and should eventually be split, but this is not a release blocker.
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

### IB1 — Protect the dirty working tree

Before an update:

1. Create a checkpoint branch or verified archive.
2. Separate existing functional work from generated output.
3. Record the current config path, active runtime version, model inventory, hashes, and passing
   test commands without copying secrets into the repository.
4. Retain the current executable/runtime as a rollback slot throughout every candidate phase.

### IB2 — Fix critical frontend dependency advisories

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

### IB3 — Repair cross-app model identity contracts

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

### IB4 — Preserve authentication compatibility

The live server has an API key. HelixClaw has a matching configured credential; Mauler currently has
no stored `inference-bridge` key or environment-key mapping.

Plan:

1. Do not weaken or remove server authentication.
2. After user approval, store the matching credential through Mauler's provider secret store or
   configure its environment precedence path.
3. Add a diagnostic that distinguishes network failure, invalid key, missing key, missing model,
   and model-not-loaded states without displaying the credential.
4. Test authenticated health, models, chat, stream, cancel, load, and unload from both clients.

## Dependency and runtime update phases

### Phase IB-A — Pin and audit the existing toolchain

- Add a repository `rust-toolchain.toml` so local builds and CI do not drift with `stable`.
- Add Rust advisory scanning (`cargo audit` or `cargo deny`) and production `npm audit` to CI.
- Preserve Node 24 compatibility and the current lockfile.
- Establish the old-version test baseline before changing versions.

The initial pin should match the known-good compiler. A Rust 1.99.1 bump is a separate phase.

### Phase IB-B — Tauri 2.12 candidate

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

### Phase IB-C — Rust 1.99.1 candidate

After Tauri is stable, change only the compiler pin and CI reference. Run formatting, Clippy,
locked builds/tests, Windows packaging, and the live application smoke. Keep this revertable without
reverting the Tauri security/dependency work.

### Phase IB-D — llama.cpp v0.7.0 candidate

Do not overwrite b11218. Install v0.7.0 in a new candidate slot and keep both existing binaries.
The release changes chat-session parsing, part-based formatted output, prompt-cache behaviour, the
default port, multimodal/MTP handling, and other server contracts.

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
- Add a single GPU ownership arbiter for LLM, image, embedding/reranking, ASR, and TTS loads. Queue or
  explicitly swap workloads; do not let independent features race for 24 GB VRAM.
- Preserve the user's active image-generation settings. Certify reference editing and
  swap/cancel/restore before promoting the new image runtime.

## Configuration and state hygiene — review only

The repository config, Local AppData config, old Roaming config, and Mauler smoke fixture disagree on
ports/defaults. The live Local AppData values remain authoritative.

Proposed review process:

1. Label sample/test configs clearly and keep them out of live discovery.
2. Compare the Roaming file field by field with the canonical Local file.
3. Archive or remove a stale config only after proving no installed build reads it.
4. Never merge old defaults into live values.
5. Keep saved API/Hugging Face tokens only if required; any rotation/clearing is a separate user
   decision.

## Remaining product work

- Finish long-context quality certification.
- Complete the image reference-edit and restore certification.
- Implement ASR/TTS UI only after shared GPU ownership exists.
- Consider FLUX.2 Klein only as an optional benchmark, not an automatic replacement.
- Code-split the heavy UI, especially Mermaid/model-management paths, after security and runtime
  work is stable.
- Continue splitting very large Rust control modules in behaviour-preserving slices with tests.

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

Then run authenticated live API, model, image, cancellation, swap/restore, and both-client
compatibility matrices. Redact credentials from all recorded evidence.

## Explicitly out of scope until separately approved

- Changing port 8804, `0.0.0.0`, local/LAN exposure, CORS, or authentication values.
- Changing model-autoload, desktop full-access, roots, saved tokens, or image defaults.
- Deleting complete models, rollback runtimes, live configs, backups, databases, or evidence.
- Promoting llama.cpp v0.7.0 without the qualification matrix.
- Bulk-updating all Rust/npm dependencies in one commit.

## Approval checklist

- [ ] Checkpoint/backup method approved.
- [ ] Frontend security dependency patch approved.
- [ ] Cross-app model alias strategy approved.
- [ ] Mauler authentication repair approved.
- [ ] Tauri 2.12 candidate approved.
- [ ] Rust 1.99.1 candidate approved.
- [ ] llama.cpp v0.7.0 candidate and qualification window approved.
- [ ] Config/archive decisions approved separately.


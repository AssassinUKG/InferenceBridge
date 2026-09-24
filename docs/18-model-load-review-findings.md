# 18 — Model Load & Scan Review: Findings for ChatGPT to Fix

**Audience:** ChatGPT (implementer). **Author:** review pass over the model scan/load/status paths.
**Task:** implement the fixes below. Each finding has a location, the observed problem, why it
matters, and a concrete fix + acceptance check. Work top-down (severity order). Keep every existing
public endpoint and behavior intact — these are correctness/perf fixes, not rewrites.

> **Build/test note for this repo (Windows):** `cargo build` and `cargo clippy --lib` work.
> `cargo test --lib` **compiles and links but cannot RUN** here — the Tauri test exe dies at load
> with `STATUS_ENTRYPOINT_NOT_FOUND` (WebView2 DLL loader) before any test executes. Verify logic by
> building + adding an `examples/*.rs` binary you can actually run, not by `cargo test`. (A proper fix
> — splitting pure logic into a Tauri-free crate — is noted as F-9 below.)

## Orientation

- Load entry: `commands/model.rs::backend_load_model_with_overrides_internal` (~L1254)
- Health-check loop: same file, ~L1923–2075
- `list_models` (UI-facing, hot-ish): `commands/model.rs::list_models` (~L2306)
- Status poll target: `commands/model.rs::collect_process_status` (~L2758), polled every 5s
  (`src/hooks/useModel.ts` `STATUS_POLL_MS = 5000`)
- Scanner (recently reworked — parallel + mmap + mtime cache): `models/scanner.rs`, `models/gguf.rs`
- Process spawn: `engine/process.rs::LlamaProcess::launch` (~L2929)

---

## F-1 — `list_models` does N filesystem directory walks under the state read lock  **[HIGH, confirmed]**

**Location:** `commands/model.rs` `list_models` ~L2315–2457, inside `s.model_registry.list().iter().map(...)`.

**Problem:** For every model in the registry, the closure calls, on **every** `list_models` invocation:
- `crate::engine::process::find_mmproj_for_model(&m.path)` (~L2335) → `std::fs::read_dir` walk of the model dir (see `process.rs:743` → `collect_mmproj_candidates` at `process.rs:589`). Runs for all non-loaded models.
- `crate::models::scanner::find_mtp_companion_for_model(&m.path)` (~L2340) → more `std::fs::read_dir` (`scanner.rs:163`). (Cheap-exits for non-qwen38 names, but still.)
- `crate::models::sidecars::effective_template_cache(...)` (~L2350) → sidecar cache file reads per model with HF metadata.

All of this runs **synchronously (blocking I/O) inside an `async fn` while holding `state.read().await`.** So a model list with N entries does ~N directory scans on the async executor thread, under a lock. `list_models` is called on mount, on refresh, and after every load/API event (`useModel.ts:108,209`).

**Impact:** Blocks the async runtime during the walk; scales with model count and disk latency; holds the read lock longer than needed (delays writers). Redundant — these paths don't change between scans.

**Fix:** Compute the mmproj / mtp-companion candidate paths **once at scan time** and store them on `ScannedModel` (mirror how `gguf_meta` is cached). Then `list_models` becomes pure in-memory field reads.
- Add `mmproj_candidate: Option<PathBuf>` and `mtp_companion_candidate: Option<PathBuf>` to `ScannedModel` (`models/scanner.rs`).
- Populate them in `parse_model_file` (already runs in parallel via rayon, so the walks parallelize and happen once per rescan, not per list call).
- In `list_models`, read `m.mmproj_candidate` / `m.mtp_companion_candidate` instead of calling the `find_*` helpers. For the *loaded* model, keep preferring `last_launch_preview.mmproj_path` as today.
- Same treatment for `effective_template_cache`: resolve it at scan time into an optional cached field, or accept it's only called when `hf_metadata.repo_id` is present and move it out of the per-call hot path.

**Acceptance:** `list_models` performs zero `read_dir`/file reads (grep the function — only in-memory field access + `state.read`). Vision/MTP/template columns in the UI still populate correctly for both loaded and unloaded models. A registry of 50 models returns quickly with no disk churn.

---

## F-2 — Load-time crash detection lags ~2s; fake progress keeps climbing  **[MEDIUM, confirmed]**

**Location:** health-check loop, `commands/model.rs` ~L1943–1949.

**Problem:** Process-exit is only checked `if attempt % 13 == 0` (~every 2s at `health_poll_interval_ms = 150`). If llama-server crashes on startup, the loop keeps emitting elapsed-time "Loading… (Ns)" progress for up to ~2s before noticing. `poll_exited()` is explicitly documented as cheap and non-sleeping (`process.rs` ~L2140).

**Fix:** Call `poll_exited()` / `has_child()` **every iteration** (drop the `% 13` gate). It doesn't sleep, so the cost is negligible and crash reporting becomes near-immediate. Keep the 100ms stderr-drain wait before reading `last_stderr()` on the crash branch.

**Acceptance:** Kill/misconfigure a model so llama-server exits immediately → the error surfaces within ~one poll interval, not ~2s, and the crash-report path (`write_llama_crash_report`) still fires with stderr tail.

---

## F-3 — Health readiness is substring-fragile  **[MEDIUM, confirmed]**

**Location:** `commands/model.rs` ~L2003–2026.

**Problem:** Readiness is decided by `body.contains("ok")` (~L2004) and a catch-all `else { break; }` (~L2025) that treats *any* 200 with an unrecognized body as ready. `contains("ok")` matches the substring anywhere; the unknown-body branch can mark a not-actually-ready server as loaded.

**Fix:** Parse the `/health` body as JSON and branch on the `status` field explicitly: `"ok"` → ready; `"loading"` (or HTTP 503) → still loading; anything else → keep waiting (don't `break`). llama-server returns `{"status":"ok"}` / `{"status":"loading"}` / 503 while loading. Fall back to the current heuristic only if JSON parse fails.

**Acceptance:** A server returning 200 with a non-`ok` status is not prematurely marked loaded; normal loads still complete. Add a small unit test for the status-classification helper.

---

## F-4 — Inconsistent "qwen3.8" name matching across layers  **[MEDIUM, confirmed] + VERIFY**

**Location:** `commands/model.rs:1380` `normalized_model_name.contains("qwen3.8")` vs `engine/process.rs:355` `is_qwen38_model_name` → `normalized_model_identity(value).contains("qwen38")`.

**Problem:** Two different normalizations gate model-specific behavior:
- The agentic-defaults block (parallel_slots=1, KV type, reasoning off, MTP, stability sampling) keys on the literal `"qwen3.8"` (dot preserved; only `_`→`-` + lowercase).
- The MTP/mmproj layer keys on `"qwen38"` after `normalized_model_identity` (which appears to strip the dot).

A filename spelled `qwen3-8-27b` (dash) matches the `process.rs` "qwen38" check but **not** the `model.rs` "qwen3.8" check → the two subsystems disagree about whether a model is "qwen3.8", so agentic KV/sampling defaults and MTP/mmproj handling can apply inconsistently.

**Fix:** Introduce one shared canonical predicate (e.g. `models::identity::is_qwen38(name) -> bool`) built on a single normalization, and call it from both sites. Add tests covering `qwen3.8-`, `qwen3_8-`, `qwen3-8-` spellings.

**⚠️ VERIFY with the user first:** every one of these gates targets **qwen3.8**, but project memory says the workload is **Qwen3.6 27B**. Either the models moved to 3.8, or none of these agentic-stability defaults are actually firing for the models being run. Confirm which version is in use before/while fixing — if it should also cover 3.6, the canonical predicate needs to include it.

---

## F-5 — GGUF metadata cache grows unbounded  **[LOW, confirmed]**

**Location:** `models/gguf.rs` — `read_gguf_meta_cached` / `flush_gguf_cache` (added in the recent scan overhaul).

**Problem:** The `(path → (size, mtime, meta))` cache in `gguf-meta-cache.json` never evicts entries for models that were deleted or moved. Over time it accumulates dead keys.

**Fix:** After a full scan, prune cache entries whose path wasn't in the just-scanned set. Cleanest: have `scan_all`/`parse_paths` pass the set of live paths to a `prune_gguf_cache(&live_paths)` that retains only those keys, then `flush`. Keep it best-effort (never fail a scan over cache pruning).

**Acceptance:** Delete a model file, rescan → its entry disappears from `gguf-meta-cache.json`. Unchanged models still hit the cache (no re-parse).

---

## F-6 — Port reservation TOCTOU on launch  **[LOW, confirmed]**

**Location:** `engine/process.rs::launch` ~L2934–3037.

**Problem:** `reserve_free_port()` binds a `TcpListener` to discover a free port, `drop(port_reservation)` (~L3027), then `cmd.spawn()` (~L3028). Between the drop and llama-server binding, another process could take the port. The window is tiny (drop immediately precedes spawn), and you can't hand the open fd to llama-server, so it can't be fully eliminated.

**Fix (defensive):** On the crash/exit branch during health-check, detect "port already in use" in llama-server stderr and retry the launch with a fresh reserved port (bounded retries). Low priority; document if not fixed.

**Acceptance:** A simulated port collision retries once on a new port instead of surfacing a hard error.

---

## F-7 — Blocking calls in async status path (audit)  **[LOW, mostly guarded]**

**Location:** `collect_process_status` ~L2758+ and helpers.

**Notes:** The heavy port-owner probe (`detect_api_port_owner` → `netstat` + `tasklist` subprocesses, `model.rs:3087`) is **guarded** to only run when the API is unreachable or on a mismatched port (~L2933), so it's not per-poll in steady state — good. `download::current_version()` (~L2931) is a small file read per poll. These are minor; if F-1 is done via `spawn_blocking` patterns, apply the same discipline here: wrap any synchronous subprocess/file work that *can* run on the poll in `tokio::task::spawn_blocking`.

**Acceptance:** No unguarded blocking subprocess/file I/O runs on the executor during a steady-state 5s poll.

---

## F-8 — Cold-load triggers a full synchronous rescan  **[INFORMATIONAL]**

**Location:** `commands/model.rs` ~L1339 (load path rescans via `scan_all` when the model isn't in the registry).

**Notes:** Loading a model by a name not yet in the registry does a full `scan_all` before launching. With the new mtime cache this is now fast on warm caches, but a cold first scan of a large collection still happens inline on the load call. No action required unless load latency on first-ever load is a concern; if so, warm the registry at startup (there's already a startup scan in `lib.rs`).

---

## F-9 — Tests can't run: pure logic is trapped in the Tauri crate  **[MEDIUM, infra]**

**Problem:** `models::gguf`, `models::scanner`, `normalize`, `templates`, `context` are plain logic but live in the same crate as `tauri`, so the unit-test binary links WebView2 and dies at load (`STATUS_ENTRYPOINT_NOT_FOUND`) before any test runs. Result: **the module tests never execute on Windows.**

**Fix (proper):** Extract the dependency-free logic modules into a separate workspace crate (e.g. `inference-core`) with no `tauri` dependency; have `src-tauri` depend on it. Then `cargo test -p inference-core` runs anywhere and compiles faster.
**Fix (cheap interim):** ensure `WebView2Loader.dll` (emitted into `target/debug`) is discoverable when running the test exe, or add `examples/*.rs` runnable harnesses for the logic under review.

**Acceptance:** `cargo test` executes the gguf/scanner/normalize tests to completion on this machine.

---

## Suggested order

1. **F-1** (highest leverage — kills the per-call directory walks) + fold in the `ScannedModel` field additions.
2. **F-2, F-3** (load correctness — small, high-confidence).
3. **F-4** (canonical qwen38 predicate) — *ask the user the 3.6-vs-3.8 question first*.
4. **F-5, F-6, F-7** (polish).
5. **F-9** (infra — unblocks testing everything else; do early if you want green tests while working).

Each change: `cargo build && cargo clippy --lib` clean, and add/adjust a unit test (runnable once F-9 lands, otherwise an `examples/` check).

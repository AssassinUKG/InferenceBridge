# InferenceBridge — Code Review & Improvements (hand-off for ChatGPT)

> **Focus:** code correctness and quality in the model-loading / context / inference core —
> **not** security (deliberately out of scope for this pass). Every item has a location,
> what's wrong or improvable, why it matters, and a concrete fix. Ordered by impact.
>
> **How this was produced.** Direct reading of the model-loading and context code on
> 2026-09-05: `models/gguf.rs`, `engine/process.rs`, `engine/client.rs`, `models/profiles.rs`,
> and the compaction path in `api/completions.rs`. **Not compiled** (no Rust toolchain on the
> review machine) — confirm each change with `cargo check` / `cargo test`.
>
> **Bottom line first:** this is a well-engineered codebase. The GGUF parser, the metadata
> cache, per-slot context resolution via `/props`+`/slots`, the atomic turn-eviction in
> compaction, and the object-or-array slot deserialization are all done thoughtfully. The
> items below are mostly **estimation accuracy** and a few **edge cases**, not broken code.

---

## What's already good (don't regress these)
- `models/gguf.rs` mmap-based header parser: bounded, never panics, exits early once target
  keys are found, with a persistent `(size,mtime)→meta` cache and cached `None` for bad files.
- **Per-slot context is resolved at runtime** by querying `/props`
  (`default_generation_settings.n_ctx`) and `/slots` (`n_ctx`), so the `--ctx-size ÷ --parallel`
  division is handled correctly rather than guessed. (`engine/client.rs`)
- `SlotInfo` deserialization tolerates both the object and one-element-array shapes of
  `next_token`, and `used_tokens()` copes with old/new/partial schemas.
- Context **compaction pins system + newest turn and evicts whole turns atomically**, so
  assistant/tool-result pairs are never orphaned (`compact_native_messages_to_fit`).
- Speculative-decoding validation checks the GGUF tensor table for real MTP heads instead of
  trusting the filename (`has_mtp_tensors`).

---

## Correctness / accuracy

### IB-CR-001 — KV-cache/VRAM estimate silently fails for non-GQA models [High]
**Where:** `models/gguf.rs:69-74` (`kv_bytes_per_token`) — `let kv = self.n_kv_heads? as f32;`.
**Problem:** `n_kv_heads` is only set from `{arch}.attention.head_count_kv`. Models that don't
emit that key (many non-GQA / older architectures) leave it `None`, so `kv_bytes_per_token`,
`kv_cache_mb`, and everything downstream (VRAM math, auto-fit, the "KV cache size" the UI
shows) return `None` — the estimate just disappears for those models.
**Why it matters:** llama.cpp's own rule is *n_kv_heads defaults to n_heads when the KV key is
absent*. Without that fallback the app under-serves exactly the models where a manual VRAM
estimate is most useful.
**Fix:** In `head_dim`/`kv_bytes_per_token`, fall back to `n_heads` when `n_kv_heads` is
`None`:
```rust
let kv = self.n_kv_heads.or(self.n_heads).filter(|&h| h > 0)? as f32;
```
**Acceptance:** A model header with `head_count` but no `head_count_kv` yields a non-`None`
KV estimate equal to the MHA case; add a unit test alongside the existing `head_dim_gqa` test.

### IB-CR-002 — `head_dim` ignores explicit key/value length keys [High]
**Where:** `models/gguf.rs:58-62` (`head_dim` = `embedding_length / n_heads`).
**Problem:** Several architectures set the per-head dimension explicitly via
`{arch}.attention.key_length` / `.value_length` and it is **not** `embedding_length / n_heads`
(e.g. Gemma-2/3 use head_dim 256; DeepSeek-MLA and some others differ). The current formula
produces a wrong KV-cache size for those models — sometimes off by 2× or more.
**Fix:** Parse `.attention.key_length` (and `.value_length`) in `parse_gguf_meta`; have
`head_dim()` prefer `key_length` when present and fall back to `embedding_length / n_heads`
otherwise. Bump the early-exit target count accordingly (see IB-CR-003). For asymmetric K/V,
sum K and V dims rather than assuming both equal `head_dim`.
**Acceptance:** A Gemma-2/3-style header (head_dim 256, emb/heads ≠ 256) reports the correct
`kv_cache_mb`; unit test added.

### IB-CR-003 — GGUF early-exit count is a brittle magic number [Low]
**Where:** `models/gguf.rs:284` — `if found >= 8 { break; }`.
**Problem:** The loop stops after 8 fields. If you add `key_length`/`value_length`
(IB-CR-002) or any new target key, forgetting to bump `8` means the parser can stop before
reading the new key on models that list it late in the header — an intermittent,
data-dependent miss.
**Fix:** Replace the hardcoded `8` with a derived count, or drop the early break and just let
the loop finish (headers are small and skips are cheap), or track "all wanted keys seen" via a
bitmask/`Option::is_some()` checks instead of a raw counter.
**Acceptance:** Adding a new target key needs no manual counter update; existing tests pass.

### IB-CR-004 — Prompt-token budgeting uses a chars/4 heuristic [Medium]
**Where:** `api/completions.rs` `native_messages_token_count` / `native_fixed_prompt_tokens`
(~lines 2475-2525) — `text.len() as u32 / 4`, tool JSON `.len()/4`, etc.
**Problem:** Compaction decisions (what to evict, when to error "no usable budget") are driven
by a ~4-chars/token approximation. For local models with very different tokenizers (CJK, code,
BPE merges) this can be off by 30-50%, causing either **premature eviction** (dropping history
that would have fit) or **overflow** (server truncates/errors after the app thought it fit).
Note the sibling project HelixClaw already moved off this heuristic to `tiktoken-rs`.
**Fix (pick one):**
- Preferred: budget from the server's own count — you already read `n_prompt_tokens` from
  `/slots` (`engine/client.rs`); use llama-server's `/tokenize` for the pending prompt, or
  carry the previous turn's real `n_prompt_tokens` forward as the baseline.
- Cheaper: adopt a BPE counter (`tiktoken-rs`) as a closer approximation and keep chars/4 only
  as the last-resort fallback.
- Keep a safety margin either way so estimate error fails safe (evict slightly early rather
  than overflow).
**Acceptance:** Compaction on a CJK/code-heavy conversation matches the server's actual
`n_prompt_tokens` within a small margin; a test compares estimate vs a known tokenization.

### IB-CR-005 — Compaction can send an over-budget prompt for one huge turn [Medium]
**Where:** `api/completions.rs` `compact_native_messages_to_fit` — the
`while native_messages_token_count(&compacted) > budget { … else break; }` loop.
**Problem:** When the newest (pinned) turn alone exceeds `budget`, `native_oldest_evictable_span`
returns `None`, the loop `break`s, and the still-over-budget prompt is sent to the server,
which then truncates or errors — with no clear message to the caller.
**Fix:** After the loop, if `native_messages_token_count(&compacted) > budget`, return a
specific `ApiErrorResponse::bad_request` explaining the single turn is larger than the context
(mirror the existing "no usable prompt budget" errors) rather than forwarding it.
**Acceptance:** A single user turn bigger than the context returns a clear 400, not a silent
server-side truncation; test added.

### IB-CR-006 — Confirm `--flash-attn on` is gated by flag detection [Low, verify]
**Where:** `engine/process.rs:2364-2367` — pushes `--flash-attn` + `"on"` unconditionally.
**Problem:** Other flags (`--load-mode`, mmap/mlock mode) are guarded by
`detect_llama_flag_support`, but `--flash-attn` is emitted with a value regardless. Older
llama.cpp builds accept `--flash-attn` as a bare boolean and reject a trailing `on`, which
would fail the launch on those builds.
**Fix:** Verify against the minimum supported llama.cpp build; if the value form isn't
universal, gate the `"on"` argument behind flag detection the same way the other flags are.
**Acceptance:** Launch succeeds on both the value form and bare-boolean builds you intend to
support (or you document the minimum build that requires the value form).

---

## Maintainability

### IB-CR-010 — Model profiles are a hardcoded enum + string matching [Medium]
**Where:** `models/profiles.rs` — `ModelFamily` enum (`Qwen3_5`, `Gemma4`, …) with
`detect_by_name` / `detect_by_architecture`.
**Problem:** Every new model family (the enum already carries `Qwen3_5`, `Gemma4`) requires a
code change across the enum, detectors, parser/renderer/stop-marker tables, and tests. Renamed
or obscure GGUFs fall to `Generic`. This is the part most likely to rot as models ship.
**Fix:** Move the family definitions to a data file (TOML/JSON) keyed on GGUF
`general.architecture` + name patterns, loaded at startup, with the enum reduced to behavior
categories (parser/renderer/tool-format). New models then become a data edit, not a
recompile. Keep the current hardcoded set as the built-in default table.
**Acceptance:** Adding a new family requires only a data entry + test; `Generic` fallback
still works.

### IB-CR-011 — A handful of very large files [Medium]
**Where:** `api/completions.rs` 5,989 · `commands/browse.rs` 3,835 · `commands/model.rs` 3,662 ·
`engine/process.rs` 3,447 · `commands/image.rs` 2,267 (backend); `ModelSelector.tsx` 4,098 ·
`SettingsPanel.tsx` 2,369 (frontend). `AUDIT-FINDINGS.md` #30 already noted the two biggest.
**Problem:** These are hard to review and edit safely in one pass (including for an assistant).
**Fix:** Split by responsibility behind stable interfaces — `completions.rs` into
streaming / non-streaming / OpenAI-compat mapping / tool-call repair / compaction;
`process.rs` into arg-building / spawn+lifecycle / health+probe / flag-detection;
`ModelSelector.tsx` into presentational subcomponents + hooks. Move mechanically (extract +
re-export), leaning on the existing tests.
**Acceptance:** No file over ~1,500 LOC as an interim target; all tests still green; behavior
unchanged.

### IB-CR-012 — Audit the panic surface on runtime paths [Medium]
**Where:** ~98 `unwrap` / ~253 `expect` / 15 `panic!` in `src-tauri/src` (many are in inline
tests — e.g. `completions.rs` — but not all).
**Problem:** A panic inside an async handler aborts that task/stream. On the load, streaming,
proxy-forward, and tool-extraction paths, malformed model/HTTP input should map to a clean
error, not a panic.
**Fix:** Audit `unwrap`/`expect` in `engine/process.rs`, `engine/streaming.rs`,
`api/completions.rs`, `normalize/tool_extract.rs`, and `commands/model.rs` runtime paths;
replace those on external input with `?`/mapped errors. Keep `expect` only for real invariants
(with a message). Consider a scoped `#![warn(clippy::unwrap_used)]` on `api/` + `normalize/`.
**Acceptance:** No `unwrap`/`expect` on model/HTTP input in those files; a malformed-payload
test returns `Err`, not a panic.

### IB-CR-013 — Verify `std::sync::Mutex` in `state.rs` is never held across `.await` [Low, verify]
**Where:** `state.rs:4` uses `std::sync::Mutex` (the API server's shared state elsewhere uses
async `RwLock`).
**Problem:** Holding a blocking `std::sync::Mutex` guard across an `.await` can stall or
deadlock the async runtime. Worth a quick confirmation that every lock of this mutex is
dropped before any await.
**Fix:** Audit each lock site; if any guard lives across an await, switch that state to
`tokio::sync::Mutex` or restructure so the guard is dropped first.
**Acceptance:** No `std::sync::Mutex` guard is alive across an `.await`; documented if
intentional and provably short.

---

## Smaller improvements
- **`engine/process.rs`** keeps a persisted `defrag_thold` field that is validated but
  deliberately not forwarded (documented). Fine for now; schedule its removal so the config
  surface doesn't carry dead knobs.
- **VRAM math inputs:** while touching `gguf.rs` (IB-CR-001/002), consider also reading the
  quantization type and `rope`/`freq_base` so weight-size and long-context estimates get more
  accurate, not just the KV term.
- **Error-swallowing sweep:** `engine/process.rs` has ~37 `let _ = …` / `.ok();` sites. Most
  are fine (best-effort cleanup), but skim them to be sure none discards a load/spawn failure
  that should surface to the user.

---

## Ground rules for the assistant doing the fixes
- **One item per commit** (e.g. `IB-CR-001: fall back n_kv_heads → n_heads`).
- **Run `cargo check`, `cargo clippy`, `cargo test`, `npm test`** before and after each change —
  this review did not compile the project.
- **Refactors (IB-CR-011) must be behavior-preserving** — extract + re-export, don't rewrite.
- For estimation fixes (IB-CR-001/002/004), **add a unit test with real header values** so the
  numbers can't silently drift again.
- Keep the good parts intact: the mmap GGUF parser, the metadata cache, runtime per-slot ctx
  resolution, and atomic turn eviction.

*Prepared 2026-09-05 from direct reading of the model-loading/context code. Line numbers refer
to the working tree on that date; confirm with the current source before editing.*

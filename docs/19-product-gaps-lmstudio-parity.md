# 19 — Product & Polish Review: "LM Studio but better"

## Implementation audit — 2026-09-09

This review was rechecked against the current tree before implementation. The original API and scan
notes had partly gone stale: structured output, `/v1/embeddings`, Anthropic `/v1/messages`, and the
doc-18 load/scan fixes are already present. This pass completed the remaining quick/high-value work:

- **A-1/A-2/A-3:** regenerate, edit-and-resend, retry-from-here, and confirmed per-message deletion.
  Transcript rewrites are transactional and clear stale context snapshots before regeneration.
- **A-4:** debounced SQLite search across conversation titles, system prompts, and message content.
- **A-5:** a SQLite-backed named system-prompt library with per-conversation apply/clear controls.
- **E-1:** localhost-only CORS by default, configurable exact origins, explicit permissive opt-in,
  automatic API restart when the policy changes, and a visible warning for LAN/permissive exposure.
- **E-2:** remembered and named per-model launch configurations now live in the server-side
  `model-overrides.json` store. Existing browser entries migrate automatically; explicit API/CLI
  values take precedence and missing values inherit the shared per-model configuration.

The larger **B-1 document RAG** item remains intentionally staged as its own project: the embeddings
route exists, but IB still needs a separately managed embedding runtime plus PDF/DOCX extraction,
chunk/vector persistence, retrieval, citations, and lifecycle UI. Optional **F-1 live side-by-side
chat** remains follow-on work; IB's current benchmark
matrix already covers repeatable model comparison without pretending that two 27B models can be kept
resident on a 24 GB GPU.

**Audience:** ChatGPT (implementer) + product planning.
**Scope:** a whole-app pass for improvement opportunities beyond the API endpoints (doc 17) and the
scan/load performance + correctness work (doc 18). This doc lists **new** items only; where a theme
overlaps those docs it cross-references instead of repeating.

> **Framing:** IB is already *ahead* of LM Studio on engine control (speculative/MTP, KV-quant,
> tensor-split, per-model saved configs, benchmark, canvas, image jobs, replay/debug, headless CLI,
> resumable+sha256 downloads). The gaps below are mostly **chat UX**, **knowledge/RAG**, and a few
> **security/consistency** items — the places a polished consumer tool beats a power-user backend.

## What IB already does well (don't rebuild these)
Per-message token counts + tok/s, copy buttons, generation presets, per-model remembered load config
(`ModelSelector.tsx` localStorage), stop-generation (`onStopGeneration`), vision, HF model browser,
context compaction, download resume + sha256 integrity, constant-time API-key auth with Bearer **and**
`x-api-key` (`api/server.rs:712`).

---

## Theme A — Chat UX (highest user-visible leverage)

### A-1 — No "Regenerate response"  **[HIGH, confirmed: zero occurrences in `src/`]**
Every competitor chat UI (LM Studio, Jan, ChatGPT) can regenerate the last assistant turn. IB cannot.
**Fix:** add a regenerate action on the last assistant `MessageBubble` (`components/Chat/MessageBubble.tsx`) that drops the last assistant message and re-runs generation from the prior user turn, reusing the existing send path in `hooks/useChat.ts`. Optionally allow regenerate-with-different-sampler (you already have preset plumbing in `ChatPanel.tsx`).
**Acceptance:** a ⟳ button on the last response re-generates it; token/tok-s stats refresh; stop still works mid-regenerate.

### A-2 — No edit-message-and-resend / conversation branching  **[HIGH, confirmed]**
Can't edit a prior user message and re-run, and can't branch. This is table-stakes for iterating on prompts.
**Fix (phase 1):** make user `MessageBubble` editable → on save, truncate the thread to that message and resend. **(phase 2):** keep the old branch as a sibling (branch picker). Phase 1 alone closes most of the gap.
**Acceptance:** editing a user message and hitting resend replaces the downstream turns and regenerates.

### A-3 — No per-message delete / retry-from-here  **[MEDIUM]**
`MessageBubble` has copy + token count but no delete or "retry from this point." Cheap to add alongside A-1/A-2 since they share the truncate-and-resend mechanic.

### A-4 — No conversation search  **[MEDIUM, confirmed: no search in `Sidebar.tsx`]**
Sessions support rename/pin/delete but there's no way to search across conversations. Sessions persist in SQLite (`session/db.rs`), so this is a backend query + a sidebar search box.
**Fix:** add a `search_sessions(query)` command (LIKE/FTS over message text) and a filter input in `Sidebar.tsx`.

### A-5 — No saved system prompts / prompt library  **[MEDIUM, confirmed]**
No way to save and reuse system prompts. A "prompt library" (name → system prompt, quick-apply) is a common power-user feature and pairs well with your agent workflows.
**Fix:** small persisted list (SQLite or a JSON in `app_support_dir()`) + a picker in `ChatPanel`.

---

## Theme B — Knowledge / RAG

### B-1 — No document attach / chat-with-docs  **[HIGH, confirmed: drag-drop is image-only in `ChatPanel.tsx`]**
LM Studio attaches PDF/TXT/DOCX to a chat and answers over them. IB's drag-drop handles images only.
**Depends on:** the `/v1/embeddings` endpoint from **doc 17 Feature 2** (RAG needs local embeddings).
**Fix (staged):**
1. Land doc-17 embeddings first.
2. Add a document ingest path: extract text (PDF/txt/md/docx) → chunk → embed → store vectors (SQLite is fine at this scale; add a `documents`/`chunks` table in `session/db.rs`).
3. On send, retrieve top-k chunks and prepend as context.
This is the single biggest "LM Studio parity" feature IB is missing. Scope it as its own project.

---

## Theme C — API / Agent surface  → see **doc 17**
`/v1/embeddings`, structured output (`response_format`→grammar), and the Anthropic `/v1/messages`
endpoint are specced in doc 17. **New cross-cut note:** `x-api-key` header auth already exists
(`api/server.rs:712`), so the Anthropic-endpoint auth work in doc 17 is partly done — reuse it.

## Theme D — Load/scan performance & correctness  → see **doc 18**
`list_models` per-model FS walks, health-check crash-lag and substring readiness, the qwen38 name
predicate inconsistency, and the Tauri-test-crate split all live in doc 18.

---

## Theme E — Security & multi-user hygiene

### E-1 — CORS is fully permissive  **[MEDIUM, confirmed: `CorsLayer::permissive()` at `api/server.rs:143`]**
Any web origin can call the API. For a localhost-bound dev tool that's typical, but IB supports binding
to the network (`server.host`), and permissive CORS means any website the user visits can hit their
model server (drive-by requests) when the port is reachable.
**Fix:** default CORS to localhost origins; make allowed origins configurable in `[server]`. Keep
permissive only behind an explicit opt-in flag. Pairs with a visible warning when `host` is non-loopback.

### E-2 — Config is split between TOML and browser localStorage  **[LOW, consistency]**
Per-model load settings live in `localStorage` (`ModelSelector.tsx`), so headless/API loads and the CLI
don't see the user's remembered per-model config. **Fix:** persist per-model overrides server-side
(a `model-overrides.json` in `app_support_dir()`, keyed by filename) so GUI, API, and CLI agree. There's
already `models/overrides.rs` — extend it to carry launch overrides, not just profile/HF metadata.

---

## Theme F — Differentiators (moat, optional)

### F-1 — Side-by-side model compare  **[product]**
Unsloth Studio and others let you run two models on the same prompt side-by-side. You already have a
benchmark harness (`engine/benchmark.rs`) and the Mauler scorecard concept (doc 10) — a UI that fans one
prompt to two loaded/loadable models and diffs outputs + tok-s would be a genuine power-user win and reuse
existing infra.

### F-2 — "Agent backend" positioning  **[product]**
IB's real moat vs LM Studio is *fastest, most tunable llama.cpp backend for coding agents* (HelixClaw /
Mauler). The endpoint work in doc 17 (structured output, embeddings, Anthropic API) plus doc 18's
reliability fixes serve that moat better than chasing consumer-chat parity. Recommendation: prioritize
A-1/A-2 (cheap, high-visibility) and doc 17, and treat B-1 (RAG) as the one big consumer feature worth
building — defer F-1 unless you want the comparison story.

---

## Suggested priority

1. **A-1 + A-2 + A-3** — regenerate / edit-resend / delete (shared mechanic, high visibility, ~1 PR).
2. **Doc 17 Feature 1** (structured output) — smallest agent-reliability win.
3. **E-1** (CORS default) — quick security hardening.
4. **A-4 + A-5** (search + prompt library).
5. **Doc 17 Feature 2 → B-1** (embeddings, then document RAG) — the flagship parity feature.
6. **E-2, F-1** as time allows.

Each frontend change: keep it consistent with existing `ChatPanel`/`MessageBubble` styling and the
`useChat` send path. Each backend change: `cargo build && cargo clippy --lib` clean + a test (runnable
once doc 18 F-9 splits the logic crate).

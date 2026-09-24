# InferenceBridge — Issues to Fix (hand-off for ChatGPT)

> **Purpose.** A prioritized, actionable review of the InferenceBridge (Tauri + React/TS)
> app so another assistant can pick up each item and fix it. Every issue has a stable ID,
> location, why it matters, a concrete fix, and an acceptance test. Work **P0 → P1 → P2**.
>
> **How this was produced.** Static inspection of the working tree on 2026-09-05:
> file/LOC census, grep scans (Rust + TS), and inspection of the Tauri security config,
> capabilities, CI, and the API auth path. **The project was not compiled** (no Rust
> toolchain/network on the review host), so anything marked *(unverified build)* must be
> confirmed with `cargo check` / `npm run build` before and after changes.
>
> **Context.** This app is in good shape overall — see "What's already good" below. The
> items here are mostly about **network-exposure defaults, the webview trust boundary, a
> few oversized files, and verifying an earlier audit's "first pass" fixes actually hold.**

---

## Snapshot

| Metric | Value |
|---|---|
| Stack | Tauri 2 (Rust backend) + React 19 / TypeScript 5 / Vite 8 |
| Rust backend files / LOC | 70 / ~50,000 |
| Frontend TS/TSX files / LOC | 48 / ~24,000 |
| Largest backend file | `src-tauri/src/api/completions.rs` — 5,989 LOC |
| Largest frontend file | `src/components/Model/ModelSelector.tsx` — 4,098 LOC |
| Rust `unwrap` / `expect` / `panic!` | 98 / 253 / 15 |
| Rust `unsafe` blocks | 25 (all Win32 FFI, `#[cfg(windows)]`-gated) |
| TS `any` / `@ts-ignore` / `console.log` | 0 / 0 / 0 |
| `dangerouslySetInnerHTML` | 1 (mermaid SVG, DOMPurify-sanitized) |
| CI | present (`ci.yml`, `build.yml`, `release.yml`) |
| TypeScript `strict` | true (+ `noUnusedLocals/Parameters`) |
| Last commit (`master`) | 2026-08-25 |

### What's already good (don't "fix" these)
- **Frontend is clean:** strict TS, zero `any`, zero `@ts-ignore`, zero stray `console.log`.
- **CI already exists** and runs frontend build + tests + Rust toolchain/cache.
- **The one `dangerouslySetInnerHTML`** (`MarkdownContent.tsx`) sanitizes mermaid output
  with DOMPurify and a sensible allow-list (forbids `script`, `foreignObject`, `iframe`,
  `onload/onclick/onerror`). Keep it that way.
- **API-key comparison uses a constant-time helper** (`constant_time_eq` in `server.rs`).
- **Win32 `unsafe` FFI is properly `#[cfg(windows)]`-gated** with non-Windows fallbacks.
- **Docs are organized** (numbered files under `docs/`) and a prior audit
  (`AUDIT-FINDINGS.md`) already worked through 30 issues.

---

## P0 — Security: the API server's exposure defaults

The three items below **combine** into the headline risk: the OpenAI-compatible API can
be reachable from the local network with no authentication and any-origin CORS. Fix them
together.

### IB-FIX-001 — API server can bind to `0.0.0.0` with authentication optional [P0] *(security)*
**Where:** `src-tauri/src/api/server.rs` (`require_api_key`, bind path); active config
`inference-bridge.toml` sets `host = "0.0.0.0"` (the shipped `inference-bridge.example.toml`
correctly uses `127.0.0.1`).
**Problem:** `require_api_key` returns `next.run(req)` — i.e. **allows the request** —
whenever the configured `api_key` is empty. So the default posture is *no auth*. If `host`
is `0.0.0.0` (as in the current runtime config), the LLM API and the transparent proxy to
llama-server's native endpoints (`/props`, `/slots`, `/tokenize`, `/embedding`, …) are
reachable by **any device on the LAN**. An attacker on the same network can run inference,
exfiltrate loaded-model/config details, and drive the machine's GPU.
**Why it matters:** "Local" API servers that bind to all interfaces are a classic and
heavily-scanned exposure. No-auth + `0.0.0.0` is the worst pairing.
**Fix:**
- Default `host` to `127.0.0.1`; treat any non-loopback bind as an explicit opt-in.
- **Refuse to start (or require an API key) when `host` is non-loopback and `api_key` is
  empty** — fail closed. At minimum, surface a prominent, unmissable warning in the UI and
  logs: "API is exposed on the network with no authentication."
- Document the trade-off in the config comments.
**Acceptance:** With `host=0.0.0.0` and no key, the server either refuses to start or logs
+ UI-warns loudly; a test asserts that a non-loopback bind without a key is rejected/gated.

### IB-FIX-002 — CORS is fully permissive [P0] *(security)*
**Where:** `src-tauri/src/api/server.rs:143` — `.layer(CorsLayer::permissive())`.
**Problem:** `permissive()` allows any origin, method, and header. Combined with IB-FIX-001,
a malicious web page the user visits could script requests to `http://localhost:<port>/v1/…`
(and, if bound to `0.0.0.0`, other machines can too). This is a DNS-rebinding / drive-by
surface against the local API.
**Fix:** Replace with an explicit allow-list — the Tauri app origin (and `localhost`/
`127.0.0.1` on the configured port if the API is meant for local tools). Reject others.
If third-party browser origins must be supported, make that an explicit, documented opt-in.
**Acceptance:** A request with a foreign `Origin` is rejected by CORS in a test; the app's
own calls still work.

### IB-FIX-003 — Verify the June "first pass" security fixes actually hold [P0]
**Where:** `AUDIT-FINDINGS.md` (30 items, all marked "Fixed first pass", 2026-06-11).
**Problem:** "First pass" is not "verified," and the code has changed since June. Several
items were security-critical: **#4 auth bypass on `/api/v1/*` and the transparent proxy**,
**#5 port eviction force-kills arbitrary processes**, **#26 API-key comparison timing**,
**#2 client disconnect doesn't stop generation**. Regressions here are easy to reintroduce.
**Fix:** For each security-relevant item (#2, #4, #5, #26 at minimum), add a **named
regression test** proving the fix, and confirm the current code still satisfies it.
Note for #5: check whether port eviction can still `kill` a PID it doesn't own — only
processes InferenceBridge itself spawned should ever be terminated.
**Acceptance:** Regression tests exist and pass for #2/#4/#5/#26; `AUDIT-FINDINGS.md` is
updated from "Fixed first pass" to "Verified + test" (or re-opened with detail).

---

## P0 — Security: the webview trust boundary

### IB-FIX-004 — Content Security Policy is disabled [P0] *(security)*
**Where:** `src-tauri/tauri.conf.json` → `app.security.csp: null`; also
`app.withGlobalTauri: true`.
**Problem:** `csp: null` disables CSP for the webview. The app renders **untrusted model
output** as markdown/KaTeX/highlighted code/mermaid (react-markdown + rehype-* + mermaid).
Mermaid is sanitized, but the overall HTML/markdown pipeline is a large surface; any XSS
that slips through runs with **no CSP**, and with `withGlobalTauri: true` the global
`window.__TAURI__` bridge is reachable from injected script — turning an XSS into potential
command/IPC abuse.
**Fix:**
- Set a restrictive CSP: `default-src 'self'`; enumerate the exact `script-src`,
  `style-src` (KaTeX needs styles), `img-src`, `connect-src` (the local API origin) the app
  needs; avoid `'unsafe-inline'` for scripts (use nonces/hashes if required).
- Set `withGlobalTauri: false` unless a concrete feature needs the global bridge; use the
  `@tauri-apps/api` imports instead.
**Acceptance:** App runs under the CSP with no console violations; a probe string in model
output cannot execute script; `window.__TAURI__` is undefined in the renderer unless
explicitly required.

### IB-FIX-005 — Tighten the shell plugin / capability scope [P1] *(security)*
**Where:** `tauri.conf.json` `plugins.shell.open: true`; `capabilities/default.json`
grants `shell:allow-open`, `dialog:allow-open`.
**Problem:** `shell:allow-open` lets the frontend ask the OS to open URLs/paths. With
untrusted model output rendered as links, a crafted `file://`/custom-scheme/URL could be
opened. `open: true` is broad.
**Fix:** Constrain `shell.open` to an explicit URL/scheme allow-list (e.g. `https?://`
only). Ensure any "open link" path validates the scheme before calling the plugin. Review
whether the capability set is the minimum the UI actually uses.
**Acceptance:** Opening a non-http(s) or unexpected scheme from rendered content is
refused; normal external links still open.

---

## P1 — Reliability & maintainability

### IB-FIX-010 — Panic surface in backend request paths [P1]
**Where:** ~98 `unwrap`, ~253 `expect`, 15 `panic!` in `src-tauri/src`. Many `expect`s are
in inline tests (e.g. `completions.rs`), but audit the runtime paths first:
`api/completions.rs`, `api/server.rs`, `commands/*.rs`, `engine/process.rs`,
`normalize/tool_extract.rs`.
**Problem:** A panic in an async handler aborts that task/stream; on request-parsing paths
(model JSON, tool-call extraction, proxy forwarding) a malformed upstream/model response
can crash a generation instead of returning a clean HTTP error.
**Fix:** Replace `unwrap`/`expect` on external input with `?` + context or a mapped HTTP
error. Keep `expect` only for genuine invariants (with a message). Consider a targeted
`#![warn(clippy::unwrap_used)]` on the `api/` and `normalize/` modules.
**Acceptance:** No `unwrap`/`expect` on model/HTTP/proxy input in the listed files; a test
feeding malformed provider payloads returns `Err`/HTTP 4xx-5xx, not a panic.

### IB-FIX-011 — Oversized files hurt reviewability [P1]
**Where:** Backend — `completions.rs` 5,989 · `commands/browse.rs` 3,835 ·
`commands/model.rs` 3,662 · `engine/process.rs` 3,447 · `commands/image.rs` 2,267.
Frontend — `ModelSelector.tsx` 4,098 · `SettingsPanel.tsx` 2,369 ·
`DebugInspector.tsx` 1,834 · `BenchmarkPanel.tsx` 1,723 · `ModelBrowser.tsx` 1,657 ·
`App.tsx` 1,608 · `ChatPanel.tsx` 1,515.
**Problem:** `AUDIT-FINDINGS.md` #30 already flagged `completions.rs` and `ModelSelector.tsx`.
Files this size are hard to review, slow to compile, and hard for an assistant to edit
safely in one pass.
**Fix:** Split by responsibility behind stable interfaces. `completions.rs` →
streaming / non-streaming / tool-call repair / OpenAI-compat mapping. `ModelSelector.tsx`
→ presentational subcomponents + hooks (`useModelList`, `useModelActions`). Move behavior
in mechanical, test-covered steps.
**Acceptance:** Target no file over ~1,500 LOC initially; frontend + API tests still green.

### IB-FIX-012 — Consider hardening the API-key handling further [P1] *(security, optional)*
**Where:** `server.rs` `constant_time_eq`; config stores `server.api_key` as plaintext.
**Problem:** The comparison is already length-hardened and loops `max_len`, which is good.
Two refinements: (a) use a vetted crate (`subtle::ConstantTimeEq`) instead of a hand-rolled
loop, and (b) the key sits in the config file in plaintext — consider storing/comparing a
hash (you already depend on `sha2`), so a leaked config doesn't leak the live key.
**Acceptance:** Comparison uses `subtle` (or documented rationale for keeping the helper);
optionally, config holds a hash and the middleware compares hashes.

---

## P2 — Hygiene

### IB-FIX-020 — Remove stray artifacts from the working tree [P2] *(security smell)*
**Where (untracked, present on disk):** `strdemo.exe` (~260 KB), `strdemo.cpp`,
`.codex-vite.err.log`, `.codex-vite.log`.
**Problem:** These aren't committed (`.gitignore` covers `*.log`, and the `.exe` isn't
tracked), but an **unexplained 260 KB `.exe` sitting in a repo root** is exactly the kind
of thing a security review flags — provenance unknown, easy to ship by accident. The stray
Vite error logs are leftover debug output.
**Fix:** Delete `strdemo.exe`/`strdemo.cpp` (or move the demo into a clearly-labelled
`scratch/`/`examples/` dir with a note on what it is and where the binary came from) and
remove the `.codex-vite*` logs. Add a root `*.exe` ignore so a root binary can't be
committed accidentally.
**Acceptance:** Working tree has no unexplained binary at root; `git status` is clean of
these artifacts.

### IB-FIX-021 — Minor consistency / verification items [P2]
- **Edition drift:** backend is `edition = "2021"`; consider moving to 2024 to match the
  broader toolchain (only if deps support it — *unverified build*).
- **Cross-platform CI:** `ci.yml` checks on Ubuntu; `build.yml` covers win/mac/linux. Make
  sure the Rust check/test step (not just build) runs on `windows-latest` too, since the
  `#[cfg(windows)]` FFI in `lib.rs` is only exercised there.
- **`AUDIT-FINDINGS.md` naming:** it lives at repo root while newer specs are numbered under
  `docs/`; move it (and `API_GUI_ISSUES.md`, `IMPROVEMENTS_CHECKLIST.md`) under `docs/` and
  index them so there's one authoritative issue trail.

---

## Ground rules for the assistant doing the fixes

- **One issue ID per commit** (e.g. `IB-FIX-002: restrict CORS to app origin`).
- **Run `npm run build`, `npm test`, `cargo check`, `cargo clippy`, and `cargo test`
  before and after** each change — this review did not compile the project.
- **Security items (IB-FIX-001…005, 012):** write a failing test that demonstrates the
  exposure first, then fix until it passes.
- **Refactors (IB-FIX-011) must be behavior-preserving** — move + re-export, don't rewrite.
- **Don't regress the good parts:** keep strict TS, keep DOMPurify sanitization, keep the
  constant-time comparison.
- **Treat `AUDIT-FINDINGS.md` as the deeper backlog**; this file is the current top layer.

*Prepared 2026-09-05 from static review of the working tree. Counts are approximate and
include test code unless noted; confirm specifics with `cargo`/`npm` before acting.*

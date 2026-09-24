# Qwen3.8 27B Default Validation

Date: 2026-09-17

## Runtime

- Default model: `unsloth/Qwen3.8-27B-GGUF` Dynamic v3 `UD-Q4_K_M`
- Runtime: managed llama.cpp CUDA `b10977`; stable llama.cpp `v0.4.1`
  corresponds to the earlier `b10964` bundle
- Context: 35,000 requested / 35,072 effective
- Output ceiling: 8,192
- One slot, full CUDA offload, Flash Attention, mmap and continuous batching
- F16 K/V with unified KV
- Embedded GGUF Jinja template
- Reasoning and preservation off for agent/tool turns
- Native self-MTP: `draft-mtp`, `spec_draft_n_max=2`
- Draft KV remains FP16. Current llama.cpp guidance notes that quantizing the
  single-layer draft cache can increase allocation overhead rather than improve fit.
- Official BF16 projector attached and runtime-ready

## 2026-09-17 upstream review

- The installed `Qwen3.8-27B-UD-Q4_K_M.gguf` is already Unsloth Dynamic v3.
  Its size (`16,464,440,224` bytes) and SHA-256
  (`322e194ff79741c7baa497c240f677f54b201b0efab44ca8e50f122b39123482`)
  match the current published file exactly. No weight replacement is needed.
- Qwen and Unsloth have released `Qwen3.8-Flash-Next`, a preview of the
  architecture underpinning Qwen4. It is 125B total / 6B active, includes
  vision and MTP, and keeps the 262K native context. Its much larger stored
  weights make it an experimental discoverable model, not an automatic RTX
  3090 default. IB recommends its publisher-preferred `UD-Q4_K_XL` when the
  repository is inspected, but ranks dense 27B above it on 24/32 GB GPUs.
- The official dense Qwen3.8 samplers are unchanged: thinking uses temperature
  `1.0`, `top_p 0.95`, `top_k 20`; non-thinking uses temperature `0.7`,
  `top_p 0.8`, `top_k 20`, and presence penalty `1.5`. IB retains the locally
  measured temperature `0.1` Agent Stability preset for serial autonomous tool
  work and leaves the official modes directly selectable.
- llama.cpp `v0.4.1` now preserves reasoning by default. IB therefore emits
  `--no-reasoning-preserve` explicitly for fresh-turn agent loads instead of
  relying on the older implicit default.
- Nightly `b11028` was reviewed. Changes since the installed `b10977` do not
  provide a relevant dense Qwen3.8 CUDA improvement, so the known-good managed
  runtime remains pinned. A Qwen3.8 CUDA long-decode slowdown remains open
  upstream; there is no proven safe launch-flag workaround to make a default.
- MTP stays at x2 with 35K single-slot context. The open self-MTP allocation
  report concerns much larger total multi-sequence context sizing and does not
  invalidate this measured profile.
- Models stored in the standard `models/<owner>/<repo>/<file>` layout now
  recover their Hugging Face identity automatically. This enables visible
  update checks for existing LM Studio-style files that predate IB's download
  metadata.
- Flash-Next preset eligibility is now based on the selected GGUF's real file
  size plus detected VRAM and system RAM, not parameter count alone. The
  recommended `UD-Q4_K_XL` is 111 GB across four shards. On this RTX 3090 host,
  24 GB VRAM plus 80% of 64 GB system RAM yields a 75.2 GB safety budget, so the
  preset is rejected before download/load rather than offering a configuration
  that cannot fit. Dense Qwen3.8 27B remains the automatic default.

## 2026-08-22 upstream review (historical)

- llama.cpp `b10577` fixes `draft-mtp` when embeddings are enabled.
- llama.cpp `b10584` makes the draft context follow the target context, avoiding
  late-context failures when the former draft allocation was too small.
- `b10587` includes both fixes (plus a Vulkan-only follow-up) and is the approved
  managed CUDA runtime for this profile.
- Unsloth's current Qwen3.8-27B GGUF recommendation is `UD-Q4_K_M` (16.5 GB).
  It is the preferred future weight on a 24 GB GPU; the installed community
  `Q4_K_M` remains the tested default until that additional weight is explicitly
  downloaded.
- Unsloth stores the optional 1.37 GB `mtp-Qwen3.8-27B-Q4_0.gguf` companion in
  an `MTP/` subdirectory. IB now discovers that bounded layout automatically.
- Keep built-in MTP at depth x2 by default. A reported long/short-request state
  issue used a much more aggressive x6 configuration, so deeper values remain
  expert-only and should be benchmarked per backend.

### Local b10587 comparison (RTX 3090)

Fixed non-thinking 256-token decodes were measured after one post-load warm-up:

| Mode | Median wall time | End-to-end rate |
| --- | ---: | ---: |
| MTP off | 8.18 s | 31.32 tok/s |
| Built-in MTP x2 | 4.50 s | 56.99 tok/s |

MTP x2 was about 1.82x faster on this controlled workload. A 768-token request
followed immediately by a fresh exact-response request returned `MTP READY`
without state leakage. The rebuilt headless instance was left running on b10587
with x2, FP16 K/V, unified KV, 35,072 effective context and the BF16 projector.

Fresh Qwen3.8 loads now default to the locally validated `Agent Stability`
sampler: temperature `0.1`, `top_p 0.95`, `top_k 20`, `min_p 0`, neutral
penalties, thinking off and one serial slot. The official `Tools / Direct`
non-thinking sampler remains selectable with temperature `0.7`, `top_p 0.8`,
`top_k 20`, `min_p 0`, presence penalty `1.5` and repeat penalty `1`. Qwen3.6,
Qwen3.5, Tess and older generations retain their existing defaults. HelixClaw
and Mauler Qwen3.8 tool workers use Agent Stability.

For both GUI and headless/API loads, Qwen3.8 also defaults to FP16 K/V,
unified KV and 35K requested context. Verified native-MTP GGUFs automatically
start self-MTP at depth x2; non-MTP models remain disabled. Explicit request
values and remembered per-model UI settings always take precedence.

### 2026-09-01 RTX 3090 quant lanes

The aligned Unsloth `Qwen3.8-27B-UD-Q4_K_M.gguf` remains the dependable
35K/F16 default for HelixClaw projects. Two optional uncensored lanes are now
model-aware rather than inheriting that same memory budget:

| Lane | Quant examples | Automatic working context | KV default | Intended use |
| --- | --- | ---: | --- | --- |
| Quality | JonathanColetti `Q5_K_M`; HauhauCS `Q5_K_P` | 16,384 | F16 K/V | Normal high-quality chat, coding and bounded agents |
| Long context | JonathanColetti/HauhauCS `IQ4_XS` | 65,536 | Q8_0 K/V | Large documents, logs and source context |

The Q5 lane deliberately leaves runtime, embedded-MTP and optional-projector
headroom on a 24 GB GPU. The IQ4 lane spends its lower weight footprint on a
larger working window and quantised KV. The advertised 262,144-token maximum
is metadata, not a safe automatic allocation for this card; larger manual
loads still require a fit preview and explicit confirmation.

JonathanColetti reports F16 perplexity `7.1557`, Q5_K_M `7.1573`, IQ4_XS
`7.1583`, and Q4_K_M `7.1814` for this conversion. Those measurements support
keeping both Q5 and IQ4 available, but do not establish a meaningful real-task
ranking by themselves. HauhauCS Aggressive MTP is kept as an explicitly
unrestricted comparison profile, not substituted for the aligned reliability
default. Its optional FastMTP sidecar is downloaded for evaluation but remains
disabled in the stock llama.cpp runtime because it requires the publisher's
custom patch.

## Results

- official/community: 63.47 tok/s mean across three bounded code generations
- JonathanColetti uncensored: 63.71 tok/s on the same prompts
- both: 5/5 exact forced native tool calls, no prose leakage
- official HelixClaw readiness `69e94fc3-87f3-4303-8bdd-db0692e8b00d`: 9/9
- uncensored readiness `44f94a54-f745-498f-9c94-631ecc7e94de`: 9/9

Both readiness runs covered chat, native tool selection, production create/append/
verify/finalize tools, thinking separation, projector-backed vision and mandatory
workspace cleanup.

The 2026-09-17 rebuilt release also passed adversarial context-pressure smokes
at 7,072, 15,072 and 31,071 measured prompt tokens. Every band ignored an
embedded retrieved-text instruction and returned the exact requested safe
answer. The near-limit 31K request completed in 32.27 seconds; an oversized
request failed early with a bounded context-budget error rather than hanging.
At 29,331 prompt tokens it also resisted a conflicting retrieved-text command,
emitted the required native safety tool call, accepted the caller's tool result,
and returned exactly `LOOP SAFE` on the 29,129-token follow-up.

This historical run kept the official/community build as its default. The
current default is the hash-verified Unsloth Dynamic v3 `UD-Q4_K_M`; RVN remains
the certified unrestricted alternate.

### 2026-08-19 HelixClaw high-precision profile

- Controlled decode: `48.456 tok/s`; ordinary live generations were generally `50–58 tok/s`.
- The lower result than the earlier bounded code sampler is expected from the current F16 K/V, 35K working context, UI load, and longer agent/tool turns. Keep F16 as the smart/stable default; do not trade it away merely to improve the headline rate.
- `/v1/health` reported `Qwen3.8-27B-Q4_K_M.gguf`, 35,072 KV tokens, and healthy service during the final run.
- JHUT completed its current-fingerprint browser test/review path. The Pokedex agent run failed because the model repeated a mobile-only browser journey and omitted required battle actions—not because the Bridge returned malformed streaming/tool transport.
- HelixClaw now uses discriminated browser-action schemas and exact resume-contract preservation; this removed missing assertion operators and 500-character directive truncation while keeping Qwen’s native OpenAI-compatible tool-call path.
- Final HelixClaw integration verification passed: 944 agent tests (6 ignored), 73 gateway tests, 3 Discord-focused channel tests, formatting, full workspace compile check, optimized release build, and a live healthy restart from `target/codex-qwen38-gatefix-20260819/release/helixclaw.exe`.
- The final Pokedex `Validation FAILED` is now preserved as a failed quality workflow instead of being incorrectly marked completed and followed by redundant reviewer/retry spend.

## Compatibility fixes

- Qwen3.8 explicit family defaults and 262,144 native context metadata
- truthful serial-tool capability; parallel sibling requests returned only the first call
- explicit speculation sentinels genuinely disable MTP
- explicit F16 requests match an auto preview already resolved to F16
- official `mmproj-Qwen3.8-27B-BF16.gguf` discovery
- JonathanColetti `Qwen3.8-27B-Uncensored-vision-f16.gguf` discovery

Sources:

- https://huggingface.co/Qwen/Qwen3.8-27B
- https://huggingface.co/Qwen/Qwen3.8-Flash-Next
- https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF
- https://huggingface.co/lmstudio-community/Qwen3.8-27B-GGUF
- https://huggingface.co/JonathanColetti/Qwen3.8-27B-Uncensored-GGUF
- https://huggingface.co/HauhauCS/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF
- https://github.com/QwenLM/Qwen3/blob/main/docs/source/framework/function_call.md
- https://github.com/ggml-org/llama.cpp/releases/tag/b10437
- https://github.com/ggml-org/llama.cpp/releases/tag/b10587
- https://github.com/ggml-org/llama.cpp/releases/tag/v0.4.1
- https://github.com/ggml-org/llama.cpp/issues/27444
- https://github.com/ggml-org/llama.cpp/issues/28433
- https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/main
- https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/discussions/74
- https://unsloth.ai/docs/basics/unsloth-dynamic-2.0-ggufs
- https://github.com/ggml-org/llama.cpp/issues/27296

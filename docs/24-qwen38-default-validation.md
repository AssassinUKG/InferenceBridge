# Qwen3.8 27B Default Validation

Date: 2026-08-22

## Runtime

- Default model: `lmstudio-community/Qwen3.8-27B-GGUF` Q4_K_M
- Runtime: llama.cpp `b10488` for the 2026-08-19 high-precision benchmark;
  managed runtime updated and validated on `b10587` on 2026-08-22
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

## 2026-08-22 upstream review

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

## Results

- official/community: 63.47 tok/s mean across three bounded code generations
- JonathanColetti uncensored: 63.71 tok/s on the same prompts
- both: 5/5 exact forced native tool calls, no prose leakage
- official HelixClaw readiness `69e94fc3-87f3-4303-8bdd-db0692e8b00d`: 9/9
- uncensored readiness `44f94a54-f745-498f-9c94-631ecc7e94de`: 9/9

Both readiness runs covered chat, native tool selection, production create/append/
verify/finalize tools, thinking separation, projector-backed vision and mandatory
workspace cleanup.

The official/community build remains the default because the measured speed difference
is noise and the official lineage is cleaner. The uncensored build is a certified
alternate.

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
- https://huggingface.co/lmstudio-community/Qwen3.8-27B-GGUF
- https://huggingface.co/JonathanColetti/Qwen3.8-27B-Uncensored-GGUF
- https://github.com/QwenLM/Qwen3/blob/main/docs/source/framework/function_call.md
- https://github.com/ggml-org/llama.cpp/releases/tag/b10437
- https://github.com/ggml-org/llama.cpp/releases/tag/b10587
- https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/main
- https://unsloth.ai/docs/basics/unsloth-dynamic-2.0-ggufs
- https://github.com/ggml-org/llama.cpp/issues/27296

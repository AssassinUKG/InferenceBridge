# Upstream runtime and local-framework update plan

Date: 2026-10-29
Status: **Audit complete; capability metadata and structured MCP image slices implemented; remaining slices staged**

## Purpose

This plan reconciles InferenceBridge with current llama.cpp, Unsloth Studio, LM Studio, Jan, Ollama,
vLLM, and SGLang behavior that matters to IB, NanoCyber, HelixClaw, and TheMauler. It covers the
remaining recommendations from the 2026-10-29 online audit and deliberately keeps live runtime and
model configuration unchanged until each candidate passes its qualification gate.

Primary upstream references:

- [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases)
- [llama.cpp server documentation](https://github.com/ggml-org/llama.cpp/tree/master/tools/server)
- [Unsloth releases](https://github.com/unslothai/unsloth/releases)
- [LM Studio changelog](https://lmstudio.ai/changelog)
- [Jan releases](https://github.com/janhq/jan/releases)
- [Ollama releases](https://github.com/ollama/ollama/releases)
- [vLLM documentation](https://docs.vllm.ai/)
- [SGLang documentation](https://docs.sglang.ai/)

## A. Structured multimodal tool results — P0

Source status: **implemented 2026-10-29; live IDA/Burp qualification pending**.

### Gap

IB already accepted user-supplied images and had a qualified Qwen/Orca projector path, but a generic
MCP result was serialized as one JSON string. Image blocks therefore became base64 text, competed
with the 48 KiB model tool-result budget, and could be truncated before a vision model saw them.
Recent Jan and LM Studio changes preserve image content returned by tools instead of flattening it
into text.

### Implementation

- Added a structured model-facing tool result containing bounded text blocks plus validated image
  blocks (`data` plus MIME type) held only for the active in-memory model request.
- Raw image bytes are stripped from the persisted JSON card; IB persists digest, MIME type, decoded
  size, and the existing audited server/tool call identity.
- Image delivery is gated on both static model capability and active `vision_runtime_ready` state.
- MCP images and captions are labelled as untrusted tool data; they cannot change tool policy or scope.
- Per-image, per-result/tool-loop, decoded-byte, block-count, MIME, base64, and signature limits are
  enforced before a data
  URL or artifact.
- For non-vision runtimes, metadata is preserved with an explicit “image not delivered” reason.
- Focused fixtures cover valid stdio image results, mixed text/image, invalid signature, excessive
  blocks, error-result redaction, untrusted multimodal construction, and static/projector gating.
- The complete Rust gate passes (455 tests), together with Clippy (`-D warnings`), rustfmt, and the
  whitespace-error diff check.

### Acceptance

Still required: an MCP screenshot from IDA Pro and one from Burp Suite must reach the active model as actual image
content, produce a receipt-backed audit card without embedded base64, and remain bounded when the
tool returns malicious or excessive data.

## B. Qualified llama.cpp candidate

> **2026-11-04 update:** The operator-authorised restore is complete. The active `bin` slot is now
> the qualified b11981 CUDA 12.4 asset, while the b11981 CPU asset is preserved in `bin-previous` as
> rollback. A four-model native self-MTP CUDA matrix passed with exact output equivalence and
> 1.76x–1.87x higher decode throughput. b12110 was subsequently downloaded into the isolated
> candidate slot and passed Orca/Qwen output and acceleration checks, but it was rejected for
> promotion because RVN MTP fell to 25.59 tok/s versus 73.66 tok/s on b11981. See
> `docs/37-qwen-speculative-decoding-audit-2026-11-03.md`; the b11218 statement below is retained as
> the historical state when this plan was written.

IB's active qualified runtime remains b11218. The audit observed upstream around b11906, while the
previous staged candidate was b11873. Do not auto-replace the active binary.

The candidate pipeline must:

1. stage a versioned binary and record source URL, release/build identity, size, and SHA-256;
2. compare `--help` and server capability output before generating flags;
3. run CPU/startup, text, streaming, tools, reasoning on/off, embeddings/rerank, multimodal, unload,
   reload, cancellation, concurrent-request, and malformed-request gates;
4. run the real OrcaCyber Nano profile at 32,768 context on the RTX 3090 and record VRAM, prompt
   processing, generation speed, and idle behavior;
5. run HelixClaw and TheMauler compatibility smokes; and
6. promote only after explicit operator approval, preserving the current rollback slot.

Any regression keeps b11218 active. Candidate download, promotion, restart, and live configuration
changes remain separate authorised actions.

## C. Modern model capability discovery — slice started

### Landed

`GET /v1/models` now includes the modern `architecture.input_modalities` and
`architecture.output_modalities` object. Managed models advertise `text` plus `image` input only
when the scanned profile is vision-capable; output remains conservatively `text`. External LM Studio
or SGLang architecture metadata is preserved when supplied. When it is absent, capability remains
unknown instead of being misreported as non-vision.

This metadata is intentionally separate from `vision_runtime_ready`: clients can distinguish a
vision-capable artifact from a currently attached projector.

### Next

- Add audio input/output capability without claiming it before an audio runtime is integrated.
- Add stable capability objects for tools, embeddings, rerank, image generation, decision endpoints,
  and structured outputs.
- Expose capability provenance (profile, GGUF/HF metadata, runtime probe, or upstream provider).
- Add contract tests consumed by NanoCyber, HelixClaw, and TheMauler.

## D. Decision-model endpoint

Current upstream llama-server builds are adding System 1/decision-model routing. IB should expose a
stable provider-neutral contract only after the candidate supports it:

- authenticated `/v1/decisions` plus compatibility routing for upstream `/v1/systemone`;
- a decision-model registry separate from the main generation model;
- explicit load/readiness/capacity state and no transparent fallback that changes semantics;
- bounded decision schema with provenance, latency, selected action, confidence/abstention, and
  optional trace reference; and
- UI settings and Runtime Doctor checks.

NanoCyber may use this for cheap routing/risk decisions, but scope, execution admission, and evidence
gates remain code-owned.

## E. Prompt progress

Add upstream prompt-processing progress support without mixing it with generated tokens:

- request progress only when the active runtime advertises it;
- parse the upstream prompt-progress event into a distinct typed event;
- include processed/total tokens and phase, not prompt text;
- show it in Chat, Logs, API streams, and long-context load diagnostics;
- keep event ownership request-scoped and discard late events after cancel/disconnect; and
- tolerate runtimes/providers that omit the event.

Acceptance uses a large prompt, visible monotonic progress, cancellation during prompt ingestion,
and no false generated-token accounting.

## F. Runtime efficiency controls

The current config already supports ordinary draft/MTP speculative decoding. Newer upstream work
adds further MoE cache and probabilistic/draft batching controls. Add them only as runtime-probed,
advanced settings:

- discover exact supported flags from the staged binary;
- store requested versus effective values in the launch snapshot;
- never pass unknown flags to an older runtime;
- add conservative defaults and per-model profile hints rather than global enablement;
- benchmark prompt/decode speed, acceptance rate, output equivalence, VRAM/RAM, and cancellation;
- reject settings that exceed admitted memory or are incompatible with the selected model; and
- expose the effective launch arguments in Runtime Doctor.

No performance feature may weaken request ownership, tool parsing, reasoning separation, or model
identity checks.

## G. Voice integration

The voice lab already proved local Qwen ASR/TTS round trips, while the desktop intentionally has no
production STT/TTS dependency. Implement it as a separately owned queue:

- push-to-talk attachment with explicit recording state and bounded duration;
- local transcription producing a reviewable text draft before send;
- optional read-aloud from final answer text only, never hidden reasoning/tool data;
- microphone/device selection, cancellation, retry, and accessible keyboard controls;
- GPU ownership/handoff compatible with the LLM and image queues;
- durable metadata but no raw audio retention by default; and
- authenticated API endpoints only after the UI path is qualified.

Voice must not block ordinary text chat and must remain disabled when the selected runtime cannot
meet its declared capability.

## H. New model-family profiles

Add conservative recognition and benchmark-required profiles for newly observed model families and
artifacts, including DeepSeek V4.1, GLM 5.3, Nemotron 3.5, Muse Spark, and EmbeddingGemma 2.

For each family:

- inspect official metadata, chat template, tokenizer, tool protocol, reasoning markers, modality,
  context/output limits, rope behavior, and upstream runtime support;
- never infer vision/audio/tools solely from a marketing family name;
- preserve embedded GGUF/Jinja metadata unless an exact reviewed override is required;
- use text-only/native-API conservative defaults for unknown fine-tunes;
- add filename/HF metadata fixtures, request snapshots, parser tests, and malformed-call repair tests;
- benchmark on the actual target hardware before exposing an “official” profile; and
- keep embedding-only models out of chat/model-load flows.

## Ordered delivery

1. Rebuild and run structured MCP image-block IDA/Burp live acceptance (source slice landed).
2. Candidate llama.cpp qualification without promotion.
3. Complete capability schema and cross-client contract tests.
4. Prompt progress.
5. Conservative new-family profile recognition.
6. Decision endpoint after candidate support is proven.
7. Probed performance controls.
8. Voice UI/runtime integration.

Each slice must update `FIXES-RECENT.md`, add focused tests, run the proportional Rust/frontend
gate, and leave the canonical live config byte-for-byte unchanged unless the operator explicitly
authorises a separate live change.

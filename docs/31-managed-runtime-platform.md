# Managed runtime platform additions

Implemented October 2026. These additions preserve InferenceBridge's normal
single-model RTX 3090 path while exposing larger application features as
explicit, bounded capabilities.

## Managed model lanes

OpenAI-compatible requests can use these model aliases:

- `ib:auto` or `ib:quality` — exact reviewed aligned Qwen3.8 Q4 file;
- `ib:agent` — the same reviewed Qwen3.8 agent/tool file;
- `ib:coder` — the reviewed Qwen3.8 quality file used for the coding lane;
- `ib:unrestricted` — exact `RVN-Q4_K_M-multilingual-mtp.gguf`;
- `ib:fast` — exact reviewed Qwen3.5 4B Q4 file.

The manifest in `src-tauri/src/models/aliases.rs` is the single source of
truth. Resolution is exact and case-insensitive; it never substitutes a
similar quant or fine-tune. If none of the reviewed filenames is scanned, the
alias returns `missing_model`. Both chat requests and explicit
`POST /v1/models/load` requests use the same resolver.

`GET /v1/router/status` reports the exact local path, content SHA-256 metadata,
effective profile fingerprint, projector/template candidates and readiness for
every alias. `ready` requires the running runtime reference to match the
scanned path, SHA-256 and effective profile; a local file without verified hash
metadata is reported as `identity_hash_unavailable`, never as identity-ready.
Lanes use JIT model swaps through the existing managed loader. They do not try
to keep multiple 27B models resident on a 24 GB GPU. Automatic model changes
must remain explicitly enabled before a lane may swap the loaded model.

An unrestricted-looking name is not treated as proof of abliteration. The
reviewed RVN filename plus non-conflicting Hugging Face provenance is required,
and model provenance remains visible in Models.

## Authentication and provider diagnostics

When API authentication is configured, protected endpoints return
`missing_api_key` if the client supplied no credential and `invalid_api_key`
when a supplied Bearer or `x-api-key` value is rejected. The credential is
never echoed. Runtime Doctor additionally reports stable
`network_failure`, `missing_api_key`, `invalid_api_key`, `missing_model`,
`model_not_loaded`, `missing_runtime`, and `provider_error` codes, plus only a
boolean indicating whether a provider credential is configured.

## Project knowledge / RAG

- `POST /v1/knowledge/documents` with `{ "name", "content", "source"? }`
- `GET /v1/knowledge/documents`
- `DELETE /v1/knowledge/documents/:id`
- `POST /v1/knowledge/search` with `{ "query", "top_k"? }`
- `GET /v1/knowledge/runtime`
- `POST /v1/knowledge/runtime/benchmark`
- `POST /v1/knowledge/runtime/stop`

Documents are persisted in the IB application-data directory. Ingestion is
bounded to 8 MiB per document. Retrieval always has deterministic overlapping
chunks and lexical scoring, so it works without loading a second model. The
optional dedicated lane adds embedding similarity and an optional reranker
without changing the public document contract. Lexical matches seed the
candidate pool, while a bounded sample of other chunks allows semantic matches
even when the query and document share no literal terms.

The auxiliary llama.cpp processes are lazy, independently stoppable, and use
ephemeral loopback ports. Their default is zero GPU layers, 2K context and one
slot, preserving RTX 3090 VRAM for the active Qwen3.8 chat model. Changing a
knowledge setting stops the old auxiliary processes before the next request.
If launch, embedding, or reranking fails, the request returns lexical results
with the fallback mode and warning instead of breaking chat or Responses.
Settings > Knowledge & RAG provides GGUF pickers, live status, stop control and
a 32-sample acceptance benchmark. IB does not auto-download an embedding model
or claim semantic mode until the operator explicitly selects and benchmarks
one.

Callers can opt a string-input Responses request into retrieval with
`"rag": true` or `"knowledge": { "top_k": 6 }`. Retrieved text is marked as
untrusted and injected with numbered citation anchors.

Desktop Chat has a per-conversation Project knowledge switch in the composer.
The adjacent control imports UTF-8 text/Markdown/code files (up to 8 MiB each)
into the shared IB knowledge store and lists/removes those imported copies.
When enabled, each new chat turn retrieves up to four bounded passages through
the same semantic/lexical lane, puts them in that request's prompt only, and
stores a numbered source card alongside the assistant reply. The original
user message and subsequent turns are not rewritten with retrieved excerpts.
Imported documents are global across IB chats; the opt-in switch is per chat.
PDF and Word extraction and folder watching remain future work.

## Durable background Responses

Local `POST /v1/responses` accepts `"background": true` when `stream` is false.
It returns HTTP 202 and a `resp_bg_*` ID. Poll with `GET /v1/responses/:id` and
cancel with `DELETE /v1/responses/:id`.

Job state is atomically persisted. If IB restarts during a run, the record is
recovered as `interrupted` instead of remaining permanently `in_progress`.
Background work still uses the ordinary scheduler, live logs, model router,
auth policy and global emergency stop.

## External observability

`GET /v1/metrics/prometheus` exports low-cardinality Prometheus text for runtime
health, active generation, context capacity, request/error/cancellation/load
counters, last request latency, prompt speed and decode speed. A Prometheus
receiver in an OpenTelemetry Collector can scrape this endpoint directly.
The existing JSON endpoint remains at `GET /v1/metrics`.

## Persistent prompt/KV sessions and LoRA

Settings now exposes:

- a slot-save folder (`--slot-save-path`);
- idle-slot caching (`--cache-idle-slots`);
- one GGUF LoRA adapter path per line (`--lora`);
- opt-in adapters (`--lora-init-without-apply`).

These flags apply on the next load. The base model remains unchanged, and LoRA
adapters are opt-in by default so a newly registered adapter cannot silently
affect every Qwen3.8 request. llama.cpp's proxied `/slots` and
`/lora-adapters` endpoints remain the source of truth for live operations.

## Smart tool routing

The Tools panel enables smart routing by default and exposes at most six
prompt-relevant schemas. Permissions are evaluated first: routing can hide an
enabled tool but can never grant a disabled tool. Execution stays serial and
the existing maximum-call budget still applies. This reduces tool-choice noise
for Qwen3.8 without changing the audit or approval boundary.

## Qwen3.8 compatibility notes

- Qwen3.8 remains ranked above Qwen3.6/Qwen3.7 in every automatic lane.
- Dense 27B `UD-Q4_K_M` remains the aligned quality default on RTX 3090.
- RVN `Q4_K_M` multilingual MTP remains the explicit unrestricted lane.
- Native/companion MTP stays verified and opt-in where tensor evidence is not
  present; no filename-only speculative launch was added.
- Reasoning preservation remains explicit. Tool/agent turns keep fresh
  reasoning and serial calls; deep reasoning can opt into preserved thinking.
- The native 262K capability remains metadata, not a promise that a 24 GB card
  should launch at 262K. Existing quant-aware working-context defaults remain.

### October 2026 source check

- The official 27B card confirms 262,144 native context, optional extension to
  1M, per-request thinking control, `reasoning_effort`, and
  `preserve_thinking`. IB keeps those controls explicit instead of forcing a
  1M allocation or carrying hidden reasoning through every tool turn.
- Unsloth currently publishes a separate 1.37 GB Q4_0 MTP companion for the
  27B GGUF. IB's family/parameter matching and auxiliary-file filtering cover
  that layout without presenting the companion as a chat model.
- llama.cpp now exposes `draft-mtp` as a first-class speculation type, but a
  current upstream report shows accepted-token/cache reuse trouble on repeated
  hybrid-model turns. For that reason IB does not force a separate Qwen3.8 MTP
  companion into the quality/agent lanes. MTP remains a visible, benchmarkable
  acceleration option after exact compatibility checks; correctness-sensitive
  agent work keeps the ordinary decode path unless the selected GGUF itself
  has verified native prediction heads or the operator explicitly configures
  the matching companion.


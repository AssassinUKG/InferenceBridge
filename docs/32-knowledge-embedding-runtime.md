# Dedicated knowledge embedding and reranking runtime

Implemented October 2026. This is an optional semantic upgrade for IB's
persistent project-knowledge store; it does not replace the active chat model
or the existing no-model retrieval path.

## Runtime boundary

- Embedding and reranking run in separate, lazy `llama-server` processes on
  ephemeral loopback ports.
- The default uses zero GPU layers, 2K context, one slot, mmap and system RAM,
  leaving the RTX 3090 available to Qwen3.8.
- The embedding server launches with `--embeddings --pooling last`, matching
  Qwen's official Qwen3-Embedding GGUF guidance; an optional
  cross-encoder launches with `--reranking --pooling rank`.
- A settings change or explicit stop shuts down both auxiliary processes.
- No model is downloaded automatically. Model paths must refer to existing
  local GGUF files selected under **Settings > Knowledge & RAG**.

## Retrieval and failure behavior

Lexical results seed a bounded candidate window. Unmatched chunks fill unused
candidate slots so embeddings can bridge vocabulary differences without
embedding the entire store on every query. IB blends normalized lexical and
cosine scores, then optionally applies the configured reranker. Chunk vectors
are cached in memory with a fixed 4,096-entry bound and are invalidated when a
document is deleted.

Qwen3-Embedding queries receive a technical project/code retrieval instruction
while stored chunks remain unmodified. This follows Qwen's instruction-aware
retrieval guidance and keeps cached document vectors reusable between queries.

If the auxiliary model is disabled, missing, unhealthy or returns invalid
vectors, search stays available in lexical mode and exposes the fallback reason
in `warning`. The Responses RAG path uses the same retrieval code and continues
to mark retrieved text as untrusted evidence.

## Acceptance gate

Use **Benchmark lane** in Settings or
`POST /v1/knowledge/runtime/benchmark`. The check embeds 32 representative
technical passages, verifies consistent finite vectors, records dimensions and
throughput, and currently requires at least 2 vectors/second. It also requires
the known-relevant passage to beat an unrelated passage by at least 0.1 cosine
similarity. When a reranker is configured, its classifier score must pass the
same relevant-vs-irrelevant separation gate. This rejects older Qwen3 reranker
GGUF conversions that load successfully but return inverted or near-zero
scores. A successful result is evidence that the selected model works with the
host and installed llama.cpp build; it is not a quality claim for an unrelated
model.

## RTX 3090 host certification

Certified on the Ryzen 7 5800X / 64 GB RAM / RTX 3090 host with the managed
llama.cpp build 11218. Both accepted models run with zero GPU layers so Qwen3.8
retains the full card:

| Role | Model | Pinned revision / SHA-256 | Measured result |
| --- | --- | --- | --- |
| Embedding | Official `Qwen3-Embedding-0.6B-Q8_0.gguf` (639 MB) | `370f27d7` / `06507c7b...49c3e439` | 1024 dimensions; four texts in 146–189 ms; relevant cosine 0.7538 vs 0.0994 unrelated; about 1.25 GB RAM |
| Reranking | `Voodisss/Qwen3-Reranker-4B-GGUF-llama_cpp` Q4_K_M (2.38 GB) | `1b452c80` / `2a693b22...994258b` | relevant score 0.99638 vs 0.0000014 unrelated; three documents in 420 ms; about 3.22 GB RAM |

Two 0.6B community reranker conversions were rejected even though they loaded:
`mradermacher/Qwen3-Reranker-0.6B-GGUF` Q8_0 and
`prithivMLmods/Qwen3-Reranker-0.6B-seq-cls-GGUF` Q8_0 both ranked the unrelated
cake passage above the relevant scheduler passage with near-zero scores. They
are not configured. This demonstrates why successful process startup is not an
adequate reranker acceptance test.

The accepted paths are visible under **Settings > Knowledge & RAG** with eight
CPU threads, 2K context, batch 512, four-times candidate depth and 0.75 semantic
weight. Lexical fallback remains available if either auxiliary process fails.

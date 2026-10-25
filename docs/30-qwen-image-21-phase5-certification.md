# Qwen-Image 2.1 Phase 5 Certification

**Date:** 2026-09-26  
**Host:** Windows, RTX 3090 24 GB  
**Image runtime:** `stable-diffusion.cpp` commit `740c7ae`  
**Image bundle:** Unsloth Qwen-Image 2.1 Q4_K_M with Qwen3-VL Q4_K_XL,
BF16 VAE, and F16 vision projector

## Certified in the live release

- A real reference-image edit completed at 1024x1024 with the Qwen-Image 2.1
  reference path. It preserved the source bridge composition and title while
  changing the palette and lighting. The run took 40.36 seconds and produced a
  validated 950,561-byte PNG.
- A full queue accepted one active plus four waiting jobs and rejected the next
  request with HTTP 429. Queue positions were republished after cancellation.
- Reusing an idempotency key returned the original job instead of creating a
  duplicate.
- Queued cancellation and active cancellation both reached honest terminal
  states. Active cancellation removed its partial output, left no image child
  process, and restored chat before the next queued job started.
- The remaining queued renders ran one at a time. Their measured render times
  were 28.35 and 29.09 seconds.
- SSE reconnect produced a complete current snapshot with the same revision and
  terminal fields as polling.
- A synchronous API client was disconnected after one second; its accepted job
  continued exactly once and completed/restored in 28.82 seconds.
- Every completed or cancelled swap restored the same unrestricted Qwen3.8
  runtime at 35,072 context, FP16 K/V cache, two MTP draft tokens, reasoning
  disabled, and the same projector/template configuration.

## Abrupt-restart recovery

IB was force-stopped during a 20-step render. On the next launch it:

- reaped the orphaned `sd-cli` process;
- found no partial output to expose as a result;
- recovered the persisted job as `failed` with
  `error = application_restarted`; and
- did not leave the job looking active indefinitely.

That test also exposed a Windows socket-linger issue: the dead IB PID could
remain the kernel-reported owner of port 8804 after `tasklist` no longer knew
the process. The previous five-second bind retry then left the desktop running
without its API. The server now retries for up to 60 seconds, logs at bounded
intervals, and still refuses to terminate an unrecognized process. Focused
tests cover both eventual port release and deadline expiry.

The rebuilt release was also tested under real contention: a separate listener
held port 8804 for eight seconds while IB launched. That exceeds the former
five-second retry window. After the listener released the port, the same IB
process bound successfully, `/v1/health` and the API smoke test passed, the
Qwen-Image 2.1 capability reported ready, and no `sd-cli` or `llama-server`
child remained.

## Phase 5 fault matrix and soak — completed 1 October 2026

The current release ran its production chat unload/image process/chat restore
lifecycle against a deterministic native fault runner. The runner does not
allocate the GPU or alter the real image weights, but it is launched through the
same shell-free process boundary and exercises the same timeout, cancellation,
output validation, cleanup and exact Qwen3.8 restoration code used by
Qwen-Image 2.1.

All 15 scenarios passed in 261.40 seconds with
`Qwen3.8-27B-Q4_K_M.gguf` at 35,072 context:

- cancellation removed the child and restored chat;
- a real 30-second process timeout failed safely and restored chat;
- an independent non-zero native crash surfaced its stderr and restored chat;
- a CUDA out-of-memory-style native failure surfaced `out of memory` and
  restored chat;
- a successful process that wrote corrupt non-PNG output was rejected, cleaned
  up and followed by an exact chat restore; and
- ten consecutive successful unload/image/restore cycles passed without a
  changed restoration snapshot, leaked GPU reservation, active generation or
  surviving child process.

The certification gate is now enabled in the active configuration. The helper
source and build instructions are retained under `image-gen-lab/test-harness`
so this matrix can be repeated after image-runner or model-lifecycle changes.

## AI-to-image-to-AI handoff and midway chat FIFO

The rebuilt 27 September 2026 release adds a visible per-conversation chat FIFO
for messages entered while Qwen-Image owns the GPU:

- the composer remains usable during a direct image run or an AI-requested image
  tool call;
- Enter queues the complete turn, including sampling controls and an optional
  image attachment, instead of silently doing nothing;
- queued turns are numbered, removable, capped at 16 per conversation, and are
  never sent while an accepted image job is active or waiting;
- all accepted image jobs finish FIFO before chat turns begin draining FIFO;
- only one queued chat turn is dispatched at a time, after a real chat model is
  loaded again; and
- if restoration fails, the turns remain visibly queued in `Waiting for model`
  state rather than being discarded.

The release was live-tested with `Qwen3.8-27B-Q4_K_M.gguf`. Two 1024x1024,
8-step Qwen-Image 2.1 jobs were submitted while the model was loaded. The second
job remained queued until the first completed and restored chat. Both completed
with `chat_restore_status = restored`, in 32.43 and 30.84 seconds respectively.

An API chat request during image ownership received an explicit HTTP 503 with
`chat will resume after model restoration`; external callers therefore cannot
race the managed GPU transition. The desktop catches the equivalent user action
in its visible FIFO instead. After the second restoration, the runtime still
matched the original launch profile:

- model: `Qwen3.8-27B-Q4_K_M.gguf`;
- context: 35,072;
- projector: Qwen3.8 BF16 mmproj;
- KV cache: FP16 K/V;
- template: embedded GGUF Jinja;
- reasoning: off;
- speculation: `draft-mtp`, two tokens; and
- sampler: temperature 0.1, top-p 0.95, top-k 20.

A post-restore request answered exactly `HANDOFF_OK` at 39.68 decode tokens/s,
with both draft tokens accepted. The image queue and active chat request were
empty afterward and no `sd-cli` child remained.

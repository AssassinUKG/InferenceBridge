# Qwen and speculative-decoding audit

Date: 2026-11-03 (live qualification updated 2026-11-04)
Status: **Source support updated; CUDA/self-MTP qualified on the installed models; application-specific vision qualification still pending**

## Result

InferenceBridge now treats model-native speculative decoding as a GGUF capability, not a filename
convention. A main GGUF containing `.nextn.` or `.mtp.` prediction-head tensors automatically uses
self-MTP with `--spec-type draft-mtp --spec-draft-n-max 2`. A separate draft model is not required.
An explicit `disabled`, `off`, or `none` setting remains an operator override.

The 2026-11-03 scan of the configured LM Studio model root found:

| Installed GGUF | Relevant capability | IB default |
| --- | --- | --- |
| `RVN-Q4_K_M-multilingual-mtp.gguf` | Vision, reasoning, tools, embedded MTP | Self-MTP x2 |
| `OrcaCyber-Nano-1.0-AI-Defense-Mix-15.7G.gguf` | Vision, reasoning, tools, embedded MTP | Self-MTP x2 |
| `Qwen3.8-27B-Q4_K_M.gguf` | Vision, reasoning, tools, embedded MTP | Self-MTP x2 |
| `Qwen3.8-27B-UD-Q4_K_M.gguf` | Vision, reasoning, tools, embedded MTP | Self-MTP x2 |
| `Tess-4-27B-Q4_K_M.gguf` | Vision, reasoning and tools; no MTP tensor table evidence | Speculation off |
| `mxbai-embed-large-v1-f16.gguf` | Embeddings | Not applicable; excluded from the chat-model list |

This means every currently installed chat GGUF that can safely use native self-MTP is covered,
including renamed derivatives such as OrcaCyber and RVN. Tess remains off deliberately: a model or
parent directory name is not enough evidence, and asking llama.cpp for an MTP context on a GGUF
without prediction heads is an invalid launch.

No matching external DFlash, EAGLE-3, DSpark, or MTP companion was installed in the scanned model
root. The four embedded-MTP models do not need one. An official 27B external MTP companion exists,
but it is a large optional download and is not automatically fetched or paired.

## Current Qwen changes that matter to IB

Qwen3.8-27B is the current dense local Qwen line relevant to this host. It is a native
vision-language 27B model, has a 262,144-token native context, is trained with multiple MTP steps,
and adds first-class `reasoning_effort` plus `preserve_thinking`. IB already carries the corresponding
vision/projector, reasoning-generation, reasoning-preservation, tools and self-MTP controls.

Official model information:

- <https://github.com/QwenLM/Qwen3.8>
- <https://huggingface.co/Qwen/Qwen3.8-27B>

The current llama.cpp speculative interface supports self-MTP, ordinary draft models, EAGLE-3,
DFlash, DSpark and draftless n-gram modes. Its current draft controls use the
`--spec-draft-*` namespace. IB previously retained several old `--draft-*` spellings. The launch
builder now emits:

- `--spec-draft-n-max`
- `--spec-draft-n-min`
- `--spec-draft-p-min`

The old persisted `draft_max_tokens` setting is migrated to `--spec-draft-n-max` when the newer
field is unset. A runtime capability probe retains legacy spelling only for an older custom binary
that does not advertise the current flag. IB also probes the wider current draft surface so Runtime
Doctor can report it accurately.

Current llama.cpp reference: <https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md>

## Live CUDA and self-MTP qualification — 2026-11-04

The rebuilt release executable was restarted, and IB's built-in rollback control atomically restored
the qualified b11981 CUDA 12.4 package to the active `bin` slot. The b11981 CPU package is preserved
in `bin-previous` as the rollback. The active CUDA server asset is
`llama-b11981-bin-win-cuda-12.4-x64.zip` with server SHA-256
`dcb0f6be103aec6c55a365be71a678c0cf620f9c85bf9a16de78090edd44ddbb`.

All four installed native-MTP chat models then ran deterministic MTP x2 and non-speculative
comparisons on the RTX 3090. Every launch reported CUDA, one slot, the expected context and an
attached vision projector. Each MTP run produced byte-identical output to its baseline and was
materially faster:

| Model | Tokens | MTP x2 | MTP off | Speed-up | Output equivalence |
| --- | ---: | ---: | ---: | ---: | --- |
| RVN Q4_K_M multilingual MTP | 320 | 73.79 tok/s | 39.36 tok/s | 1.87x | Exact; SHA-256 `D2B530135DE1299E49AECBB017CE25BCC71F5473CF38A2D565B24E87FB6971A8` |
| OrcaCyber Nano 15.7G | 231 | 72.90 tok/s | 41.43 tok/s | 1.76x | Exact; SHA-256 `09360828EA174697E48CDD84A1DD120AAC426824818B640CF4151AD5B8BADF15` |
| Qwen3.8-27B Q4_K_M | 231 | 75.80 tok/s | 40.48 tok/s | 1.87x | Exact; SHA-256 `09360828EA174697E48CDD84A1DD120AAC426824818B640CF4151AD5B8BADF15` |
| Qwen3.8-27B UD-Q4_K_M | 231 | 75.05 tok/s | 40.96 tok/s | 1.83x | Exact; SHA-256 `09360828EA174697E48CDD84A1DD120AAC426824818B640CF4151AD5B8BADF15` |

Observed GPU memory during the matrix was approximately 19.0–21.0 GiB. The public OpenAI-compatible
usage payload exposes prompt/completion counts but not llama.cpp draft-generated/draft-accepted
counters, so this pass records output equivalence and end-to-end decode throughput rather than
inventing an acceptance ratio.

RVN was restored as the final live model at 35,072 effective context with CUDA, Flash Attention,
self-MTP x2, one slot and its projector attached. A final deterministic request returned the exact
`GPU MTP OK` control, model detail reported `vision-ready`, and API health reported `ok`.

The runtime manager also reported b12102 as an available CUDA candidate on 2026-11-04. It was not
downloaded or promoted; it remains a separately staged qualification task.

## Runtime state and upstream cautions

The newest upstream release observed during the original 2026-11-03 audit was b12063; the runtime
manager reported b12102 available the following day. The installed and live-qualified IB runtime is
b11981 (`0.8.0-dev`, commit `da6c30ade`). A newer candidate must not be promoted solely because its
build number is higher. Recent upstream work is still moving quickly around MTP, DFlash, hybrid Qwen
execution and accelerator-specific paths.

Relevant current cautions:

- A Qwen3.8 external-MTP short-prompt corruption/premature-EOS fix was merged in llama.cpp PR 30604.
  The local b11981 build post-dates that fix, and the 2026-11-04 local CUDA output-equivalence and
  throughput matrix passed for all four embedded-MTP models.
- Qwen3.8 MTP with unified KV and more than one parallel slot has had hybrid-model failures. IB's
  Qwen3.8-family default of one slot avoids that known combination.
- A current HIP issue reports heavy prefill loss with MTP. This host is NVIDIA/CUDA, so it is not a
  direct blocker, but it reinforces qualifying the actual backend rather than extrapolating from a
  different accelerator.

References:

- <https://github.com/ggml-org/llama.cpp/releases>
- <https://github.com/ggml-org/llama.cpp/issues/30782>
- <https://github.com/ggml-org/llama.cpp/issues/30368>
- <https://github.com/ggml-org/llama.cpp/issues/31495>
- <https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF/blob/main/mtp-Qwen3.8-27B-Q4_0.gguf>

## Historical local runtime finding

On 2026-11-03, the active `bin` package was the b11981 CPU asset and `bin-previous` held the b11981
CUDA 12.4 asset. That source-only audit did not mutate live state. On 2026-11-04, the operator
authorised the restore; the CUDA package is now active and the CPU package is preserved as rollback.

## Acceptance sequence status

1. **Passed:** rebuilt IB; CLI capability output labels all four compatible GGUFs `self-mtp` and
   leaves Tess non-MTP.
2. **Passed:** restored b11981 CUDA 12.4; b11981 CPU remains available as rollback.
3. **Passed:** each compatible launch used `--spec-type draft-mtp --spec-draft-n-max 2`, one slot and
   no external `-md` companion.
4. **Passed:** deterministic on/off output-equivalence and throughput matrix completed for all four
   compatible models.
5. **Passed with telemetry limitation:** decode throughput, output hashes, elapsed time, VRAM and
   errors were recorded; the public usage contract does not expose draft acceptance counters.
6. **Partial:** projector readiness and a final RVN vision-ready status passed. Live IDA Pro and Burp
   screenshot samples, plus the wider tool/reasoning matrix, remain separate application tests.
7. **Pending:** qualify b12102 or a later candidate in a staged slot before explicit promotion.

Source validation added in this slice covers renamed derivative detection, explicit opt-out,
non-MTP rejection, modern flag emission, legacy runtime fallback, persisted-setting migration and
exclusion of dedicated embedding GGUFs from the chat-model capability list.

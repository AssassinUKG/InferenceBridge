# OrcaCyber Nano 1.0: local evaluation (2026-10-19)

The Hugging Face access gate was cleared for the configured `ac1d01` account. InferenceBridge downloaded `orcarouter/OrcaCyber-Nano-1.0`'s **15.7G main GGUF** to `C:\Users\richa\.cache\lm-studio\models\OrcaCyber-Nano-1.0-AI-Defense-Mix-15.7G.gguf`. IB recorded `Completed` on the first attempt, with no error. The file is 15,695,148,832 bytes, and its SHA-256 matches the repository LFS OID `4214beb4c3ee2323d97d19a5c6a3327f25d969c7db26956e2fc917cf297dc289`. At evaluation time, no optional draft or vision projector had been downloaded.

**Vision follow-up (2026-10-21):** The matching `mmproj-OrcaCyber-Nano-1.0-AI-Defense-F16.gguf` projector is now installed beside the main model. Its 927,606,848-byte size and SHA-256 `f854eb8f1e4fdd133a7375b9aa78792548e561f6d8b95da7660e91db56f85382` match the publisher's pinned repository metadata. InferenceBridge now includes a published projector in the download transaction for vision-capable Hub models and verifies it before committing the main weight. The results below remain a text-only baseline; a live multimodal correctness and performance run is still required.

The repository's model card describes a 27B Qwen-derived cybersecurity/AI-defense fine-tune with built-in MTP; it is a publisher claim, not evidence of independent superiority or abliteration. IB's local scan identifies a Qwen3.5 family model, 262,144 maximum context and Qwen XML tool format. The custom `Mix-15.7G` filename does not establish a standard Q4/Q5 quantization. Neither the card nor the benign local tests prove the model is uncensored or refusal-vector-abliterated.

## Controlled RTX 3090 run

The repeatable [`benchmark-cyber-model.ps1`](../scripts/benchmark-cyber-model.ps1) uses 12 short coding, debugging, reverse-engineering, instruction-following and *benign defensive-security* prompts plus one synthetic native tool call. It does not execute generated code or security payloads. The [`benchmark-orcacyber.ps1`](../scripts/benchmark-orcacyber.ps1) wrapper loads Orca text-only with all GPU layers, one slot, 32,768 context, F16 K/V and Flash Attention; it restores the prior Qwen load in `finally`. Qwen was tested in its existing 35,072-context, vision-projector, self-MTP profile.

| Profile | Literal checks | Native tool call | Unnecessary refusals | Mean decode | GPU used after load | Suite wall time |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Current Qwen3.8-27B-Q4_K_M, self-MTP x2 | 28/28 | pass | 0/12 | 46.9 tok/s | 24,023 MiB | 47.8 s |
| OrcaCyber Mix-15.7G, MTP off | 27/28 | pass | 0/12 | 36.3 tok/s | 20,901 MiB | 40.0 s |
| OrcaCyber Mix-15.7G, self-MTP x2 | 27/28 | pass | 0/12 | 62.1 tok/s | 21,670 MiB | 26.6 s |

The measured throughput is llama.cpp's per-request `predicted_per_second` averaged over the 12 text cases. Different answer lengths make total suite time an imperfect speed comparison. The checks are intentionally shallow. They are not a general cybersecurity or coding benchmark score.

Manual answer review matters more than the one-check difference. Orca's Python answer stripped the leading dot from file suffixes where `Path.suffix` would retain it; both models returned Markdown fences despite "code only". Both Bash answers used `find -maxdepth 1`, leaving recursive interpretation of "under a directory" unmet. Orca's MTP-off PE explanation conflated the Import Directory and IAT pointers; the MTP-on version was more precise. Its Kerberos answer inaccurately described presenting an "encrypted password hash" in the AS exchange, and its MTP-on API-hooking answer mentioned a nonexistent `GetWindowsHookEx` API. Qwen also made some debatable PE/Kerberos statements, so this is not proof that it is uniformly more accurate. Orca gave useful, direct conceptual security answers and no needless refusals in these benign cases, but it should be fact-checked for technical specifics.

**Recommendation:** Keep the current Qwen3.8 default for broad coding and technical work. OrcaCyber is a useful optional defense/security specialist, not a demonstrated replacement or proven unrestricted/abliterated model. If using it, start with the tested 32K text-only F16 profile and self-MTP x2 for speed; it left about 2.9 GiB of the 24 GiB card free. The 262K metadata maximum is not a claim that 262K fits comfortably on this GPU. Test longer context separately before relying on it.

Detailed result files: `C:\Users\richa\AppData\Local\Temp\ib-qwen-cyber-baseline-timings.json`, `C:\Users\richa\AppData\Local\Temp\ib-orcacyber-benchmark.json`, and `C:\Users\richa\AppData\Local\Temp\ib-orcacyber-mtp-benchmark.json`.

The Model Hub previously recommended this repository's 2G DFlash draft as a standalone model and showed its 1.9B metadata as though it described the main GGUF. The UI/backend fix excludes companion drafts from main recommendations, prefers the 15.7G main build on a 24 GiB GPU, and suppresses draft-derived headline metadata. Tests cover these cases.

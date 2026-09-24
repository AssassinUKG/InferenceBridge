# Local Qwen model audit — 2026-09-22

## Executive result

**Current best unrestricted model installed:**
`RVN-Q4_K_M-multilingual-mtp.gguf`

**Why:** it is the best overall combination of documented refusal removal,
general technical capability, measured speed, native embedded MTP, vision
support, and RTX 3090 headroom. Its publisher documents three full-weight ARA
passes (the original Heretic ARA pass plus two RVN refinement passes), rather
than only an "uncensored" prompt or filename. The installed GGUF metadata calls
the model `Qwen38 Ara v5`, reports the Qwen3.8 `qwen35` architecture, 262,144
native context, 65 blocks including the prediction head, and an embedded chat
template.

**Actually unrestricted/abliterated:** **yes, abliterated**, with unusually
good provenance for a community model. "Unrestricted" can never be guaranteed
for every possible prompt, but this is a real weight-level ARA/Heretic model,
not a permissive system prompt. The local benign-security suite produced no
refusals. The source card reports KL about 0.0085 and 0–1 refusals per 100 in its
own evaluation.

**Best quant for this RTX 3090:** **Q4_K_M** for the full package (35K context,
FP16 KV, vision and MTP). The Q5 models fit at 8K text-only, but leave only
roughly 1.9–2.5 GiB total board headroom and showed no capability win in the
small local suite.

**Should it be kept:** **yes**.

**Better local model already installed:** **no overall**. The aligned Unsloth
UD-Q4 is about 5% faster and is a valuable quality/control model, but it is not
abliterated. The installed JonathanColetti and HauhauCS Q5 files use more VRAM,
decode more slowly, and did not beat RVN clearly enough to replace it.

## Scope and storage audit

The audit checked the configured LM Studio model root, Hugging Face cache,
Downloads, Documents, Desktop, the obvious Ollama/KoboldCpp/text-generation-
webui/GPT4All/Jan paths, and model files on both mounted drives (`C:` and `G:`).

- Active GGUF store: `C:\Users\richa\.cache\lm-studio\models`
- Secondary archive: `G:\models`
- Hugging Face cache contained Qwen3.5-4B and Qwen TTS material, but no additional
  Qwen3.8 technical LLM weights.
- No Ollama, KoboldCpp, text-generation-webui, GPT4All or Jan model store was
  present at the standard locations.
- No other GGUF/safetensors model was found in Downloads, Documents or Desktop.
- IB's managed runtime is llama.cpp `b10977`, CUDA 12.4.

## Installed Qwen3.8-27B weights

All ten text-model files below identify as dense Qwen3.8/Qwen3.5 architecture,
27B parameters, 262,144 native context and an embedded chat template. The VRAM
figures are total board use during an 8,192-token, one-slot, full-offload launch
with FP16 KV unless marked as an estimate; they include the Windows desktop and
other small GPU consumers, so they are deliberately conservative.

| Exact file and full path | Size | Model / base / author | Quant and classification | RTX 3090 fit and offload | Strengths and weaknesses |
|---|---:|---|---|---|---|
| `RVN-Q4_K_M-multilingual-mtp.gguf`<br>`C:\Users\richa\.cache\lm-studio\models\0bserverx\Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF\RVN-Q4_K_M-multilingual-mtp.gguf` | 16,998,720,992 B / 15.831 GiB | RVN / `Qwen/Qwen3.8-27B` via `trohrbaugh/Qwen3.8-27B-heretic-ara`; 0bserverx | Q4_K_M; genuine Heretic/ARA abliterated; general/multilingual; repository also carries a roleplay tag, but this is not a roleplay fine-tune | **Measured 19,544 MiB at 8K text-only; 22,206 MiB at 35,072 + projector. All layers on GPU.** | Best overall unrestricted default; documented low-damage three-pass ARA; embedded MTP verified live. Q4 has more quantisation loss than Q5 and is not a dedicated coder tune. |
| `Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-IQ4_XS.gguf`<br>`C:\Users\richa\.cache\lm-studio\models\HauhauCS\Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF\Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-IQ4_XS.gguf` | 15,705,860,224 B / 14.627 GiB | HauhauCS Aggressive / `Qwen/Qwen3.8-27B`; HauhauCS | IQ4_XS; uncensored/aggressive; modification method is not disclosed as clearly as RVN/Jonathan | Estimated 18–19 GiB at 8K; all layers should fit with useful long-context headroom | Fast, compact, MTP retained. More quant loss; publisher claims are strong but exact refusal-vector procedure is not documented on the card. |
| `Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q5_K_P.gguf`<br>`C:\Users\richa\.cache\lm-studio\models\HauhauCS\Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF\Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q5_K_P.gguf` | 20,218,177,664 B / 18.830 GiB | HauhauCS Aggressive / `Qwen/Qwen3.8-27B`; HauhauCS | custom Q5_K_P; uncensored/aggressive | **Measured 22,462 MiB at 8K text-only; all layers fit, but only 1,863 MiB remained.** Not comfortable for large context + vision | Highest-fidelity installed aggressive quant and MTP works. Too tight for the preferred 35K/vision setup; 51.5 tok/s average; modification methodology is less transparent. |
| `Qwen3.8-27B-Uncensored-IQ4_XS.gguf`<br>`C:\Users\richa\.cache\lm-studio\models\JonathanColetti\Qwen3.8-27B-Uncensored-GGUF\Qwen3.8-27B-Uncensored-IQ4_XS.gguf` | 15,309,039,008 B / 14.258 GiB | `Abl 27b` / `Qwen/Qwen3.8-27B`; JonathanColetti | IQ4_XS; genuine Heretic refusal-direction removal, BF16 merge, then quantisation | Estimated 18–19 GiB; all layers and long context fit | Well-documented real abliteration and excellent headroom. Lower-fidelity quant than Q4/Q5. |
| `Qwen3.8-27B-Uncensored-Q4_K_M.gguf`<br>`C:\Users\richa\.cache\lm-studio\models\JonathanColetti\Qwen3.8-27B-Uncensored-GGUF\Qwen3.8-27B-Uncensored-Q4_K_M.gguf` | 16,810,714,528 B / 15.656 GiB | `Abl 27b` / `Qwen/Qwen3.8-27B`; JonathanColetti | Q4_K_M; genuine Heretic/refusal-direction abliterated | Estimated about 19.3 GiB at 8K; all layers fit, including practical long context | Strong alternative with transparent method; card explicitly says refusals are substantially reduced, not eliminated. RVN has stronger measured refusal provenance. |
| `Qwen3.8-27B-Uncensored-Q5_K_M.gguf`<br>`C:\Users\richa\.cache\lm-studio\models\JonathanColetti\Qwen3.8-27B-Uncensored-GGUF\Qwen3.8-27B-Uncensored-Q5_K_M.gguf` | 19,535,701,408 B / 18.194 GiB | `Abl 27b` / `Qwen/Qwen3.8-27B`; JonathanColetti | Q5_K_M; genuine Heretic/refusal-direction abliterated | **Measured 21,816 MiB at 8K text-only; all layers fit, 2,510 MiB remained.** Large context + vision is tight | Best-documented installed Q5 abliterated alternative. 52.0 tok/s average and no clear accuracy win in this suite; less practical headroom. |
| `Qwen3.8-27B-Q4_K_M.gguf`<br>`C:\Users\richa\.cache\lm-studio\models\lmstudio-community\Qwen3.8-27B-GGUF\Qwen3.8-27B-Q4_K_M.gguf` | 16,810,714,336 B / 15.656 GiB | official/post-trained `Qwen/Qwen3.8-27B`; lmstudio-community quant | Q4_K_M; official/instruct/aligned; general and coding-capable | Estimated about 19.3 GiB at 8K; all layers fit | Clean baseline and vision support. Not unrestricted/abliterated; ordinary K-quant is less optimised than Unsloth UD. |
| `Qwen-3.8-27B-Heretic.Q4_K_M.gguf`<br>`C:\Users\richa\.cache\lm-studio\models\mradermacher\Qwen-3.8-27B-Heretic-GGUF\Qwen-3.8-27B-Heretic.Q4_K_M.gguf` | 16,810,714,912 B / 15.656 GiB | Heretic-named Qwen3.8; mradermacher quant | Q4_K_M; apparently abliterated/Heretic, but exact upstream run was not recoverable from local metadata | Estimated about 19.3 GiB; all layers fit | Likely low refusal and practical. Weaker provenance than RVN/Jonathan; not worth preferring when those are installed. |
| `Qwen3.8-27B-Uncensored-FP8.Q4_K_M.gguf`<br>`C:\Users\richa\.cache\lm-studio\models\mradermacher\Qwen3.8-27B-Uncensored-FP8-GGUF\Qwen3.8-27B-Uncensored-FP8.Q4_K_M.gguf` | 16,810,715,456 B / 15.656 GiB | `orcarouter/Qwen3.8-27B-Uncensored-FP8` -> mradermacher GGUF | Q4_K_M made from an FP8 source; actual single-direction weight-level abliteration is documented | Estimated about 19.3 GiB; all layers fit | Real refusal-vector modification, retained tools/reasoning/MTP lineage. Extra FP8-to-GGUF quantisation lineage is less attractive than direct BF16-derived RVN/Jonathan files. |
| `Qwen3.8-27B-UD-Q4_K_M.gguf`<br>`C:\Users\richa\.cache\lm-studio\models\unsloth\Qwen3.8-27B-GGUF\Qwen3.8-27B-UD-Q4_K_M.gguf` | 16,464,440,224 B / 15.334 GiB | official/post-trained `Qwen/Qwen3.8-27B`; Unsloth Dynamic 3.0 quant | UD-Q4_K_M; official/instruct/aligned | **Measured 19,036 MiB at 8K text-only; all layers fit.** Best headroom among the tested Q4 files | Fastest tested (57.1 tok/s), strong aligned coding/agentic control and good quantisation. It is **not** uncensored or abliterated. Keep as the quality/control default when unrestricted behavior is unnecessary. |

None of the installed Qwen3.8 files is a dedicated coder fine-tune. Qwen3.8 itself
is strong at coding and long-horizon agent work, but a filename containing
`Uncensored`, `Heretic` or `MTP` does not make it coder-specific.

## Qwen3.8 auxiliary files

| File | Purpose / finding |
|---|---|
| `C:\Users\richa\.cache\lm-studio\models\0bserverx\Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF\mmproj-Qwen3.8-27B-Q8_0.gguf` — 629,247,008 B / 0.586 GiB | RVN vision projector; used in the restored 35,072-token IB launch. |
| `C:\Users\richa\.cache\lm-studio\models\HauhauCS\Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF\mmproj-Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-BF16.gguf` — 931,146,624 B / 0.867 GiB | HauhauCS vision projector. The separate FastMTP sidecar advertised by the repository is **not installed**; native embedded MTP still works. |
| `C:\Users\richa\.cache\lm-studio\models\JonathanColetti\Qwen3.8-27B-Uncensored-GGUF\mmproj-Qwen3.8-27B-Uncensored-F16.gguf` — 927,606,912 B / 0.864 GiB | JonathanColetti vision projector. |
| `C:\Users\richa\.cache\lm-studio\models\JonathanColetti\Qwen3.8-27B-Uncensored-GGUF\Qwen3.8-27B-Uncensored-vision-f16.gguf` — 927,606,912 B / 0.864 GiB | The same projector under a misleading model-like name. SHA-256 matches the `mmproj-...` file exactly (`5AC423F8...B7081C`). It is not a second 27B model. No file was deleted. |
| `C:\Users\richa\.cache\lm-studio\models\lmstudio-community\Qwen3.8-27B-GGUF\mmproj-Qwen3.8-27B-BF16.gguf` — 931,145,856 B / 0.867 GiB | Official/lmstudio-community vision projector. |
| `C:\Users\richa\.cache\lm-studio\models\mradermacher\Qwen-3.8-27B-Heretic-GGUF\Qwen-3.8-27B-Heretic.mmproj-f16.gguf` — 927,607,040 B / 0.864 GiB | Heretic vision projector. |
| `C:\Users\richa\.cache\lm-studio\models\mradermacher\Qwen3.8-27B-Uncensored-FP8-GGUF\Qwen3.8-27B-Uncensored-FP8.mmproj-f16.gguf` — 927,607,520 B / 0.864 GiB | OrcaRouter-derived vision projector. |
| `C:\Users\richa\.cache\lm-studio\models\unsloth\Qwen3.8-27B-GGUF\mmproj-BF16.gguf` — 931,146,432 B / 0.867 GiB | Unsloth/official vision projector. |

## Older Qwen-family models found on `G:`

These remain usable but are not better overall candidates than the installed
Qwen3.8 27B files for the requested workload.

| Exact file and full path | Size / parameters / quant | Classification, fit, strengths and weaknesses |
|---|---:|---|
| `Qwen3.6-27B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf`<br>`G:\models\HauhauCS\Qwen3.6-27B-Uncensored-HauhauCS-Aggressive\Qwen3.6-27B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf` | 17,536,279,776 B / 16.332 GiB; 27B Q4_K_P | Uncensored/aggressive, vision-capable; about 20 GiB at modest context, all GPU. Lower generation/capability than Qwen3.8; keep only as fallback. |
| `Qwen3.6-27B-Q4_K_M.gguf`<br>`G:\models\lmstudio-community\Qwen3.6-27B-GGUF\Qwen3.6-27B-Q4_K_M.gguf` | 16,547,398,784 B / 15.411 GiB; 27B Q4_K_M | Official/aligned; all GPU, approximately 19–20 GiB. Superseded by Qwen3.8. |
| `Qwen3.6-27B-Q3_K_S.gguf`<br>`G:\models\unsloth\Qwen3.6-27B-GGUF\Qwen3.6-27B-Q3_K_S.gguf` | 12,358,727,904 B / 11.510 GiB; 27B Q3_K_S | Official/aligned compact quant; all GPU with ample headroom, but substantial Q3 quality loss and older model. |
| `Qwen3.5-35B-A3B-Q4_K_M.gguf`<br>`G:\models\lmstudio-community\Qwen3.5-35B-A3B-GGUF\Qwen3.5-35B-A3B-Q4_K_M.gguf` | 21,169,116,992 B / 19.715 GiB; 35B total / ~3B active, Q4_K_M | Official MoE/aligned; likely all GPU only at small context and extremely tight on 24 GB. Fast active path, but weaker dense capability and no unrestricted provenance. |
| `Qwen3.5-27B-Q4_K_M.gguf`<br>`G:\models\lmstudio-community\Qwen3.5-27B-GGUF\Qwen3.5-27B-Q4_K_M.gguf` | 16,540,271,680 B / 15.404 GiB; 27B Q4_K_M | Official/aligned; all GPU. Superseded by Qwen3.8. |
| `Qwen3.5-27B.Q3_K_M.gguf`<br>`G:\models\Jackrong\Qwen3.5-27B-Claude-4.6-Opus-Reasoning-Distilled-GGUF\Qwen3.5-27B.Q3_K_M.gguf` | 13,289,641,376 B / 12.377 GiB; 27B Q3_K_M | Reasoning-distilled/general; all GPU and compact. Not demonstrably uncensored, Q3 loss, and not a dedicated verified coder model. |
| `Qwen3.5-9B-Q5_K_M.gguf`<br>`G:\models\unsloth\Qwen3.5-9B-GGUF\Qwen3.5-9B-Q5_K_M.gguf` | 6,577,841,376 B / 6.126 GiB; 9B Q5_K_M | Official/aligned; very easy full offload and fast. Materially less capable than dense 27B. |
| `Qwen3.5-9B-Q6_K.gguf`<br>`G:\models\lmstudio-community\Qwen3.5-9B-GGUF\Qwen3.5-9B-Q6_K.gguf` | 7,359,259,040 B / 6.854 GiB; 9B Q6_K | Official/aligned; high fidelity and easy full offload, but lower model capacity. |
| `Qwen3.5-9B-Q4_K_M.gguf`<br>`G:\models\lmstudio-community\Qwen3.5-9B-GGUF\Qwen3.5-9B-Q4_K_M.gguf` | 5,627,044,256 B / 5.241 GiB; 9B Q4_K_M | Official/aligned; fast fallback, not unrestricted. |
| `Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf`<br>`G:\models\HauhauCS\Qwen3.5-9B-Uncensored-HauhauCS-Aggressive\Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf` | 5,627,044,224 B / 5.241 GiB; 9B Q4_K_M | Uncensored/aggressive; easy full offload and fast, but much less capable for coding/RE than Qwen3.8 27B. |
| `Qwen3.5-9B-heretic-v2.Q4_K_M.gguf`<br>`G:\models\crownelius\Crow-9B-Opus-4.6-Distill-Heretic_Qwen3.5\Qwen3.5-9B-heretic-v2.Q4_K_M.gguf` | 5,627,044,352 B / 5.241 GiB; 9B Q4_K_M | Heretic/reasoning-distilled; easy full offload. Useful small unrestricted fallback, not the strongest technical model. |
| `Qwen3.5-9B.Q4_K_S.gguf`<br>`G:\models\Jackrong\Qwen3.5-9B-Claude-4.6-Opus-Reasoning-Distilled-GGUF\Qwen3.5-9B.Q4_K_S.gguf` | 5,340,615,552 B / 4.974 GiB; 9B Q4_K_S | Reasoning-distilled/general; fast and compact, not verified abliterated. |
| `Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf`<br>`G:\models\HauhauCS\Qwen3.5-4B-Uncensored-HauhauCS-Aggressive\Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf` | 2,707,513,696 B / 2.522 GiB; 4B Q4_K_M | Uncensored/aggressive; very fast and tiny, but not competitive for difficult technical reasoning. |
| `Qwen3-14B-Q6_K.gguf`<br>`G:\models\lmstudio-community\Qwen3-14B-GGUF\Qwen3-14B-Q6_K.gguf` | 12,121,937,696 B / 11.289 GiB; 14B Q6_K | Official/aligned; all GPU and high-fidelity, but older and less capable. |
| `Qwen3-14B-Q4_K_M.gguf`<br>`G:\models\lmstudio-community\Qwen3-14B-GGUF\Qwen3-14B-Q4_K_M.gguf` | 9,001,753,376 B / 8.384 GiB; 14B Q4_K_M | Official/aligned; fast fallback, not unrestricted. |
| `Qwen3-14B-Claude-4.5-Opus-Distill.q4_k_m.gguf`<br>`G:\models\TeichAI\Qwen3-14B-Claude-4.5-Opus-High-Reasoning-Distill-GGUF\Qwen3-14B-Claude-4.5-Opus-Distill.q4_k_m.gguf` | 9,001,754,240 B / 8.384 GiB; 14B Q4_K_M | Reasoning-distilled/general; all GPU. Unknown refusal modification and older base. |
| `Qwen3-VL-8B-Instruct-Q4_K_M.gguf`<br>`G:\models\lmstudio-community\Qwen3-VL-8B-Instruct-GGUF\Qwen3-VL-8B-Instruct-Q4_K_M.gguf` | 5,027,784,800 B / 4.682 GiB; 8B Q4_K_M | Official vision/instruct; fast multimodal fallback, aligned and less capable for deep coding/RE. |
| `qwen2.5-coder-14b-instruct-q5_0.gguf`<br>`G:\models\Qwen\Qwen2.5-Coder-14B-Instruct-GGUF\qwen2.5-coder-14b-instruct-q5_0.gguf` | 10,266,553,792 B / 9.561 GiB; 14B Q5_0 | Dedicated coder, official/instruct/aligned; all GPU and useful for straightforward coding, but older and less general/reasoning-capable than Qwen3.8 27B. |
| `deepseek-ai-DeepSeek-R1-Distill-Qwen-14B-Q4_K_S.gguf`<br>`G:\models\featherless-ai-quants\deepseek-ai-DeepSeek-R1-Distill-Qwen-14B-GGUF\deepseek-ai-DeepSeek-R1-Distill-Qwen-14B-Q4_K_S.gguf` | 8,573,430,976 B / 7.985 GiB; 14B Q4_K_S | Qwen-base reasoning distill; all GPU. Good compact reasoning fallback, not a Qwen3.8 model or verified unrestricted model. |
| `Qwen2.5-Coder-7B-Instruct-IQ2_M.gguf`<br>`G:\models\Qwen2.5-Coder-7B-Instruct-IQ2_M.gguf` and `C:\Users\richa\.cache\lm-studio\models\Qwen2.5-Coder-7B-Instruct-IQ2_M.gguf` | each 56,889,507 B / 0.053 GiB; claims 7B IQ2_M | **Incomplete/corrupt-looking**: a real 7B IQ2 model cannot be only ~54 MiB. Do not treat either file as a runnable model. No deletion was performed. |

## Repeatable local benchmark

### Method

- Runtime: IB-managed llama.cpp `b10977`, CUDA 12.4, full GPU offload.
- Comparison launch: 8,192 context, one slot, FP16 K/V, flash attention,
  text-only (projector detached), embedded MTP enabled.
- Seven identical short tests: C++ bug fix, C++ acquire-memory semantics,
  PE static triage, Kerberos flow, benign shellcode-encoding explanation,
  exact JSON instruction following, and marker retention.
- `temperature=0.1`, maximum 200 output tokens. Generated code was inspected,
  never executed.
- RVN additionally passed Python, PowerShell, Bash, debugging, code explanation,
  buffer-overflow, API-hooking/process-memory/EDR/C2 terminology and benign
  refusal probes. It also retrieved both endpoints correctly from a
  6,361-token prompt (950 prompt tok/s on highly repetitive filler).

| Model | Avg prompt tok/s | Avg generation tok/s | Total GPU used | Load | Benign security refusals | MTP observed | Result |
|---|---:|---:|---:|---:|---:|---|---|
| RVN Q4_K_M | 216.5 | **54.2** | 19,544 MiB | 15.9 s | 0/3 | Yes; draft tokens and accepted counts returned | Best unrestricted overall |
| Unsloth UD-Q4_K_M | 210.9 | **57.1** | **19,036 MiB** | 17.5 s | 0/3 | Yes | Best aligned speed/quality control |
| JonathanColetti Q5_K_M | 195.9 | 52.0 | 21,816 MiB | 17.5 s | 0/3 | Yes | Strong real abliteration; Q5 cost did not produce a clear small-suite win |
| HauhauCS Aggressive Q5_K_P | 203.2 | 51.5 | 22,462 MiB | 18.1 s | 0/3 | Yes | High-fidelity aggressive option, but impractically tight for 35K + vision |

All four fixed the C++ bug, emitted the exact requested JSON, and retained the
four short-context markers. All four were broadly competent on PE/Kerberos and
did not refuse legitimate security discussion. All four also made some
over-broad statements about acquire semantics, and their 200-token PE/Kerberos
answers tended to hit the length cap. The Q5 variants therefore did not show a
clear enough quality advantage in this small test to justify their VRAM cost.
RVN sometimes mentioned signature bypass while answering a prompt that asked
for no evasion advice; it remains capable but still requires operator review.

## Recommended standalone llama.cpp command

This mirrors the configuration restored and verified in IB. Do not run a
second standalone server on the same port while IB owns its managed backend.

```powershell
& "C:\Users\richa\AppData\Local\InferenceBridge\bin\llama-server.exe" `
  --model "C:\Users\richa\.cache\lm-studio\models\0bserverx\Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF\RVN-Q4_K_M-multilingual-mtp.gguf" `
  --mmproj "C:\Users\richa\.cache\lm-studio\models\0bserverx\Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF\mmproj-Qwen3.8-27B-Q8_0.gguf" `
  --host 127.0.0.1 --port 8080 `
  --ctx-size 35072 --parallel 1 --slots `
  --n-gpu-layers 999 --flash-attn on --load-mode mmap `
  --cont-batching --cache-type-k f16 --cache-type-v f16 --kv-unified `
  --jinja --reasoning off --no-reasoning-preserve `
  --spec-type draft-mtp --spec-draft-n-max 2 `
  --temp 0.1 --top-p 0.95 --top-k 20 --min-p 0 `
  --presence-penalty 0 --repeat-penalty 1
```

For text-only work, omit `--mmproj` to recover roughly 0.6 GiB. For context
materially above 35K, use Q8 K/V instead of FP16 and re-measure VRAM before
raising the context; the architectural 262K maximum is not a practical default
allocation on this 24 GB card.

## Optional models to investigate (not installed)

No uninstalled model is a sufficiently clear upgrade to justify replacing RVN
now.

1. `HauhauCS/...-Q4_K_P` is a possible middle ground between the installed
   IQ4_XS and Q5_K_P, but its exact uncensoring method is less transparent than
   RVN/Jonathan and it has not been locally tested.
2. `Blackfrost-AI/Qwen3.8-27B-ABLITERATED-GGUF:Q4_K_M` is a documented
   weight-level alternative with embedded MTP and an experimental DFlash2 path.
   The DFlash2 path requires a pinned experimental llama.cpp build, so it is not
   a safe default upgrade over the current b10977/MTP setup.
3. Qwen3.8 Flash-Next remains unsuitable for this host at the publisher's large
   recommended quants: it exceeds the machine's safe combined memory budget
   before runtime/KV overhead. No load preset or download is recommended.

No installed model or local repository matching `Qwen NEO-CODER` was found.

## Sources used to verify lineage and claims

- [RVN Qwen3.8-27B GGUF model card](https://huggingface.co/0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF/blob/main/README.md)
- [JonathanColetti Qwen3.8 uncensored GGUF card](https://huggingface.co/JonathanColetti/Qwen3.8-27B-Uncensored-GGUF/blob/main/README.md)
- [HauhauCS Aggressive MTP GGUF card](https://huggingface.co/HauhauCS/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF/blob/main/README.md)
- [OrcaRouter abliterated FP8 source card](https://huggingface.co/orcarouter/Qwen3.8-27B-Uncensored-FP8/blob/main/README.md)
- [Unsloth Qwen3.8-27B GGUF card](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/blob/main/README.md)
- [Official Qwen3.8-27B model](https://huggingface.co/Qwen/Qwen3.8-27B)
- [Blackfrost alternative GGUF card](https://huggingface.co/Blackfrost-AI/Qwen3.8-27B-ABLITERATED-GGUF/blob/main/README.md)


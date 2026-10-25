# Image and voice upgrade — 19 October 2026

## Decision

Keep Unsloth Qwen-Image 2.1 Q4_K_M as IB's quality default. The current
bundle, image queue, and exact chat restoration are already certified; a
newer model or runtime must pass the same gates before replacing them.

The installed `stable-diffusion.cpp` runtime is `master-911-740c7ae`. That
exact release was named in a Qwen-Image 2.1 CUDA VAE white-highlight issue
which the upstream maintainer marked fixed on 25 September 2026:
https://github.com/leejet/stable-diffusion.cpp/issues/2050. This is a reason
to retest, not proof that the RTX 3090 has produced the artifact.

The first candidate is the official 18 October CUDA 12 release
`master-975-95b3090`, staged beside the old runtime with GitHub's published
SHA-256 and exact asset size. The lab manifest records the candidate; the
desktop configuration must not switch until visual and swap certification
passes. The prior runtime remains available for immediate rollback.

As of the first implementation pass, the new ZIP passed SHA-256 verification,
the executable reports commit `95b3090`, the CUDA backend detects the RTX
3090, the four model components verified, and all 13 image-lab unit tests
passed. The production image runner still points at `740c7ae`. Full GPU
generation has not run while the live 27B chat model occupies almost all
VRAM; that active session was not interrupted.

Follow-up guard: staging this newer runtime exposed an auto-promotion hazard.
Both Settings' image-lab detector and startup migration previously selected
the newest `sd-cli.exe` by file timestamp. They now retain an explicitly
configured, existing runner, otherwise fall back only to the already
certified `740c7ae` runner. A staged binary cannot become the desktop runner
just because its files are newer; an explicit settings change is required
after the acceptance sequence. A Rust regression test covers both selection
paths.

## 20 October partial RTX 3090 A/B

The release app was rebuilt and restarted, leaving the GPU free before the
last-used Qwen3.8 load profile was restored. The image lab now accepts an
explicit installed `--runtime-id`, so old/new runs use exactly the same
Qwen-Image 2.1 bundle, 1024x1024 quality profile, prompt and seed 42.

| Prompt | Runner | Elapsed | Peak VRAM | Result |
| --- | --- | ---: | ---: | --- |
| Lantern highlight | `740c7ae` | 60.8 s | 19,834 MiB | Valid PNG; no white block |
| Lantern highlight | `95b3090` | 54.6 s | 15,814 MiB | Valid PNG; no white block, visibly darker |
| Transparent emblem | `740c7ae` | 57.6 s | 19,845 MiB | Valid RGBA PNG |
| Transparent emblem | `95b3090` | 54.2 s | 15,787 MiB | Valid RGBA PNG |

For the emblem, 82.87% of old-run pixels and 82.95% of new-run pixels have
alpha at most 16/255; the corner pixels have alpha 3 and 2 respectively.
The image viewer's purple RGB preview is misleading when it does not show
the alpha channel against a checkerboard. These samples show transparency in
both versions, not a new-runtime fix. Results and logs are in the two
`20261020-2101*/2102*` lantern and `20261020-2103*/2104*` emblem directories
under `image-gen-lab/results/`.

The new runtime is promising for speed and VRAM, but its darker highlight
output needs more quality review. Reference editing and the app's automatic
image FIFO/cancel/exact-chat-restore path have **not** been rerun against the
new binary. Keep production on `740c7ae`. After these lab runs the saved
Unsloth Qwen3.8-27B UD-Q4_K_M profile was loaded again at 35,072 context
with vision, FP16 K/V, and self-MTP x2; `/health` and a short live chat
completion passed. This manual restoration does not replace the app swap test.

## Acceptance sequence

1. Validate the manifest, download/verify/extract the new runtime, run the
   image lab unit suite, and verify its executable version.
2. With the chat model safely unloaded or through IB's swap path, generate
   the same Qwen-Image 2.1 seed/prompt on old and new binaries. Include a
   bright highlight, an RGBA request, and a reference edit. Inspect actual
   PNGs and compare runtime, peak VRAM, dimensions, alpha, and failures.
3. Exercise the app's shared image FIFO, cancellation, and exact model
   restoration. Only then update IB's configured image runner.
4. In a separate lab bundle, benchmark FLUX.2 Klein 4B at 1024 px on the
   RTX 3090 for fast drafts. Do not replace the quality default on model-card
   claims alone.

## Voice architecture

IB currently has no integrated microphone or read-aloud flow. Add a small,
local-first pipeline in increments:

The first increment is `voice-lab/`: pinned LFS SHA-256 manifests for the
ggml-org Qwen3-TTS 1.7B Q4_K_M and Qwen3-ASR 1.7B Q8_0 GGUF/projector pairs,
plus CPU-only WAV and transcription probes. Its artifacts are isolated from
IB's model library. Passing those probes is required before wiring a voice
button into the desktop app.

The pinned TTS Base Q4_K_M model and Q8 projector downloaded and passed
SHA-256 verification. A CPU-only smoke run produced a 24 kHz, 3.76-second
WAV for a short English sentence; llama.cpp reported 47 generated frames and
9.02 seconds processing with GPU-layer offload disabled. The pinned ASR Q8
model and projector also passed SHA-256 checks. An isolated repeat then
generated a 2.96-second WAV and ASR returned "Hello from Inference Bridge.
This is a local voice test.", matching the intended phrase. This proves the
local binary/model path and basic English round trip work, not that the voice
sounds good or handles real microphones, noise, accents, or interruptions.
Listening review and those tests remain separate gates.

- Push-to-talk records only after a user action, shows recording/processing
  state, and puts a **reviewable transcript** into the composer. Qwen3-ASR
  1.7B is the quality candidate; 0.6B is the speed candidate. Start with
  one-shot transcription before attempting low-latency streaming.
- Read-aloud is opt-in per message, not automatic. Qwen3-TTS 1.7B
  CustomVoice is the first quality candidate; a 0.6B profile may offer
  faster responses. Use the existing `llama-tts` binary only after local
  output and stop tests; voice cloning needs an explicit user-provided,
  consented reference clip and separate controls.
- Voice jobs must share one scheduler with the chat and image runtimes.
  A 27B model near the RTX 3090's VRAM limit cannot be assumed to coexist
  with ASR or TTS. Preserve typed-but-unsent input; give Stop a real process
  cancellation path; restore the precise chat load profile after a voice job.
- Keep microphone/audio files local by default. Report the actual device,
  model, language, elapsed time, error, and cancellation state without
  storing raw voice data in routine logs.

Acceptance includes English accent/technical-term dictation, silence/noise,
device denial, very short and long speech, repeated start/stop, interruption
while the chat model is generating, and image/voice/chat FIFO ordering. Never
send a voice recording to an external service without explicit opt-in.

Sources: https://huggingface.co/Qwen/Qwen3-ASR-1.7B,
https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice,
https://github.com/ggml-org/llama.cpp/blob/master/tools/tts/README.md,
https://huggingface.co/black-forest-labs/FLUX.2-klein-4B.

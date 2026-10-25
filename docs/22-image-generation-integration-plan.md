# Image Generation Integration Plan

## Current production default (24 September 2026)

InferenceBridge now targets Qwen-Image 2.1 through the current
`stable-diffusion.cpp` runtime. The RTX 3090-balanced bundle is:

- Unsloth Dynamic 2.0 `qwen-image-2.1-Q4_K_M.gguf` denoiser;
- `Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf` text encoder;
- `qwen_image_2.1_vae_bf16.safetensors` (the older Qwen Image VAE is not compatible);
- `mmproj-F16.gguf` for reference-image editing.

The normal quality profile follows the published local recommendation:
1024x1024, 20 steps, CFG 6, Euler sampling, automatic resolution-dependent
flow scheduling, and diffusion Flash Attention. Maximum quality is an explicit
2048x2048 / 40-step choice. Qwen-Image 2.1 reference editing uses `-r` plus
`--llm_vision`; the older generic `--init-img` path is retained only for legacy
bundles. The application auto-adopts this complete lab bundle when the previous
configured image stack is missing, while preserving any valid custom setup.

The sections below retain the original Qwen-Image-2512 measurements as
historical acceptance evidence rather than current defaults.

## Decision

Image generation is a worthwhile InferenceBridge capability when it is a native, code-owned tool rather than a prompt that lets every chat model pretend it can draw.

The separate `image-gen-lab` proved the proposed local stack on the target RTX 3090:

| Profile tested | Result | Wall time | Peak VRAM | Peak temperature |
| --- | --- | ---: | ---: | ---: |
| Qwen-Image-2512 Q6, 1024x1024, 50 steps | Recommended quality default | about 190-194 s | about 19.4 GB | 81-84 C |
| Qwen-Image-2512 Q6, 1328x1328, 50 steps | Optional maximum quality | about 347 s | about 20.1 GB | 87 C |

All eight real lab generations completed. Repeated generation with the same seed was deterministic. The tested image set included a surfing cat, exact text on a cafe sign, and hands shaping pottery; visual inspection found all three coherent. See [`image-gen-lab/reports/ASSESSMENT.md`](../image-gen-lab/reports/ASSESSMENT.md) for the full evidence.

That Q6/50-step conclusion was the historical Qwen-Image-2512 default. The
current production choice is the Qwen-Image 2.1 Q4_K_M bundle documented above:
1024x1024, 20 steps, CFG 6, Euler, and automatic flow scheduling. The legacy
measurements remain useful recovery evidence but no longer define new jobs.

## Integrated test evidence

The release desktop build was tested through the InferenceBridge chat UI on 23 July 2026:

- A cold Qwen-Image-2512 Q6 generation at 1024x1024 and 50 steps completed in about 3.5 minutes.
- The generated PNG was 2.3 MB and passed both PNG validation and visual inspection.
- The live run peaked at about 19.5 GB VRAM and 81 C.
- The result persisted as a session attachment and reloaded in chat with Save copy and Show in folder actions.
- A second cold run displayed the loading stage, percentage, elapsed time, ETA placeholder, and Cancel action.
- Cancelling that run stopped the native process, returned VRAM to the idle state, and left no partial PNG.

The cancellation result verifies the no-chat-model Phase 1 path. It does not certify automatic restoration because the chat runtime was intentionally unloaded and the production swap gate remained off.

The automatic restoration suite was then completed on 23 July 2026 with
`Qwen3.6-27B-Fable-Fus-711-UnHeretic-NM-DAU-NEO-MAX-NEO-Q4_K_M.gguf` at a
32,768-token context:

- cancellation, 30-second timeout, native crash, simulated CUDA OOM, and corrupt-PNG output all failed or cancelled safely;
- every failure restored the exact model, context, template, vision projector, reasoning mode, cache settings, and runtime arguments;
- ten consecutive successful image/chat swap cycles restored the same snapshot;
- all 15 checks passed in 252 seconds;
- no `llama-server`, image runner, active generation, or GPU reservation was left behind by the suite;
- the host gate was enabled only after the final check passed.

A subsequent natural-language chat request completed the full production path:

- Qwen selected IB's code-owned `generate_image` tool and refined the user's lighthouse prompt;
- IB unloaded Qwen, generated with Qwen-Image-2512 Q6 at 1024x1024, 50 steps, CFG 2.5, and Euler sampling, then restored Qwen at the same 32K context;
- the render completed in 216.57 seconds, produced a valid 2,140,269-byte PNG, and was persisted as a session image with seed `2052725948`;
- the generated image and tool result were displayed in chat, the chat runtime was healthy afterward, and no image process remained.

The full per-scenario timings and real-render provenance are recorded in
[`image-gen-lab/reports/IB_SWAP_CERTIFICATION_2026-07-23.md`](../image-gen-lab/reports/IB_SWAP_CERTIFICATION_2026-07-23.md).

## Capability boundary

Image generation is an InferenceBridge tool, not an ability inherited by whichever language model is loaded.

- The image runtime owns the Qwen-Image transformer, Qwen2.5-VL text encoder, and VAE as one validated bundle.
- A chat model may request the tool only through the code-owned router and typed executor.
- Capability truth becomes `true` for ordinary desktop chat only when the image bundle validates and the host-specific automatic-swap certification gate is enabled.
- Prompts do not advertise DALL-E, image generation, or tools IB cannot execute.
- The image runner receives an allowlist of typed arguments. Arbitrary command-line arguments are not accepted.

## Runtime state machine

```mermaid
stateDiagram-v2
    [*] --> Disabled
    Disabled --> Ready: enabled and bundle validates
    Ready --> UnloadingChat: direct job with certified swap
    Ready --> LoadingImage: no chat model loaded
    UnloadingChat --> LoadingImage: chat runtime stopped
    LoadingImage --> Generating: first measured step
    Generating --> Saving: native process succeeds
    Saving --> RestoringChat: PNG validates
    LoadingImage --> RestoringChat: cancelled, timeout, crash, or OOM
    Generating --> RestoringChat: cancelled, timeout, crash, or OOM
    RestoringChat --> Completed: image and chat restore succeed
    RestoringChat --> Failed: chat restore fails
    Saving --> Failed: missing or invalid PNG
    Completed --> Ready
    Failed --> Ready
```

Image work shares the existing global model lifecycle lock. This prevents a chat model load, API request, settings change, or swap from racing a large image-model allocation.

## User-visible progress

The chat progress card is driven by native runner output:

- stage: unloading chat, loading image runtime, generating, saving, restoring chat, completed, cancelled, or failed;
- current step and total steps;
- measured percentage;
- elapsed time;
- estimated remaining time once a real seconds-per-step sample exists;
- cancellation;
- final output path or actionable failure text.

The UI advances its elapsed clock locally between native events, but it does not invent generation steps. Loading displays "estimating" until the runner provides enough data. Stream updates do not force the conversation back to the bottom after the user scrolls upward.

Cancellation kills and waits for the child process, drains its output pipes, and removes a partial PNG. Output is accepted only when the complete PNG chunk structure, chunk integrity checks, terminal IEND chunk, and configured dimensions all validate.

## Size and quality controls

The direct image action exposes:

- the measured 1024x1024 square default;
- official Qwen aspect presets for 1:1, 16:9, 9:16, 4:3, 3:4, 3:2, and 2:3;
- 8, 20, 30, 40, 50, or 60 steps;
- random or fixed seed;
- advanced CFG scale, sampler, and negative-prompt controls.

The current default is Qwen-Image 2.1 Q4_K_M at 1024x1024, 20 steps, CFG 6,
Euler sampling, and automatic resolution-dependent flow scheduling. The legacy
Qwen-Image-2512 profiles remain available only when a user deliberately selects
that older bundle.

## Thermal policy

- Warn at 85 C by default.
- Do not begin another unattended queued job until the GPU has cooled below 70 C.
- Keep 1328x1328 maximum quality opt-in.
- Do not change GPU fan, voltage, or power settings from IB.
- IB samples `nvidia-smi` before a render. A first job waits only at the warning
  threshold; consecutive jobs in the same queue worker wait until the configured
  cooldown threshold. The `cooling_down` stage, live temperature, and elapsed
  time are visible and cancellable. Broader temperature/VRAM history remains a
  later telemetry phase.

## Delivery phases

### Phase 1 - safe native foundation

- [x] Typed image bundle and quality-profile configuration.
- [x] Bundle, runner, prompt, profile, and output validation.
- [x] Exact native argument preview.
- [x] Single-job lock and shared model lifecycle lock.
- [x] Direct process launch without a shell.
- [x] Cancellation, timeout, output validation, and partial-file cleanup.
- [x] Parsed step progress, elapsed time, and ETA events.
- [x] In-chat progress card.
- [x] Settings UI for runner, bundle files, output, and default profile.
- [x] One-click detection of the tested `image-gen-lab` installation.
- [x] Direct image action with size/aspect, steps, seed, CFG, sampler, and negative prompt controls.
- [x] Qwen-Image 2.1 Q4_K_M at 1024x1024, 20 steps, and CFG 6 selected as the
  production quality default.

Direct generation is available when no chat model is loaded. The chat composer remains available in that state so the user can generate without loading a language model.
In that mode, the primary composer button and Enter key immediately generate with the Qwen-Image 2.1 Q4_K_M 1024x1024 / 20-step quality defaults; the separate image-options button remains available for custom sizes, steps, seeds, samplers, CFG, and negative prompts.

### Phase 2 - exact swap and recovery

- [x] Save an exact last-known-good runtime snapshot, not just a model filename.
- [x] Share the model lifecycle lock and reserve the GPU against new chat/API work.
- [x] Stop the chat runtime before starting the image child process.
- [x] Restore the same context, template, reasoning, sampler, projector, MTP, and extra runtime arguments.
- [x] Route success, cancellation, timeout, native crash, invalid output, and OOM-style process failure through restoration.
- [x] Surface "restoring chat" as a distinct progress stage.
- [x] Run and record cancellation, timeout, crash, OOM, and invalid-output recovery tests.
- [x] Pass and record ten consecutive image/chat swap cycles without a ghost process or lost chat configuration.

The production safety gate `automatic_model_swap_enabled` defaults to `false` on an uncertified host. The Settings recovery suite and CLI harness enable it only after every recovery check passes. This host is certified and enabled.

### Phase 3 - chat tool and attachments

- [x] Add an explicit image-generation tool schema to the code-owned router.
- [x] Permit the image tool only when the validated runtime and certified swap policy allow it; unrelated tool names remain rejected.
- [x] Store direct generated images as session attachments with prompt, seed, profile, and bundle provenance.
- [x] Render generated images in the conversation with save and reveal-in-folder actions.
- [x] Present generated images as result cards with model/quantization, dimensions/aspect, steps, CFG, sampler, seed, render time, file size, completion time, and expandable prompt provenance.
- [x] Add reuse-seed and random-seed variation actions to completed image cards.
- [x] Store a concise structured tool result after the original model is restored.
- [x] Feed completed image-tool results into a bounded final assistant response after restoration. When a queued image owns the GPU next, keep the attachment and use an honest fallback instead of racing the queue.
- [x] Add a direct UI action so image generation does not depend on a model making a tool call.

Any competent chat model with a compatible tool-call format can now use IB to make images through the validated tool. The chat model plans and describes; Qwen-Image renders.

### Phase 4 - API and queue

The API, shared queue, cross-client visibility, and Mauler integration are
specified separately in
[23-image-generation-api-queue-plan.md](23-image-generation-api-queue-plan.md).

- [x] Add `POST /v1/images/generations`.
- [x] Add capability, list, status, cancellation, content, and SSE endpoints.
- [x] Support one active GPU job and a bounded, visible FIFO queue.
- [x] Show identical queue positions and progress in IB chat and API clients.
- [x] Apply the thermal cooldown gate between unattended jobs.
- [x] Keep image capability metadata separate from chat-model metadata.
- [x] Add the dedicated desktop Image Jobs/history view.
- [x] Finish Mauler's client-side integration.
- [x] Finish the remaining native-process fault matrix and ten-cycle swap soak
  through the production lifecycle. The fault runner is deterministic rather
  than a live GPU allocation; see
  [30-qwen-image-21-phase5-certification.md](30-qwen-image-21-phase5-certification.md).

## Acceptance tests

- Missing, relative, or wrong-type component paths fail before process launch.
- Prompts containing quotes or command syntax remain one process argument.
- Concurrent image requests do not overlap.
- Chat load/swap cannot race an image job.
- Cancellation returns promptly and leaves no partial PNG or child process.
- Timeout and native crash leave the runtime able to start another job.
- A successful job returns the correct PNG dimensions, seed, profile, and path.
- Progress is monotonic and duplicate native step lines do not create duplicate updates.
- ETA appears only after measured step timing exists.
- Scrolling upward during progress is not overridden.
- Phase 2 passes recovery after success, cancellation, timeout, invalid output, and OOM.

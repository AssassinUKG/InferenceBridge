# InferenceBridge

[![CI](https://github.com/AssassinUKG/InferenceBridge/actions/workflows/ci.yml/badge.svg)](https://github.com/AssassinUKG/InferenceBridge/actions/workflows/ci.yml)

InferenceBridge is a local AI workspace for running GGUF models on your own
hardware. It combines a polished desktop chat, a managed
[llama.cpp](https://github.com/ggml-org/llama.cpp) runtime, model and download
management, permission-controlled agent tools, image generation, benchmarks,
and a shared OpenAI-compatible API in one application.

The Tauri (Rust) backend and React interface use the same live runtime state.
Models loaded from the desktop are immediately available to API clients, while
headless clients can keep the same IB instance running in the Windows
notification area and reopen its interface whenever it is needed.

## Screenshots

### Chat workspace

![InferenceBridge chat workspace with a loaded local model](docs/screenshots/chat.png)

| Model library and live model intelligence | Runtime, context, KV cache and MTP health |
| :---: | :---: |
| ![InferenceBridge model library](docs/screenshots/models.png) | ![InferenceBridge runtime health dashboard](docs/screenshots/context.png) |

| Permission-controlled chat tools | Repeatable model and agent benchmarks |
| :---: | :---: |
| ![InferenceBridge chat tool permissions](docs/screenshots/tools.png) | ![InferenceBridge benchmark workspace](docs/screenshots/benchmarks.png) |

| Shared image-generation queue | OpenAI-compatible API workspace |
| :---: | :---: |
| ![InferenceBridge Image Jobs workspace](docs/screenshots/image-jobs.png) | ![InferenceBridge API workspace](docs/screenshots/api.png) |

## Download

Pre-built installers are available on the
[Releases](https://github.com/AssassinUKG/InferenceBridge/releases) page.

| Platform | Status |
| --- | --- |
| Windows (x64) | NSIS installer and MSI |
| macOS (Apple Silicon) | DMG |
| Linux (Ubuntu/Debian x64) | DEB and AppImage |

You do not need Rust, Node.js, or llama.cpp preinstalled. InferenceBridge can download and manage `llama-server` from inside the app.

## Features

### Models and runtime

- Discover local `.gguf` files automatically or add model folders explicitly.
- Browse and download GGUF models from Hugging Face with restart-safe,
  resumable transfers and a persistent Download Manager.
- Filter models by reasoning, tool, vision, and loaded capabilities; compare GPU
  fit, quantization quality, recommended context, architecture, sidecars, and
  live runtime state before switching.
- Download and update managed CUDA or CPU `llama-server` builds, with a visible
  update indicator when a newer stable llama.cpp build is available. New builds
  can first be staged in an isolated candidate slot without stopping or
  replacing the active and rollback runtimes.
- Match vision projectors and native/external MTP companions to the correct
  model family instead of attaching an incompatible sidecar.
- Detect embedded MTP prediction heads from GGUF tensors, including renamed
  derivatives, and emit current llama.cpp `--spec-draft-*` controls with a
  probed fallback for older custom runtimes.
- Update chat templates, tokenizer/config metadata, processors, projectors, and
  model weights independently. Revision-pinned verification, previews, and
  rollback copies prevent silent model changes.
- Turn the cached Hugging Face sidecars into useful local model intelligence:
  model details show upstream/base identity, architecture, context hints,
  Transformers version, generation defaults, and the exact cached revision.
  GGUF metadata and explicit IB settings remain authoritative.

### Chat and agent tools

- Stream local chat with durable conversation history, Markdown, code,
  mathematics, diagrams, image paste, and per-request generation controls.
- Choose **Off**, **Read-only**, **Developer**, or **Custom** tools directly in
  the composer. Tools stay unavailable until an approved project folder is set.
- Read, list, search, and inspect local files; validate JSON/OpenAPI and local
  schemas; inspect Git status, staged/unstaged diffs, history, and commits;
  fetch a bounded public URL; write files; or run a command under the selected
  policy.
- Keep filesystem access inside approved folders by default, block known secret
  and credential paths, and require approval for network, write, and terminal
  calls. A clearly warned full-access override is available for trusted local
  sessions and remains off by default.
- Follow the complete tool loop: model request, visible approval/status card,
  local execution, result returned to the model, and a final answer. Calls are
  serial and bounded for reliable Qwen-family agent use.
- Route only the prompt-relevant subset of enabled tools by default, reducing
  schema noise without granting any additional permission.
- Pick the current project folder with the Windows folder browser and see the
  active path in the chat composer.
- Keep the app-wide policy or switch one chat to its own independent boundary,
  then search every recorded call, result, status, chat, and request ID in the
  Tool Audit workspace.

### Runtime insight, images, and APIs

- See sampler health, reasoning continuity, live context pressure, KV-cache
  precision, MTP status, GPU memory, token counts, and measured tokens/second
  in the Context workspace.
- Apply the tested official model profile or launch a benchmark directly from
  runtime health. The benchmark matrix covers speed, prompt evaluation,
  context recall, reasoning, coding, tool behavior, samplers, context sizes,
  and MTP depth.
- Use compatible vision models by pasting or attaching images after IB verifies
  that the correct projector is active.
- Generate images through the chat tool or API with reference images, measured
  progress, cancellation, chat restoration, and one shared FIFO Image Jobs
  queue for IB, HelixClaw, Mauler, and other clients.
- Serve OpenAI-compatible Chat Completions, Responses, Completions, Embeddings,
  and Images APIs plus an Anthropic Messages-compatible endpoint from the same
  loaded model.
- Run durable background Responses; ingest/search persistent project knowledge
  with lexical fallback and an optional isolated embedding/reranking lane;
  select Qwen3.8-first JIT model lanes; and export Prometheus metrics for
  Grafana or an OpenTelemetry Collector.
- Persist llama.cpp prompt/KV slots and register opt-in GGUF LoRA adapters from
  first-class Settings controls.
- Keep project RAG off the chat GPU with the certified CPU-first Qwen3
  Embedding 0.6B Q8_0 and optional classifier-head Qwen3 Reranker 4B Q4_K_M;
  IB validates relevance separation before accepting a reranker conversion.
- Import UTF-8 text, Markdown and code documents from Chat's Project knowledge
  control, opt individual chats into retrieval, and inspect numbered source
  excerpts beside the response. PDF and Word extraction are not yet built in.
- Inspect API routes, launch arguments, logs, raw prompts, parse traces, and
  runtime diagnostics from the built-in developer workspace.
- Protect the public endpoint with an optional API key.
- Keep GUI and headless service modes visible through the Windows notification
  area. Starting IB again reopens the existing instance instead of competing
  for its API port.

## Quick Start

1. Download and install the latest release from
   [Releases](https://github.com/AssassinUKG/InferenceBridge/releases).
2. Open the app and go to `Settings > llama-server`.
3. Download the managed `llama-server` build for your machine.
4. Add or scan model directories, or download a model from **Model Hub**.
5. Load a model from the Models tab.
6. Chat in the app or point external tools at `http://127.0.0.1:8800/v1`.

If you already have GGUF files on disk, add their folder under `Settings > Model Directories`.

### Recommended Qwen3.8 27B profile

For a 24 GB GPU such as an RTX 3090, IB recommends the Q4_K_M balance of model
quality and GPU fit. Fresh Qwen3.8 27B launches use the validated **Agent
Stability** profile: approximately 35K context, one serial slot, full CUDA
offload, Flash Attention, unified FP16 K/V cache, and native self-MTP x2 when
the GGUF advertises verified prediction heads. The matching BF16 vision
projector is attached when available.

On a 24 GB card, optional Q5_K_M/Q5_K_P Qwen3.8 27B files use a 16K quality
lane with F16 K/V, while IQ4_XS files use a 65K long-context lane with Q8 K/V.
The aligned UD-Q4_K_M model remains the normal 35K/F16 default; unrestricted
variants are explicit alternatives. These are model-aware defaults, not fixed
limits. Open **Reload options** to
change context, KV precision, reasoning depth, vision, or MTP, and use
**Official settings** in the Context workspace to return to the tested profile.
Explicit API values and remembered per-model settings take precedence.

### Windows tray and headless mode

On Windows, `inference-bridge serve` runs as one hidden, tray-capable IB
instance. The **IB** icon confirms that the API is still running. Left-click it
to open the full interface; right-click it for status and **Exit
InferenceBridge**. Closing the window hides it back to the notification area.
Launching InferenceBridge again focuses this same API/model instance, so a
HelixClaw-started service does not create a second process or port conflict.

### Restart-safe model downloads

InferenceBridge saves model download jobs and writes incoming data to `.part` files. Closing and reopening the app automatically resumes transfers that were active. Downloads you explicitly paused remain paused until you choose **Resume** in Download Manager; cancelling or discarding a transfer removes its partial file and prevents it from returning.

If Windows temporarily blocks deletion, the job is shown as **Cleanup pending** with **Retry discard** and remains non-resumable. Cleanup is retried automatically on the next app start, so an explicit cancellation can never turn back into a download.

The partial file length on disk is treated as the source of truth, so restored progress reflects bytes that were actually written. If a partial file predates this job registry, reselecting the exact repository file once supplies its missing source URL and resumes it instead of discarding the existing bytes.

### Revision-aware model and companion updates

For a local model linked to a Hugging Face repository, the Models page separately checks small inference companion files and large model files. Choose **Check HF files** to review and atomically apply template/config/processor changes. Choose **Check model files** to verify the installed GGUF, matching vision projector, and any configured external MTP/draft GGUF; IB shows the exact files, revision, and total size before asking whether to download.

InferenceBridge follows a quantized repository's declared upstream base model when available and records the exact source repository and commit. The small-file snapshot covers Jinja/JSON chat templates plus tokenizer, generation, processor, preprocessor, video-preprocessor, special-token, and architecture configs; every file is capped at 2 MiB and stale files removed upstream are retired locally. Each applied companion update keeps the previous snapshot available through **Restore previous**.

After an update, IB rescans the library and immediately enriches the model
inspector from the approved local snapshot. Headless maintenance can perform
the same bounded operation without downloading weights:

```powershell
inference-bridge sync-hf-sidecars --model "Qwen3.8-27B-Q4_K_M.gguf"
```

Add `--check-only` to compare revisions without applying files, and repeat
`--model` to target more than one installed model. If a repository advertises
an upstream source whose raw sidecars are unavailable, IB falls back to the
linked quant/fine-tune repository instead of failing the whole update. The
same cached profile fields are returned by `/v1/models` and model-detail API
responses for agent clients.

Weights and projectors never change silently. A confirmed model-bundle update is pinned to one commit, streams to a partial file, verifies the Hugging Face LFS SHA-256 identity, and switches only after verification. Replaced files keep a `.ib-previous` copy beside the model.

## OpenAI-Compatible API

Base URL:

```text
http://127.0.0.1:8800/v1
```

If you set an API key in Settings, pass it as a Bearer token. Anthropic-compatible clients may also pass the same key with `x-api-key`. If no API key is configured, the local endpoint is open.

### Core Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/v1/health` | Health check |
| `GET` | `/v1/models` | List discovered models |
| `GET` | `/v1/models/{name}` | Get details for one model |
| `POST` | `/v1/models/load` | Begin loading a model |
| `POST` | `/v1/models/unload` | Unload the active model |
| `POST` | `/v1/models/stats` | Get status or load progress for a model |
| `POST` | `/v1/chat/completions` | OpenAI-style chat completions |
| `POST` | `/v1/completions` | Text completions |
| `POST` | `/v1/responses` | OpenAI Responses-style completions |
| `GET` | `/v1/responses/{id}` | Poll a durable response created with `background: true` |
| `DELETE` | `/v1/responses/{id}` | Cancel a running durable response |
| `POST` | `/v1/embeddings` | OpenAI-style embeddings, proxied to the loaded llama-server |
| `POST` | `/v1/messages` | Anthropic Messages-compatible chat |
| `POST` | `/v1/inference/cancel` | Cancel every active inference request |
| `POST` | `/v1/inference/cancel/{request_id}` | Cancel one active inference request without interrupting others |
| `GET` | `/v1/images/capabilities` | Discover the configured image engine, presets, and current availability |
| `POST` | `/v1/images/generations` | Generate immediately or enqueue with `Prefer: respond-async` |
| `GET` | `/v1/images/generations` | List the active, FIFO queued, and recent image jobs |
| `GET` | `/v1/images/generations/{id}` | Read image progress, ETA, result, and chat-restore state |
| `DELETE` | `/v1/images/generations/{id}` | Cancel a queued or running image job |
| `GET` | `/v1/images/events` | Stream shared image queue/job updates over SSE |
| `POST` | `/v1/reliability/agent-action/validate` | Clean, repair, and validate strict agent action JSON |
| `GET` | `/v1/context/status` | Context and KV-cache status |
| `GET` | `/v1/router/status` | Resolve Qwen3.8-first `ib:*` managed model lanes |
| `GET/POST` | `/v1/knowledge/documents` | List or ingest persistent project knowledge |
| `DELETE` | `/v1/knowledge/documents/{id}` | Remove one project-knowledge document |
| `POST` | `/v1/knowledge/search` | Search bounded local chunks; reports lexical, hybrid, reranked, or fallback mode |
| `GET` | `/v1/knowledge/runtime` | Inspect the isolated embedding/reranking lane |
| `POST` | `/v1/knowledge/runtime/benchmark` | Run the configured embedding acceptance benchmark |
| `POST` | `/v1/knowledge/runtime/stop` | Stop auxiliary knowledge processes without unloading chat |
| `GET` | `/v1/metrics/prometheus` | Prometheus/OpenTelemetry-collector metrics |
| `GET` | `/v1/runtime/doctor` | Local provider preflight diagnostics |
| `GET` | `/v1/sessions` | List saved chat sessions |
| `POST` | `/v1/sessions` | Create a chat session |
| `DELETE` | `/v1/sessions/{id}` | Delete a chat session |
| `GET` | `/v1/sessions/{id}/messages` | Get session messages |

For a queue-visible image job:

```bash
curl -X POST "http://127.0.0.1:8800/v1/images/generations" \
  -H "Content-Type: application/json" \
  -H "Prefer: respond-async" \
  -H "Idempotency-Key: project-card-001" \
  -d "{\"prompt\":\"A polished architecture illustration of a local AI runtime\",\"size\":\"1024x1024\",\"quality\":\"quality\",\"metadata\":{\"client\":\"mauler\",\"correlation_id\":\"project:card:001\"}}"
```

The response includes the job ID, queue position, progress/status URL, SSE
events URL, and cancellation URL. Reference images can be supplied as
`reference_image` with a data URL/base64 payload or a public HTTP(S) URL.

### OpenAI Provider Mode

InferenceBridge can also act as the stable front door for the official OpenAI API. In Settings, enable `OpenAI`, set the active provider to `OpenAI`, and provide an API key or set `OPENAI_API_KEY` before starting IB. Requests to `/v1/chat/completions`, `/v1/responses`, `/v1/embeddings`, and `/v1/models` are then proxied to `https://api.openai.com/v1`.

### Example: List Models

```bash
curl "http://127.0.0.1:8800/v1/models"
```

### Example: Load a Model

```bash
curl -X POST "http://127.0.0.1:8800/v1/models/load" \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"Qwen3.8-27B-UD-Q4_K_M.gguf\"}"
```

### Example: Poll Model Status

```bash
curl -X POST "http://127.0.0.1:8800/v1/models/stats" \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"Qwen3.8-27B-UD-Q4_K_M.gguf\"}"
```

### Example: Chat Completion

```bash
curl "http://127.0.0.1:8800/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer your-key-here" \
  -d '{
    "model": "Qwen3.8-27B-UD-Q4_K_M.gguf",
    "messages": [{"role": "user", "content": "Hello"}],
    "stream": false
  }'
```

`/v1/chat/completions` and `/v1/completions` accept OpenAI `response_format` values. `{"type":"json_object"}` maps to a permissive object schema, and `{"type":"json_schema","json_schema":{"schema":...}}` is passed to llama-server constrained decoding.

### Example: Embeddings

```bash
curl "http://127.0.0.1:8800/v1/embeddings" \
  -H "Content-Type: application/json" \
  -d '{"model":"local-embedding-model","input":"hello"}'
```

Embeddings require the currently loaded llama-server model to support embeddings. For best results, load an embedding GGUF such as `nomic-embed-text` or `bge`.

### Example: Anthropic Messages

```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:8800/v1"
export ANTHROPIC_API_KEY="your-key-here"
```

InferenceBridge accepts Anthropic `POST /v1/messages` requests, including `x-api-key` auth, `system`, `tools`, `tool_result`, and streaming SSE framing.

### Example: Validate Agent Action Output

```bash
curl "http://127.0.0.1:8800/v1/reliability/agent-action/validate" \
  -H "Content-Type: application/json" \
  -d '{
    "think_tag_style": "qwen",
    "text": "{\"step_id\":\"b5c4e48a-6b91-4b96-b7d3-7e410c2e4201\",\"role\":\"worker\",\"goal\":\"inspect file\",\"action\":\"read_file\",\"arguments\":{\"path\":\"src/main.rs\"},\"expected_outcome\":\"file content is returned\",\"success_check\":\"content length is greater than zero\",\"confidence\":0.91,\"next_step\":\"continue\"}"
  }'
```

## Developer API Workspace

The **API** workspace includes:

- API serve controls
- a built-in API editor
- recent request history
- logs
- raw prompt and parse trace views

See [docs/04-debug-api-workspace.md](docs/04-debug-api-workspace.md) for example flows and cURL snippets.

For Tess-4-27B/Qwen3.6, including the approved 32K RTX 3090 profile,
thinking/tool presets, vision projector, and MTP requirements, see
[docs/20-tess-4-27b-runtime-guide.md](docs/20-tess-4-27b-runtime-guide.md).

The current image default is Qwen-Image 2.1 Dynamic 2.0: a Q4_K_M denoiser,
Qwen3-VL-8B UD-Q4_K_XL encoder, BF16 2.1 VAE, and F16 vision projector for
reference editing. IB uses 1024x1024, 20 steps, CFG 6, Euler, and diffusion
Flash Attention for its normal quality profile. The historical Qwen-Image-2512
measurements, native runtime design, progress contract, and staged chat
swap/restore plan are in
[docs/22-image-generation-integration-plan.md](docs/22-image-generation-integration-plan.md).
The OpenAI-compatible image API, shared visible job queue, live updates, and
the remaining Mauler client integration/certification work are tracked in
[docs/23-image-generation-api-queue-plan.md](docs/23-image-generation-api-queue-plan.md).

## Configuration

InferenceBridge stores configuration in:

| OS | Path |
| --- | --- |
| Windows | `%LOCALAPPDATA%\InferenceBridge\inference-bridge.toml` |
| macOS | `~/Library/Application Support/InferenceBridge/inference-bridge.toml` |
| Linux | `~/.local/share/InferenceBridge/inference-bridge.toml` |

Copy [inference-bridge.example.toml](inference-bridge.example.toml) for a complete secret-free template.
Repository and working-directory TOML files are not auto-discovered. The app-support file above is
authoritative; CLI/development runs can explicitly opt into another fallback with
`INFERENCE_BRIDGE_CONFIG` without allowing a checkout file to silently replace desktop settings.

Minimal example:

```toml
[server]
host = "127.0.0.1"
port = 8800
api_key = ""
autostart = true
api_model_autoload_enabled = false

[models]
scan_dirs = [
  "C:\\Users\\You\\models",
]

[process]
gpu_layers = -1
threads = 0
```

## Building From Source

Requirements:

- Rust 1.99.1 (pinned by `rust-toolchain.toml`)
- Node.js 24+
- platform build tools for Tauri

InferenceBridge intentionally has no STT/TTS/audio runtime dependency. Voice features live in
client apps such as TheMauler/HelixClaw; do not install Kokoro, Piper, or ffmpeg here unless another
local workflow needs them.

```bash
git clone https://github.com/AssassinUKG/InferenceBridge
cd InferenceBridge
npm ci
npm test
npm run tauri build
```

Release bundles are written to `src-tauri/target/release/bundle/`.

For development:

```bash
npm run tauri dev
```

On Windows, you can also use the PowerShell helper:

```powershell
.\build.ps1 -Mode Dev
.\build.ps1 -Mode Check
.\build.ps1 -Mode Release
```

If dependencies are already installed, add `-SkipInstall`.
Use `-CleanInstall` only when no dev server is running, because it uses `npm ci` and replaces `node_modules`.

## GitHub Actions

This repo uses three GitHub Actions workflows:

- `CI`
  runs quick validation on pushes and pull requests
  includes `npm run build` and `cargo check`
- `Build`
  builds desktop artifacts on pushes and by manual trigger from the Actions tab
  uploads build artifacts to the workflow run
- `Release`
  creates a draft GitHub Release when you push a version tag like `v0.1.0`

### Trigger a normal build

Push your branch:

```bash
git push origin master
```

Or open the `Actions` tab on GitHub and run the `Build` workflow manually.

### Trigger a release build

```bash
git tag v0.1.0
git push origin v0.1.0
```

That will run the `Release` workflow and create a draft release with platform installers.

## Project Docs

- [docs/01-migration-design-note.md](docs/01-migration-design-note.md)
- [docs/02-architecture.md](docs/02-architecture.md)
- [docs/03-implementation-plan.md](docs/03-implementation-plan.md)
- [docs/04-debug-api-workspace.md](docs/04-debug-api-workspace.md)
- [docs/05-inference-runtime-roadmap.md](docs/05-inference-runtime-roadmap.md)
- [docs/08-local-provider-runtime-improvement-plan.md](docs/08-local-provider-runtime-improvement-plan.md)
- [docs/09-agent-reliability-tracker.md](docs/09-agent-reliability-tracker.md)
- [docs/11-benchmark-section-plan.md](docs/11-benchmark-section-plan.md) — canonical benchmark scope and status
- [docs/15-next-work-checklist.md](docs/15-next-work-checklist.md) — current cross-feature work tracker
- [docs/20-tess-4-27b-runtime-guide.md](docs/20-tess-4-27b-runtime-guide.md)
- [docs/21-chaty-to-inferencebridge-integration-plan.md](docs/21-chaty-to-inferencebridge-integration-plan.md) — adopted Chaty UI scope and exclusions
- [docs/22-image-generation-integration-plan.md](docs/22-image-generation-integration-plan.md)
- [docs/23-image-generation-api-queue-plan.md](docs/23-image-generation-api-queue-plan.md)
- [docs/24-qwen38-default-validation.md](docs/24-qwen38-default-validation.md) — validated Qwen3.8 27B defaults, MTP and RTX 3090 measurements
- [docs/25-permission-controlled-tool-layer-plan.md](docs/25-permission-controlled-tool-layer-plan.md) — shipped desktop tools, safety contract and MCP roadmap
- [docs/28-tool-runtime-certification.md](docs/28-tool-runtime-certification.md) — adversarial context, lifecycle, Flash-Next fit, web-search and MCP certification evidence

Superseded plans remain in `docs/` as clearly labelled historical context; they
are not active implementation checklists.

## License

MIT. See [LICENSE](LICENSE).

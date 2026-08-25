# InferenceBridge

InferenceBridge is a local LLM desktop app for running GGUF models on your own hardware with a shared OpenAI-compatible API and a clean desktop UI.

Built with Tauri (Rust) and React, it wraps `llama-server` from [llama.cpp](https://github.com/ggerganov/llama.cpp) and manages model discovery, downloads, loading, streaming chat, session history, and API serving in one app.

## Screenshots

<!-- Chat interface with streaming response -->
<div style="display: flex; gap: 20px; margin-bottom: 20px;">
  <figure style="flex: 1; text-align: center;">
    <figcaption>Chat window</figcaption>
    <img src="docs/screenshots/chat.png" style="width: 100%;">
  </figure>

  <figure style="flex: 1; text-align: center;">
    <figcaption>Browse HF window</figcaption>
    <img src="docs/screenshots/browse.png" style="width: 100%;">
  </figure>
</div>

<div style="display: flex; gap: 20px;">
  <figure style="flex: 1; text-align: center;">
    <figcaption>Models window</figcaption>
    <img src="docs/screenshots/models.png" style="width: 100%;">
  </figure>

  <figure style="flex: 1; text-align: center;">
    <figcaption>API window</figcaption>
    <img src="docs/screenshots/api.png" style="width: 100%;">
  </figure>
</div>

## Download

Pre-built installers are available on the [Releases](../../releases) page.

| Platform | Status |
| --- | --- |
| Windows (x64) | NSIS installer and MSI |
| macOS (Apple Silicon) | DMG |
| Linux (Ubuntu/Debian x64) | DEB and AppImage |

You do not need Rust, Node.js, or llama.cpp preinstalled. InferenceBridge can download and manage `llama-server` from inside the app.

## Features

- Browse and download GGUF models from Hugging Face, with restart-safe resumable transfers
- Update chat templates and tokenizer/config metadata independently of model weights, with revision checks and rollback
- Auto-detect local model directories and scan for `.gguf` files
- Load and unload models from the GUI or API
- Shared desktop UI and OpenAI-compatible API on the same local app state
- Windows notification-area icon for GUI and headless service mode; launching
  IB again opens the already-running instance instead of competing for its port
- Streaming chat, session history, and context monitoring
- Vision image paste support for compatible models
- Validated Qwen-Image generation with reference images, measured progress, a dedicated Image Jobs workspace, and an OpenAI-style shared queue/API
- Interactive in-app API editor and logs workspace
- Optional API key protection for the public endpoint

## Quick Start

1. Download and install the latest release from [Releases](../../releases).
2. Open the app and go to `Settings > llama-server`.
3. Download the managed `llama-server` build for your machine.
4. Add or scan model directories, or download a model from the Browse tab.
5. Load a model from the Models tab.
6. Chat in the app or point external tools at `http://127.0.0.1:8800/v1`.

If you already have GGUF files on disk, add their folder under `Settings > Model Directories`.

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
| `POST` | `/v1/embeddings` | OpenAI-style embeddings, proxied to the loaded llama-server |
| `POST` | `/v1/messages` | Anthropic Messages-compatible chat |
| `GET` | `/v1/images/capabilities` | Discover the configured image engine, presets, and current availability |
| `POST` | `/v1/images/generations` | Generate immediately or enqueue with `Prefer: respond-async` |
| `GET` | `/v1/images/generations` | List the active, FIFO queued, and recent image jobs |
| `GET` | `/v1/images/generations/{id}` | Read image progress, ETA, result, and chat-restore state |
| `DELETE` | `/v1/images/generations/{id}` | Cancel a queued or running image job |
| `GET` | `/v1/images/events` | Stream shared image queue/job updates over SSE |
| `POST` | `/v1/reliability/agent-action/validate` | Clean, repair, and validate strict agent action JSON |
| `GET` | `/v1/context/status` | Context and KV-cache status |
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
  -d "{\"model\":\"Qwen3-14B-Q4_K_M.gguf\"}"
```

### Example: Poll Model Status

```bash
curl -X POST "http://127.0.0.1:8800/v1/models/stats" \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"Qwen3-14B-Q4_K_M.gguf\"}"
```

### Example: Chat Completion

```bash
curl "http://127.0.0.1:8800/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer your-key-here" \
  -d '{
    "model": "Qwen3-14B-Q4_K_M.gguf",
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

## Debug Workspace

The Debug tab includes:

- API serve controls
- a built-in API editor
- recent request history
- logs
- raw prompt and parse trace views

See [docs/04-debug-api-workspace.md](docs/04-debug-api-workspace.md) for example flows and cURL snippets.

For Tess-4-27B/Qwen3.6, including the approved 32K RTX 3090 profile,
thinking/tool presets, vision projector, and MTP requirements, see
[docs/20-tess-4-27b-runtime-guide.md](docs/20-tess-4-27b-runtime-guide.md).

The measured Qwen-Image-2512 decision, native runtime design, progress contract,
and staged chat swap/restore plan are in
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

- Rust 1.75+
- Node.js 18+
- platform build tools for Tauri

InferenceBridge intentionally has no STT/TTS/audio runtime dependency. Voice features live in
client apps such as TheMauler/HelixClaw; do not install Kokoro, Piper, or ffmpeg here unless another
local workflow needs them.

```bash
git clone https://github.com/AssassinUKG/InferenceBridge
cd InferenceBridge
npm install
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

Superseded plans remain in `docs/` as clearly labelled historical context; they
are not active implementation checklists.

## License

MIT. See [LICENSE](LICENSE).

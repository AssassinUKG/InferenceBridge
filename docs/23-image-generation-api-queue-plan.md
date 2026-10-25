# Image Generation API and Shared Queue Plan

**Status:** Implemented; live queue/recovery checks and the deterministic
native-process fault/soak matrix pass. The fault matrix did not allocate GPU weights.
**Created:** 2026-07-23  
**Depends on:** [22-image-generation-integration-plan.md](22-image-generation-integration-plan.md)

## Goal

Expose InferenceBridge's tested Qwen-Image runtime to Mauler and other API
clients without creating a second image execution path.

Every image request, whether it starts in IB desktop chat, the direct Generate
Image action, Mauler, or another API client, must enter the same bounded queue
and use the same:

- GPU exclusivity lock;
- chat unload and exact restoration cycle;
- cancellation and timeout handling;
- progress parser and ETA calculation;
- output validation and metadata;
- job state and queue-position updates.

Queue state must be visible to the client that created the job and in IB's own
interface. A queued request must never appear to be silently stalled.

## Core decisions

1. Use the OpenAI-style `POST /v1/images/generations` route, not a custom
   `/genimage` route.
2. Run one GPU image job at a time.
3. Keep a bounded FIFO queue with four waiting jobs by default. Make the limit
   configurable.
4. Make asynchronous jobs the preferred Mauler integration. Retain a blocking
   compatibility mode for clients that expect the traditional OpenAI response.
5. Return a protected IB image URL by default. Base64 is opt-in and must never
   be inserted into model context automatically.
6. Drive the desktop UI and all API responses from one shared job-state store.
7. Register the Mauler image tool only when IB reports that the runtime is
   enabled, ready, and permitted to swap models.

## Public API

### Capability discovery

```http
GET /v1/images/capabilities
```

This is the code-owned source of truth. It returns:

```json
{
  "enabled": true,
  "ready": true,
  "available_now": true,
  "automatic_model_swap_enabled": true,
  "chat_model_loaded": true,
  "blocked_reason": null,
  "default_model": "qwen-image-2.1-q4-k-m",
  "default_quality": "quality",
  "default_size": "1024x1024",
  "supported_sizes": [
    "1024x1024",
    "2048x2048",
    "2048x1152",
    "1152x2048",
    "1536x1152",
    "1152x1536",
    "1536x1024",
    "1024x1536"
  ],
  "supported_steps": [8, 20, 30, 40, 50, 60],
  "queue": {
    "active": 0,
    "waiting": 0,
    "capacity": 4
  },
  "reasons": []
}
```

Clients must not infer image capability from the loaded chat model. Image
generation belongs to IB's runtime. Clients should register the tool only while
`available_now` is true. `ready` means the configured engine is valid;
`available_now` also accounts for the swap safety gate and a blocked restoration
fault.

### Create a generation

```http
POST /v1/images/generations
Authorization: Bearer <IB API key>
Prefer: respond-async
Idempotency-Key: <stable client request id>
Content-Type: application/json
```

```json
{
  "model": "qwen-image-2512-q6",
  "prompt": "A lighthouse during a violent storm, cinematic photography",
  "negative_prompt": "blurry, malformed architecture",
  "size": "1024x1024",
  "quality": "quality",
  "steps": 50,
  "seed": 12345,
  "n": 1,
  "response_format": "url",
  "session_id": null,
  "metadata": {
    "client": "mauler",
    "correlation_id": "mauler:project:agent:turn"
  }
}
```

Initial scope:

- `n` must be `1`;
- `response_format` supports `url` and `b64_json`;
- `steps`, `seed`, `negative_prompt`, `session_id`, and `metadata` are IB
  extensions;
- omitted quality settings resolve to the tested Q6, 1024x1024, 50-step
  defaults;
- dimensions must match a supported preset in the first release.

With `Prefer: respond-async`, return `202 Accepted` immediately:

```json
{
  "id": "img_abc123",
  "object": "image.generation.job",
  "status": "queued",
  "queue_position": 2,
  "jobs_ahead": 1,
  "stage": "queued",
  "message": "Queued - 1 image job ahead",
  "progress": 0.0,
  "current_step": 0,
  "total_steps": 50,
  "elapsed_seconds": 0.0,
  "eta_seconds": null,
  "created_at": "2026-07-23T12:00:00Z",
  "updated_at": "2026-07-23T12:00:00Z",
  "status_url": "/v1/images/generations/img_abc123",
  "events_url": "/v1/images/events?job_id=img_abc123",
  "cancel_url": "/v1/images/generations/img_abc123"
}
```

Without asynchronous preference, the handler may wait and return the normal
OpenAI-shaped completion response. It must still create an internal job and
remain visible in the shared queue while the request is waiting.

### List visible jobs

```http
GET /v1/images/generations
GET /v1/images/generations?status=queued,running
GET /v1/images/generations?correlation_id=mauler:project:agent:turn
```

The response includes the active job, waiting jobs in FIFO order, and a bounded
recent terminal history in `active_job`, `queued_jobs`, and `recent_jobs`.
`data` remains as a flattened compatibility view. Filesystem paths are not
returned.

### Read one job

```http
GET /v1/images/generations/{job_id}
```

Running response:

```json
{
  "id": "img_abc123",
  "status": "running",
  "queue_position": 0,
  "jobs_ahead": 0,
  "stage": "generating",
  "message": "Generating image - step 17 of 50",
  "progress": 0.356,
  "current_step": 17,
  "total_steps": 50,
  "elapsed_seconds": 68.2,
  "eta_seconds": 132.1,
  "chat_restore_required": true,
  "chat_restore_status": "pending",
  "updated_at": "2026-07-23T12:01:08Z"
}
```

Completed response:

```json
{
  "id": "img_abc123",
  "status": "completed",
  "queue_position": 0,
  "jobs_ahead": 0,
  "stage": "completed",
  "progress": 1.0,
  "elapsed_seconds": 201.8,
  "chat_restore_required": true,
  "chat_restore_status": "restored",
  "result": {
    "url": "/v1/images/generations/img_abc123/content",
    "model": "qwen-image-2512-q6",
    "quantization": "Q6_K",
    "width": 1024,
    "height": 1024,
    "steps": 50,
    "seed": 12345,
    "cfg_scale": 2.5,
    "sampler": "euler",
    "file_size_bytes": 2140269
  }
}
```

### Live updates

```http
GET /v1/images/events
GET /v1/images/events?job_id={job_id}
Accept: text/event-stream
```

Server-sent events are the primary live-update mechanism for Mauler and other
external clients. Polling the job endpoint remains a complete fallback.

Event types:

- `snapshot` - immediate queue and job state after connecting;
- `job.queued`;
- `queue.updated`;
- `job.started`;
- `job.progress`;
- `job.restoring_chat`;
- `job.completed`;
- `job.failed`;
- `job.cancelled`;
- `heartbeat`.

Each event carries a monotonically increasing `revision` and the full current
job view. A new or reconnected stream begins with a complete current snapshot,
so a client can reconcile safely even if it missed an event. Historical event
replay from `Last-Event-ID` is a later enhancement; polling remains the complete
fallback. Progress revisions must never move backwards within one IB process.

Queue changes must publish updated positions for every affected waiting job
after:

- enqueue;
- queued cancellation;
- active-job completion, failure, or cancellation;
- a job moving from waiting to active;
- queue recovery during application startup.

### Cancel

```http
DELETE /v1/images/generations/{job_id}
```

- A waiting job is removed immediately and remaining positions are republished.
- An active job uses the existing native cancellation token and still completes
  required chat restoration before reaching terminal `cancelled` state.
- Cancelling a terminal job is idempotent and returns its existing state.

### Fetch output

```http
GET /v1/images/generations/{job_id}/content
```

Return the validated PNG with `Content-Type: image/png`. Apply the same API-key
policy as generation routes. Never expose an arbitrary local file path.

## Shared job model

Add an `ImageJobManager` owned by `AppState`. It replaces the current
single-progress-slot view as the authoritative source for:

- one optional active job;
- FIFO waiting jobs;
- recent completed, failed, and cancelled jobs;
- job results and safe output references;
- a monotonic queue revision;
- broadcast updates for SSE and Tauri listeners;
- idempotency-key lookup;
- configurable queue capacity.

Suggested public states:

```text
queued
waiting_for_chat
cooling_down
unloading_chat
loading_image
generating
saving
restoring_chat
completed
failed
cancelled
```

`status` remains the stable broad state (`queued`, `running`, or terminal).
`stage` provides the detailed explanation shown to users.

The scheduler owns the existing image mutex and model lifecycle barrier. API
handlers enqueue work; they do not start native processes directly.

## Visibility requirements

### IB desktop

Add a shared Image Jobs view in the API or image-generation area showing:

- active job with source, prompt summary, stage, percentage, step count,
  elapsed time, and ETA;
- every queued job with queue position and jobs ahead;
- recent terminal jobs and their result or error;
- cancellation controls for active and waiting jobs.

Chat-attached jobs continue to show their existing progress card. Externally
submitted jobs also appear in the shared Image Jobs view, labelled with their
client and correlation ID when provided.

The chat composer remains usable while this queue owns the GPU. New desktop
chat turns enter a separate visible per-conversation FIFO and wait behind every
already-accepted image job. They drain one at a time only after the image queue
is empty and the chat runtime has been restored. This avoids losing midway
input without allowing chat inference to race an image swap. External API chat
requests continue to receive an explicit 503 during image ownership so callers
can retry according to their own policy.

The desktop listens to the same job-manager broadcast used by SSE. It must not
maintain an independent queue.

### Mauler

Mauler should:

1. Query `/v1/images/capabilities`.
2. Register a concise `generate_image` tool only while `ready` is true.
3. Submit with `Prefer: respond-async`, an idempotency key, and a correlation
   ID.
4. Subscribe to the returned `events_url`, falling back to polling
   `status_url`.
5. Display queue position, stage, percentage, steps, elapsed time, and ETA in
   its task UI.
6. Allow cancellation while queued or running.
7. On success, show the returned URL and send only concise result metadata back
   to the restored chat model.
8. Never insert PNG base64 into the next model turn automatically.

If Mauler disconnects, the job continues. Reconnecting with the job ID or
correlation ID must recover its current state.

## Queue and lifecycle rules

- Exactly one native image process may run.
- Four jobs may wait by default; a full queue returns `429` with
  `Retry-After` and current capacity information.
- FIFO order is stable. No hidden desktop priority over API clients.
- Duplicate requests with the same API identity and `Idempotency-Key` return
  the original job instead of creating another image.
- A job may wait for an active chat completion to finish; this must be visible
  as `waiting_for_chat`.
- Thermal delay must be visible as `cooling_down` with temperature and ETA
  where available.
- No next image job starts until chat restoration from the previous job has
  succeeded or reached an explicit terminal failure.
- A restoration failure blocks the queue and reports an actionable runtime
  fault instead of starting another image process. Waiting jobs are failed
  explicitly and the block clears only after a chat model loads successfully.
- An API client disconnect does not imply cancellation.

## Persistence and recovery

Persist lightweight job records and output metadata, not image bytes, in the
existing app data area.

On IB restart:

- completed jobs with valid output remain readable;
- queued jobs are restored as `cancelled` with reason
  `application_restarted` in the first release, rather than being silently
  rerun;
- an interrupted active job becomes `failed` with reason
  `application_restarted`;
- queue and terminal updates are available in the initial SSE snapshot;
- orphaned native image processes and partial files are handled by the existing
  recovery policy before new work is accepted.

Automatic resumption can be considered later, but must not be the first
implementation because it could unexpectedly trigger a long GPU job after
restart.

## Implementation phases

### Phase 1 - shared job manager

- [x] Add typed job, queue, result, source, and event records.
- [x] Add the bounded FIFO image queue to shared state.
- [x] Move native execution behind the manager's scheduler.
- [x] Preserve existing direct-chat and direct-action behaviour through queue
  submissions.
- [x] Add idempotency and correlation metadata.
- [x] Add bounded terminal history and lightweight persistence.

### Phase 2 - API surface

- [x] Add capability discovery.
- [x] Add asynchronous and blocking generation modes.
- [x] Add list and single-job status routes.
- [x] Add SSE snapshots, progress events, revisions, and reconnect
  reconciliation.
- [x] Add queued and active cancellation.
- [x] Add protected PNG content delivery.
- [x] Register routes under the existing API-key and CORS middleware.

### Phase 3 - shared visibility

- [x] Add a dedicated IB Image Jobs/history view outside chat.
- [x] Show source/client and correlation IDs for active and queued work in chat.
- [x] Show every queued position and republish changes immediately.
- [x] Keep chat progress cards backed by the shared manager.
- [x] Add queue-full and blocked-restoration states.
- [x] Show explicit disconnected/reconnecting states in Mauler's image progress
  UI, with a visible return to connected polling. Other clients own their UI.

### Phase 4 - Mauler integration

- [x] Add capability discovery and conditional tool registration in Mauler.
- [x] Add asynchronous submission with idempotency and correlation IDs.
- [x] Display SSE progress with polling fallback.
- [x] Add queued and active cancellation through Mauler run cancellation.
- [x] Render completed protected image URLs without putting base64 in LLM context.
- [x] Feed concise tool results back to the restored model for continuation.

### Phase 5 - certification

- [x] Run timeout, independent native crash, CUDA OOM-style, and invalid-output
  recovery through the production process/swap lifecycle with a loaded chat
  model and deterministic fault runner. This is not a live GPU OOM test.
- [x] Verify FIFO ordering and position updates with a full queue.
- [x] Verify one active image process under concurrent API
  submissions.
- [x] Verify an idempotent retry creates no duplicate job.
- [x] Verify SSE reconnect and polling report identical state.
- [x] Verify client disconnect does not lose or duplicate a job.
- [x] Verify restart recovery exposes every interrupted job honestly and reaps
  the orphaned image process.
- [x] Confirm exact chat restoration between completed and cancelled queued
  jobs.
- [x] Run ten consecutive unload/image/restore cycles through the production
  lifecycle with the deterministic native runner; rerun after lifecycle changes.

Detailed live evidence, job timings, and the startup socket-recovery finding are
recorded in
[30-qwen-image-21-phase5-certification.md](30-qwen-image-21-phase5-certification.md).

## Source validation completed

- Rust application and test targets compile with `cargo check --tests`.
- Frontend types compile with `npx tsc --noEmit`.
- Conversation presentation regressions pass, including the mixed
  prose-plus-tool-envelope leak case.
- The public URL reference path rejects localhost, private, link-local, and
  reserved targets, limits redirects, pins the validated address, and stops
  chunked downloads at 15 MiB.
- Queue cancellation uses a per-job token installed before `running` is
  published.
- The first job observes the warning threshold and consecutive queued jobs
  expose a cancellable `cooling_down` stage until the GPU is below the configured
  cooldown threshold.
- Queue snapshots persist lifecycle transitions but do not rewrite the history
  file for every diffusion step.
- The Image Jobs workspace shows active, FIFO waiting, and recent jobs with
  source/client, correlation ID, canvas, steps, profile, sampler, CFG, seed,
  reference strength, timing, restoration state, cancellation, chat links, and
  output-folder actions.
- Public job contract checks verify FIFO serialization, restoration-block
  visibility, and that local output paths are replaced by protected content
  URLs.

The release application was rebuilt and restarted on 2026-08-04. Live checks
confirmed that `/v1/runtime/status`, `/v1/models`, and
`/v1/images/capabilities` respond from the rebuilt binary, the image runtime is
ready with an empty queue, and a chat request cannot silently load or switch a
model while automatic model changes are disabled. The destructive and
originally left the destructive Phase 5 matrix open. The non-destructive and
restart portions ran on 2026-09-26; the deterministic native fault and ten-cycle
soak matrix completed on 2026-10-01. See the Phase 5 certification for scope.

## Acceptance criteria

- Mauler can discover, invoke, monitor, cancel, and retrieve image generation
  entirely through the IB API.
- Every accepted request immediately receives a job ID and observable state.
- Every waiting request displays its current position and jobs ahead.
- IB desktop and external clients see the same queue order and progress values.
- Queue updates are available by SSE and complete polling responses.
- Only one GPU image job runs at a time.
- Queue overflow and runtime blocks return explicit, actionable responses.
- Cancellation, failure, disconnect, or restart never leaves a job looking
  indefinitely active.
- The chat model is restored before the next queued image starts.
- No client receives an unsafe local filesystem path.
- Image bytes are never added to model context unless a caller explicitly
  requests a vision input.

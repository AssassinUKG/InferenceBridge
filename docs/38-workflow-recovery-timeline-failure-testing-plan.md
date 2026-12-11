# Workflow recovery, request timeline and failure testing

Date: 2026-11-20

## Outcome

Continue interrupted desktop agent/tool work without silently repeating completed
actions. Make the request, inference, tools and recovery history inspectable in
one place, and exercise failure handling automatically on Windows and CUDA.

Existing benchmark checkpoints, replay JSONL, tool audit rows, request IDs and
stream cancellation remain the foundations. This work does not change the 3090
model defaults or replace the inference runtime.

## Recovery contract

- Commit an execution intent before calling a tool, then commit its complete
  result before proceeding. A journal write failure prevents further effects.
- Identity is workflow + model turn + tool ordinal, not a model-generated ID.
- Completed actions reuse their recorded result. Failed completed actions also
  reuse their result rather than being silently retried.
- A crash between execution intent and result commit has an uncertain outcome.
  External systems do not share IB's database transaction: exactly-once effects
  cannot be promised. Such actions block continuation until explicitly reviewed.
- Pending actions and model-only inference may resume. No workflow resumes
  automatically at startup, and previous tool approvals are never replayed.
- Preserve the original model messages, settings, tool results, counters and
  repeated-call protection. Check model identity and current tool policy before
  resuming. Only one worker may own a workflow.
- Cancellation pauses at a durable boundary. Starting a replacement turn must
  not silently bypass a pending workflow in the same conversation.

## Milestone 1: durable desktop workflows

1. Add versioned SQLite workflow/action journals with durable transactions and
   atomic state transitions alongside existing conversation storage.
2. Wire journal admission and result reuse around the production desktop loop.
3. Save model-turn boundaries and reconstruct interrupted work from completed
   action results. Retain approval and cancellation behavior.
4. Expose pending workflows, explicit resume, abandon and uncertainty review.
5. Test process crashes before intent, after intent, after effect, after result
   commit, during model follow-up, and during recovery.

Acceptance: a completed append/external-effect stand-in runs once across a real
child-process kill/reopen; uncertain effects never retry automatically; stale
or concurrent resumes fail; old conversations and benchmark queues still load.

## Milestone 2: unified timeline and regression cases

1. Persist request start/input, inference milestones, tool intent/result,
   cancellation, errors, recovery and completion under stable request IDs.
2. Link resumed requests to their original workflow; use sequence numbers and
   timestamps for ordering and recorded durations for performance.
3. Add an inspectable timeline and recovery view beside Tool Audit.
4. Export versioned regression cases with redacted request data, expected tool
   calls/results and outcome checks. Replaying a regression must not execute
   live side effects; tool results are fixtures.
5. Bound payload sizes and avoid persisting every streamed token or credentials.

Acceptance: events survive restart; concurrent requests remain separate; exported
fixtures have explicit missing/redacted-input markers and deterministic checks.

## Milestone 3: Windows/CUDA failure testing

1. Run Windows process/journal/stream failure tests in hosted CI without a GPU.
2. Use deterministic mocks for exits, stalled streams, allocation errors,
   cancellation and restart recovery; verify cleanup and bounded timeouts.
3. Add an explicitly invoked hardware qualification path for a CUDA runner.
   Use isolated files/ports and check idle state before taking GPU ownership.
4. Avoid intentionally exhausting the user's whole GPU. Inject OOM-like failures
   in ordinary CI; reserve real CUDA allocation qualification for opt-in runs.
5. Preserve diagnostics and require failures to be reported rather than skipped
   or represented as successful hardware coverage.

Acceptance: Windows CI exercises actual process termination and stream timeouts;
CUDA qualification reports device/runtime/model and restores the prior runtime.

## Delivery and validation

Implement in that order, with each milestone using the preceding journal/event
contract. Run focused crash/recovery tests, the Rust library suite, frontend and
browser checks, then rebuild and restore the existing model when the integrated
changes are ready. Record implemented scope and remaining work below.

## Progress

- Plan and source audit complete.
- Milestone 1 implemented: durable desktop tool journals, model-turn cursors,
  result reuse, explicit resume/end, uncertainty review, current runtime/policy
  checks and conversation replacement protection.
- Milestone 2 implemented: persistent request timelines linked across resumes,
  performance events, metadata-only polling and versioned regression export and
  replay with simulated tool results and explicit final-answer assertions.
- Milestone 3 implemented: Windows CI fault coverage and an opt-in CUDA hardware
  qualification workflow/script. Hosted CI has been configured; it has not been
  dispatched from this local task.

## Validation completed locally

- 491 Rust library tests pass on Windows, including actual child-process kills
  before intent, after intent, after effect and after result commit.
- Injected journal write failures do not admit execution; uncommitted results
  require review. Stale resumes, changed actions and unreviewed uncertainty fail.
- Completed and verified failed results are reused without re-execution.
- Partial EOF, stalled streams, cancellation and CUDA allocation error frames
  fail explicitly instead of reporting partial output as a successful turn.
- 100 live token updates remain in memory, with one durable final performance
  event. Listing workflows omits full private checkpoints.
- 134 frontend tests and eight real-browser tests pass, including uncertainty
  review, revised resume, simulated-tool replay, benchmark restart and scrolling.
- Additional regressions cover cancelled review decisions, stale resume failures,
  delayed responses crossing workflow selections, failed-outcome review defaults,
  multiple uncertain actions and atomic rollback when a review cannot be saved.
- Verified crash outcomes are exported as reusable tool fixtures. A dedicated
  verification event preserves the recorded result without inventing an execution
  duration; tests cover verified successes, failures and explicitly allowed retries.
- A real RTX 3090 run passed CUDA generation, an owned mid-stream process kill
  and CUDA restart. The connected variant also verified exact restoration of
  context, KV cache, speculation, template and reasoning settings.
- Native API streaming in the rebuilt app produced the correct answer and a
  persisted request/input/first-token/performance/completion timeline. Existing
  conversation row counts, remembered model profiles and benchmark archive
  hashes remained unchanged.
- After Windows was unlocked, native desktop inspection confirmed the recovery
  and timeline screens. An exported API case was replayed through the desktop UI
  against the loaded RVN model and passed the explicit `391` answer assertion,
  reporting zero real tools executed.
- Native Context scrolling reached the final token-statistics cards at the
  current desktop window size, including first-token timing and MTP acceptance.

## Using the first release

Open **Tool Audit > Workflows** to recover a paused run. Unknown outcomes block
Resume. Inspect the real target, then either record the verified outcome (success
or failure), verify that no effect occurred before permitting execution, or end
the workflow. Ending a workflow does not undo earlier effects.

Open **Tool Audit > Request timeline** to inspect inference, tools, errors and
recovery under one request history. **Prepare regression case** creates editable
JSON; add `assertions.final_contains` checks for the answer behavior you want to
preserve. **Replay with simulated tools** performs model inference and supplies
the recorded tool results. It never invokes a real tool executor.

Recovery applies to workflows started by this release and executed by IB's
desktop tool loop. External API clients that execute their own tools need their
own durable action journal. Existing replay JSONL and benchmark checkpoints are
preserved. Regression replay currently accepts text fixtures; omitted credentials,
media or truncated data must be replaced with reviewed fixture content.

## Repeating the automated regressions

From the repository root:

```powershell
npm run test:browser
cargo test --manifest-path src-tauri/Cargo.toml --lib --locked -- --test-threads=2
```

The browser suite includes the recovery safety cases and uses isolated Chromium
profiles with mocked desktop IPC. Set `IB_LAYOUT_BROWSER` to a Chromium executable
if it is not in a detected location. Rust failure tests use isolated databases,
owned child processes and mock streams. These suites run in the configured CI;
the browser job requires a browser rather than accepting skipped UI coverage.

## Running failure qualification

Normal Windows CI runs the Rust library suite after building Tauri's frontend
assets. It does not need a GPU. The manual **CUDA failure qualification** workflow
requires a self-hosted Windows x64 runner carrying the `cuda` label, Python 3.11+
and the pinned runtime/model paths supplied at dispatch. It is not triggered by
pull requests.

For local hardware qualification from the repository root:

```powershell
python scripts/qualify-cuda-failures.py `
  --llama-server 'C:\path\to\llama-server.exe' `
  --model 'C:\path\to\model.gguf' `
  --bridge-url http://127.0.0.1:8804/v1
```

With `--bridge-url`, the script requires idle IB, preserves its current launch,
unloads chat temporarily, runs isolated owned processes, then verifies restoration.
It reads the local API key from the specified `--config` file or
`IB_FAILURE_API_KEY`; it never prints the key. Without the bridge option, it
requires enough free VRAM and leaves IB untouched. Each run creates a new report
directory with the device, runtime hash/version, model and diagnostics. Ordinary
OOM coverage is injected; the hardware test does not intentionally exhaust VRAM.

import { createRoot } from "react-dom/client";
import { BenchmarkPanel } from "../../src/components/Benchmark/BenchmarkPanel";
import type { BenchmarkRecord } from "../../src/lib/benchmarkRecords";

const sampler = { temperature: 0.1, topP: 0.95, topK: 20, minP: 0, presencePenalty: 0, repeatPenalty: 1 };
const record: BenchmarkRecord = {
  id: "fixture-record", model: "Recorded model", quant: "Q4_K_M", gpu: "Test GPU", build: "test-build",
  context: 32768, measuredAt: "2026-11-27T12:00:00Z", reportFiles: ["fixture.json"], cache: "F16", mtp: 1,
  runtimeSettings: ["Flash Attention"], selectionNote: "Fastest verified chat setting", decodeTps: 100,
  decodeWorkload: "Median of 3 controlled trials", loadSeconds: 5, sampledVramMiB: 15000,
  recall: { passed: true, promptTokens: 24576, firstAnswerSeconds: 7, totalSeconds: 8 },
  vision: { passed: true, images: 2, seconds: 1 },
  coding: { name: "Coding", sampler, thinkingTokens: 2048, replyTokens: 8192, tasks: [
    { name: "Allocator", verified: true, checks: 9, totalChecks: 9, seconds: 20,
      toolCalls: 5, failedExecutions: 1, duplicateTestRequests: 0, generatedTokens: 200, finishReason: "stop" },
  ] },
};

const model: any = { filename: "RVN-Q4_K_M-multilingual-mtp.gguf", path: "C:/fixture/rvn.gguf", quant: "Q4_K_M", size_gb: 15.8,
  family: "Qwen3.8", max_context_window: 32768, supports_reasoning: true, supports_mtp: true, supports_vision: false, mmproj_available: false };
const read = (key: string, fallback: any = null) => JSON.parse(localStorage.getItem(key) ?? JSON.stringify(fallback));
const write = (key: string, value: any) => localStorage.setItem(key, JSON.stringify(value));
let rejectTrial: ((error: Error) => void) | null = null;
const phase = () => read("phase", "initial");
const check = (condition: boolean, message: string) => { if (!condition) throw new Error(message); };
const later = () => new Promise(resolve => setTimeout(resolve, 50));
async function waitFor(predicate: () => boolean, label: string) {
  for (let attempt = 0; attempt < 100; attempt++) { if (predicate()) return; await later(); }
  throw new Error(`Timed out: ${label}; screen=${document.body.textContent?.slice(0,1800)}`);
}
const button = (label: string) => [...document.querySelectorAll("button")].find(node => node.textContent?.trim() === label) as HTMLButtonElement | undefined;
const job = () => read("job");
function checked(args: any) { const value = job(); check(value.id === args.id && value.revision === args.revision, "stale checkpoint"); return value; }
const callbacks = new Map<number, (event: any) => void>();
let callbackId = 0;
const qualityAnswers: Record<string, unknown[]> = {
  quality_logic: ["ava", "no", 365], quality_code: [16, 8, "lzzu"],
  quality_data: [55, 100, "c"], quality_instructions: ["plum", "retna", 592],
};

(window as any).__TAURI_INTERNALS__ = {
  transformCallback(callback: (event: any) => void) { callbacks.set(++callbackId, callback); return callbackId; },
  unregisterCallback(id: number) { callbacks.delete(id); },
  invoke: async (command: string, args: any = {}) => {
  switch (command) {
    case "get_llama_info": return { flag_support: { checked: true, supports_fp8_cache: true } };
    case "load_benchmark_data": return read("archive");
    case "save_benchmark_data": write("archive", args.data); return;
    case "save_named_model_launch_config": write("named-config", args); return;
    case "get_process_status": return { state: "Running", active_requests: 0, queued_requests: 0 };
    case "load_model": write("loaded-settings", args); return;
    case "load_benchmark_job": return job();
    case "create_benchmark_job": {
      const sequence = read("job-sequence", 0) + 1;
      write("job-sequence", sequence);
      const value = { version: 1, id: `fixture-job-${sequence}`, revision: 1, status: "running", createdAt: new Date().toISOString(), updatedAt: new Date().toISOString(), plan: args.plan, results: [] };
      write("job", value); return value;
    }
    case "save_benchmark_job_progress": {
      const value = checked(args); const row = args.result;
      const old = value.results.find((entry: any) => entry.id === row.id);
      check(!old || !["passed","failed","skipped"].includes(old.status), "completed trial was overwritten");
      value.results = old ? value.results.map((entry: any) => entry.id === row.id ? row : entry) : [...value.results,row];
      value.revision++; write("job",value); return value.revision;
    }
    case "resume_benchmark_job": {
      const value = checked(args); value.revision++; value.status = "running";
      value.results = value.results.map((row: any) => row.status === "running" ? { ...row, status: "cancelled", stats: null, reliability: null } : row);
      write("job", value); return value;
    }
    case "finish_benchmark_job": {
      const value = checked(args); value.revision++; value.status = args.outcome; value.updatedAt = new Date().toISOString();
      write("restores", read("restores",0)+1); write("job",value); return value;
    }
    case "archive_benchmark_job": {
      const value = checked(args); value.revision++; value.status = "archived"; write("job",value); return value.revision;
    }
    case "stop_generation": throw new Error("Benchmark pause must never issue a global stop");
    case "pause_benchmark_trial":
      check(args.id === job()?.id && args.revision === job()?.revision && args.trialId === job()?.results.find((row: any) => row.status === "running")?.id, "pause must target the active trial revision");
      if (rejectTrial) { rejectTrial(new Error("Benchmark cancelled")); rejectTrial=null; }
      return true;
    case "run_agent_tool_loop":
    case "run_model_test": {
      const plan = job().plan;
      const trial = plan.trials.find((value: any) => value.id === args.benchmarkTrialId);
      const input = plan.inputs[trial.inputIndex];
      const answer = qualityAnswers[input.testId];
      const advanced = input.testId.startsWith("advanced_");
      const cutoff = advanced && read("simulate-cutoff", false) && input.testId === "advanced_scheduler";
      const callback = callbacks.get(args.progress.id);
      check(!!callback, "each trial must have a live channel");
      callback!({ index: 0, message: { stage: "loading_model" } });
      await later();
      callback!({ index: 1, message: { stage: "warming_up" } });
      await later();
      callback!({ index: 2, message: { stage: "evaluating_prompt" } });
      callback!({ index: 3, message: { stage: "generating" } });
      if (advanced) {
        check(args.advancedCase === input.testId && args.contextSize === 8192 && args.specType === "off", "advanced case must keep its frozen ID and runtime settings");
        check(command === (input.execution === "agent-tool-loop" ? "run_agent_tool_loop" : "run_model_test"), "advanced cases must reach their actual executor");
        if (cutoff) callback!({ index: 4, message: { stage: "retrying_output", max_tokens: 6144 } });
      } else if (answer) {
        check(args.qualityCheck === true && args.reasoningEffort === null && args.maxTokens === 2048 && args.contextSize === 8192 && args.specType === "off" && args.kvCachePrecision === "f16" && args.temperature === 0, "quality check must use the fixed comparison settings and allow native reasoning");
      } else {
        check(args.reasoningEffort === "low", "the frozen native effort must reach IPC before and after restart");
        const calls = read("calls",[]); calls.push(args.benchmarkTrialId); write("calls",calls);
        if (calls.length === 2 && phase() === "initial") return new Promise((_resolve,reject) => { rejectTrial=reject; });
        if (calls.length === 3 && phase() === "after-pause") {
          write("phase","after-restart"); location.reload(); return new Promise(() => {});
        }
      }
      callback!({ index: cutoff ? 5 : 4, end: true });
      const response = advanced ? "Completed the advanced test" : answer ? JSON.stringify(answer) : args.prompt.startsWith("Copy this exact sequence") ? Array.from({length:80},(_,i)=>i+1).join(", ") : "- GPU memory limits speed.\n- Input latency depends on length.\n- Batching improves throughput.";
      return { model: args.modelName,context_size:args.contextSize,prompt:args.prompt,response,tool_calls:[],tool_remaining_text:"",load_ms:10,load_reused:true,
        ttft_ms:25,elapsed_ms:143,prompt_tokens:100,completion_tokens:310,total_tokens:410,prompt_tokens_per_second:1000,decode_tokens_per_second:100,
        end_to_end_tokens_per_second:90,prefill_ms:10,decode_ms:100,sampling:{reasoning_effort:answer ? "medium" : args.reasoningEffort,temperature:0,seed:42},runtime:{spec_type:"draft-mtp",spec_draft_n_max:3,cache_type_k:"f16",cache_type_v:"f16",launch_args:["--ctx-size","8192","--reasoning","on","--n-gpu-layers","999","--port","40923","--jinja"]},agent_steps:[],agent_success:null,agent_failure:null,
        output_limit_reached: cutoff, output_retries: Number(cutoff),
        quality_checks: advanced && !cutoff ? Array.from({ length: 8 }, (_, index) => ({ name: `check ${index}`, passed: index < (command === "run_agent_tool_loop" ? 4 : 8) })) : undefined };
    }
    default: throw new Error(`Unexpected benchmark IPC: ${command}`);
  }
} };

if (phase() === "initial") {
  write("archive", { version: 1, results: [], history: [], records: [record, { ...record, id: "fixture-recall", model: "Recall model", decodeWorkload: "Long-recall output" }] });
  localStorage.setItem("inferencebridge.benchmark.presets.v1", JSON.stringify([{ id:"fixture", name:"Restart fixture",selectedModels:[model.filename],selectedTests:["decode_controlled","instruction_follow"],contextLengths:["8k","16k","32k"],enabledContextSlots:[true,false,false],selectedSamplingIds:["deterministic"],selectedRuntimeIds:["mtp-3"],selectedCacheIds:["f16"],selectedReasoningEfforts:["low"],repetitions:3,warmup:true,createdAt:"fixture" }]));
}
createRoot(document.getElementById("fixture")!).render(<BenchmarkPanel models={[model]} processStatus={{model:model.filename,state:"Running",api_state:"Running"} as any} />);

async function verify() {
  if (phase() === "initial") {
    await waitFor(() => !!button("Load"),"saved preset"); button("Load")!.click();
    await waitFor(() => !!button("Run 6 tests") && !button("Run 6 tests")!.disabled,"six-trial plan"); button("Run 6 tests")!.click();
    await waitFor(() => read("calls",[]).length === 2,"second trial starts");
    await waitFor(() => document.querySelector('[data-testid="benchmark-current-stage"]')?.textContent === "Generating answer", "live generation stage");
    check(document.querySelector('[role="progressbar"]')?.getAttribute("aria-valuenow") === "1", "progress must count only saved trials");
    button("Pause")!.click();
    await waitFor(() => job()?.status === "paused" && !button("Resume saved run")?.disabled,"pause checkpoint");
    check(job().results.filter((row: any) => row.status === "passed").length === 1,"first trial must be kept on pause");
    write("phase","after-pause"); button("Resume saved run")!.click();
    return; // The mock backend triggers a real page restart during this trial.
  }
  check(phase() === "after-restart","unexpected restart phase");
  await waitFor(() => !!button("Resume saved run") && !button("Resume saved run")!.disabled,"restart recovery banner");
  check(document.querySelector('[data-testid="benchmark-plan-summary"]')?.textContent?.includes("6 combinations") === true,"the recovered summary must describe the saved queue rather than fresh setup defaults");
  button("Resume saved run")!.click();
  await waitFor(() => job()?.status === "archived","resumed run completion");
  const value = job(); const calls = read("calls",[]);
  check(value.plan.trials.every((trial: any) => trial.reasoningEffort === "low"), "frozen efforts must survive restart");
  check(value.results.every((row: any) => row.reasoningEffort === "low" && row.stats?.sampling.reasoning_effort === "low"), "results must retain candidate and actual effort");
  check(value.results.length === 6 && value.results.every((row: any) => row.status === "passed"),"all six trials must finish once");
  const counts = Object.values(calls.reduce((acc: any,id: string) => ({...acc,[id]:(acc[id]??0)+1}),{})).sort();
  check(JSON.stringify(counts) === JSON.stringify([1,1,1,1,1,3]),"only the paused/restarted trial may repeat");
  check(read("restores") === 2,"pause and completion must restore the original runtime");
  check(read("archive").history.length === 1,"resuming must not create duplicate history runs");
  await waitFor(() => button("Run quality check")?.disabled === false, "quality-check action");
  button("Run quality check")!.click();
  await waitFor(() => job()?.plan.trials.length === 4 && job().status === "archived", "quality check completion");
  await waitFor(() => document.querySelector('[aria-label="Model quality scores"]')?.textContent?.includes("92%") === true, "quality score on results");
  button("Summary")!.click();
  await waitFor(() => document.querySelector('[aria-label="Model quality scores"]')?.textContent?.includes("Code reading2 / 3") === true, "individual question counts on Summary");
  check(read("archive").history.length === 2, "quality check must preserve previous benchmark history");
  await waitFor(() => button("Run advanced check")?.disabled === false, "advanced-check action");
  button("Run advanced check")!.click();
  await waitFor(() => job()?.plan.trials.length === 6 && job().status === "archived", "advanced check completion");
  await waitFor(() => document.querySelector('[aria-label="Advanced quality scores"]')?.textContent?.includes("75%") === true, "advanced score on results");
  button("Summary")!.click();
  await waitFor(() => document.querySelector('[aria-label="Advanced quality scores"]')?.textContent?.includes("Agent workflows50% (12/24)") === true, "verified workflow score on Summary");
  check(read("archive").history.length === 3, "advanced check must preserve previous benchmark history");
  write("simulate-cutoff", true);
  await waitFor(() => button("Run advanced check")?.disabled === false, "second advanced check action");
  button("Run advanced check")!.click();
  await waitFor(() => job()?.id === "fixture-job-4" && job().status === "archived", "limited-output trial completes its checkpoint");
  const limited = job().results.find((row: any) => row.testId === "advanced_scheduler");
  check(limited.status === "skipped" && limited.score === null && limited.stats.output_limit_reached, "a cut-off answer must be saved without a score");
  await waitFor(() => document.querySelector('[aria-label="Advanced quality scores"]')?.textContent?.includes("40/48 checked") === true, "incomplete check count on the results");
  const schedulerRow = [...document.querySelectorAll("tr")].find(row => row.textContent?.includes("Simulate a dependency scheduler"));
  check(schedulerRow?.textContent?.includes("incompleteIncomplete") === true, "a capped reply must display an incomplete status and grade");
  check(read("archive").records.length === 2, "archiving after restart must retain both benchmark records");
  button("Details")!.click();
  await waitFor(() => document.querySelector("#record-model")?.textContent === record.model, "archived record");
  check(document.querySelector('[aria-label="Coding task results"]')?.textContent?.includes("AllocatorPassed9/9"), "record must show per-task check counts");
  const recallChoice = [...document.querySelectorAll<HTMLButtonElement>('[aria-label="Recorded models"] button')][1];
  recallChoice.click();
  await waitFor(() => document.querySelector("#record-model")?.textContent === "Recall model", "record selection");
  check(document.querySelector(".ib-record-metrics")?.textContent?.includes("Long-recall output"), "decode metric must include the benchmark workload");
  const selectRun = document.querySelector<HTMLSelectElement>(".ib-record-select select")!;
  selectRun.value = read("archive").history.at(-1).id;
  selectRun.dispatchEvent(new Event("change", { bubbles: true }));
  await waitFor(() => !!document.querySelector('[aria-label="Recorded trials"]'), "archived in-app benchmark details");
  button("Save to profile")!.click();
  await waitFor(() => !!read("named-config"), "profile is persisted via its own save action");
  const profile = read("named-config").config;
  check(profile.contextSize === 8192 && profile.runtime.specDraftNMax === 3 && profile.runtime.reasoningEffort === "low", "profile must retain the recorded settings");
  check(!profile.runtime.extraArgs.includes("--port"), "profile must use the installed runtime's port");
  await waitFor(() => button("Load settings")?.disabled === false, "launch is enabled after saving");
  button("Load settings")!.click();
  await waitFor(() => !!read("loaded-settings"), "direct settings load");
  const load = read("loaded-settings");
  check(load.modelName === model.filename && load.options.forceReload && load.options.kvCachePrecision === "f16", "direct load must apply the model and its settings");
  document.getElementById("resume-result")!.textContent = JSON.stringify({passed:true,trials:6,calls:calls.length,restores:2,qualityScore:92,advancedScore:75});
}
verify().catch(error => { document.getElementById("resume-result")!.textContent = JSON.stringify({passed:false,error:String(error)}); });

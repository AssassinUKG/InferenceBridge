import {
  selectedRuntimeCandidates, selectedSamplingCandidates,
  type BenchmarkCacheId, type BenchmarkModelRuntimeInfo, type BenchmarkRuntimeCandidate,
  type BenchmarkRuntimeId, type BenchmarkSamplingCandidate, type BenchmarkSamplingId,
} from "./benchmarkMatrix.ts";

import { supportedEfforts, type ReasoningEffort } from "./reasoning.ts";

export interface ActiveBenchmarkTrial {
  job: string;
  revision: number;
  trial: string;
}

// Pause can arrive while the backend is still checking the trial checkpoint.
// Never redirect a late pause to another trial or to global generation stop.
export async function pauseActiveTrial(
  current: () => ActiveBenchmarkTrial | null,
  pause: (job: string, revision: number, trial: string) => Promise<boolean>,
): Promise<boolean> {
  const target = current();
  if (!target) return true;
  for (const delay of [0, 25, 75, 150]) {
    if (delay) await new Promise(resolve => setTimeout(resolve, delay));
    if (current() !== target) return true;
    if (await pause(target.job, target.revision, target.trial)) return true;
  }
  return current() !== target;
}

// Bump when prompts, scoring, or trial semantics change incompatibly.
export const BENCHMARK_SUITE_VERSION = "2026-11-19.1";

export interface BenchmarkInput {
  testId: string;
  contextSize: number;
  prompt: string;
  maxTokens: number;
  execution: "single" | "agent-tool-loop" | "vision";
}

export interface BenchmarkTrial {
  id: string;
  modelIndex: number;
  inputIndex: number;
  samplingIndex: number;
  runtimeIndex: number;
  cacheId: BenchmarkCacheId;
  reasoningEffort?: ReasoningEffort;
  repetition: number;
  repetitions: number;
}

export interface BenchmarkRunPlan<TModel = unknown> {
  suiteVersion: string;
  models: TModel[];
  inputs: BenchmarkInput[];
  samplings: BenchmarkSamplingCandidate[];
  runtimes: BenchmarkRuntimeCandidate[];
  trials: BenchmarkTrial[];
  warmup: boolean;
}

export interface BenchmarkJob<TModel = unknown, TResult = unknown> {
  version: 1;
  id: string;
  revision: number;
  status: "running" | "paused" | "completed" | "cancelled" | "archived";
  createdAt: string;
  updatedAt: string;
  plan: BenchmarkRunPlan<TModel>;
  results: TResult[];
  promptTable?: string[];
}

interface PlannedCase {
  id: string;
  maxTokens: number;
  execution?: BenchmarkInput["execution"];
  prompt: string | ((context: number) => string);
}

export function buildBenchmarkRunPlan<TModel extends BenchmarkModelRuntimeInfo>(options: {
  runKey: string;
  models: TModel[];
  contexts: number[];
  tests: PlannedCase[];
  samplingIds: BenchmarkSamplingId[];
  runtimeIds: BenchmarkRuntimeId[];
  cacheIds: BenchmarkCacheId[];
  reasoningEfforts?: ReasoningEffort[] | null;
  repetitions: number;
  warmup: boolean;
}): BenchmarkRunPlan<TModel> {
  const samplings = selectedSamplingCandidates(options.samplingIds).map(value => ({ ...value }));
  const runtimes: BenchmarkRuntimeCandidate[] = [];
  const inputs: BenchmarkInput[] = [];
  const trials: BenchmarkTrial[] = [];
  const inputIndices = new Map<string, number>();
  const repetitions = Math.max(1, Math.min(10, Math.floor(options.repetitions)));
  options.models.forEach((model, modelIndex) => {
    const maximum = model.max_context_window ?? Math.max(...options.contexts);
    const contexts = [...new Set(options.contexts.map(context => Math.max(512, Math.min(context, maximum))))].sort((a, b) => b - a);
    const runtimeOptions = selectedRuntimeCandidates(options.runtimeIds, model);
    const reasoningOptions = options.reasoningEfforts === null ? [undefined]
      : supportedEfforts(options.reasoningEfforts ?? ["none"], model);
    for (const contextSize of contexts) for (const cacheId of new Set(options.cacheIds)) for (const runtime of runtimeOptions) {
      let runtimeIndex = runtimes.findIndex(candidate => candidate.id === runtime.id);
      if (runtimeIndex < 0) { runtimeIndex = runtimes.length; runtimes.push({ ...runtime }); }
      for (const reasoningEffort of reasoningOptions) for (const vision of [false, true]) for (let samplingIndex = 0; samplingIndex < samplings.length; samplingIndex++) {
        for (const test of options.tests.filter(test => (test.execution === "vision") === vision && (!vision || (model.supports_vision && model.mmproj_available)))) {
          const key = `${test.id}/${contextSize}`;
          let inputIndex = inputIndices.get(key);
          if (inputIndex == null) {
            inputIndex = inputs.length;
            inputIndices.set(key, inputIndex);
            inputs.push({ testId: test.id, contextSize, prompt: typeof test.prompt === "function" ? test.prompt(contextSize) : test.prompt,
              maxTokens: test.maxTokens, execution: test.execution ?? "single" });
          }
          for (let repetition = 1; repetition <= repetitions; repetition++) {
            trials.push({ id: `${options.runKey}/${trials.length}`, modelIndex, inputIndex, runtimeIndex, samplingIndex, cacheId, reasoningEffort, repetition, repetitions });
          }
        }
      }
    }
  });
  return { suiteVersion: BENCHMARK_SUITE_VERSION, models: structuredClone(options.models), inputs, samplings, runtimes, trials, warmup: options.warmup };
}

export function isCompletedBenchmarkTrial(status: string) {
  return status === "passed" || status === "failed" || status === "skipped";
}

export function remainingBenchmarkTrials(plan: BenchmarkRunPlan, results: readonly { id: string; status: string }[]) {
  const completed = new Set(results.filter(result => isCompletedBenchmarkTrial(result.status)).map(result => result.id));
  return plan.trials.filter(trial => !completed.has(trial.id));
}

export function recoverInterruptedBenchmarkRows<T extends { status: string }>(results: readonly T[]): T[] {
  return results.map(result => result.status === "running" ? { ...result, status: "cancelled", stats: null, score: null, passed: null,
    reliability: null, error: null, advice: ["Interrupted before this trial was checkpointed. Resume will retry it."], finishedAt: null } : result);
}

import { supportedEfforts, type ReasoningEffort } from "./reasoning.ts";
export type BenchmarkSamplingId = "deterministic" | "instruct" | "coding";
export type BenchmarkRuntimeId = "auto" | "off" | "mtp-1" | "mtp-2" | "mtp-3" | "mtp-4";
export type BenchmarkCacheId = "f16" | "bf16" | "f8_e4m3" | "q8_0" | "q4_0";
export const BENCHMARK_CACHE_CANDIDATES: { id: BenchmarkCacheId; label: string }[] = [
  { id: "f16", label: "FP16" }, { id: "bf16", label: "BF16" },
  { id: "f8_e4m3", label: "FP8 E4M3" }, { id: "q8_0", label: "Q8_0" }, { id: "q4_0", label: "Q4_0" },
];

export const FULL_BENCHMARK_CONTEXTS = ["8k", "16k", "32k"];
export const FULL_BENCHMARK_RUNTIME_IDS: BenchmarkRuntimeId[] = ["off", "mtp-1", "mtp-2", "mtp-3", "mtp-4"];
export const FULL_BENCHMARK_SAMPLING_IDS: BenchmarkSamplingId[] = ["deterministic", "instruct", "coding"];

export function fullBenchmarkCacheIds(fp8Available: boolean | null = null): BenchmarkCacheId[] {
  return BENCHMARK_CACHE_CANDIDATES.filter(candidate => candidate.id !== "f8_e4m3" || fp8Available !== false).map(candidate => candidate.id);
}

export interface BenchmarkConfiguration {
  model: string;
  context: number;
  cache: BenchmarkCacheId;
  runtime: BenchmarkRuntimeId;
  vision: boolean;
  reasoningEffort?: ReasoningEffort;
  sampling: BenchmarkSamplingId;
  test: string;
}

/** A load failure blocks this runtime only; a request failure blocks this case only. */
export class BenchmarkFailureTracker {
  private configurations = new Map<string, string>();
  private cases = new Map<string, string>();
  private efforts = new Map<string, string>();

  private key(candidate: BenchmarkConfiguration) {
    return JSON.stringify([candidate.model, candidate.context, candidate.cache, candidate.runtime, candidate.vision, candidate.reasoningEffort ?? "inherited"]);
  }

  reason(candidate: BenchmarkConfiguration): string | undefined {
    const key = this.key(candidate);
    return this.efforts.get(JSON.stringify([candidate.model, candidate.reasoningEffort])) ?? this.configurations.get(key) ?? this.cases.get(JSON.stringify([key, candidate.sampling, candidate.test]));
  }

  record(candidate: BenchmarkConfiguration, message: string) {
    if (/cancel/i.test(message)) return;
    if (/Unsupported reasoning effort/i.test(message)) { this.efforts.set(JSON.stringify([candidate.model, candidate.reasoningEffort]), message); return; }
    const key = this.key(candidate);
    if (/Model load (?:failed|timed out)|llama-server crashed|warm-up (?:failed|timed out)|Unsupported benchmark cache|out of (?:device )?memory|CUDA.*alloc|failed to allocate/i.test(message)) {
      this.configurations.set(key, message);
    } else if (/timed? out|timeout|stream.*(?:failed|error)|connection.*(?:closed|reset|refused)/i.test(message)) {
      this.cases.set(JSON.stringify([key, candidate.sampling, candidate.test]), message);
    }
  }
}

export interface BenchmarkModelRuntimeInfo {
  filename: string;
  supports_mtp: boolean;
  supports_reasoning?: boolean;
  reasoning_effort_levels?: string[];
  max_context_window?: number | null;
  supports_vision?: boolean;
  mmproj_available?: boolean;
}

export interface BenchmarkSamplingCandidate {
  id: BenchmarkSamplingId;
  label: string;
  description: string;
  temperature: number;
  topP: number;
  topK: number;
  minP: number;
  presencePenalty: number;
  repeatPenalty: number;
  seed: number;
}

export interface BenchmarkRuntimeCandidate {
  id: BenchmarkRuntimeId;
  label: string;
  description: string;
  mtpOnly: boolean;
  specType: string | null;
  specDraftNMax: number | null;
}

export const BENCHMARK_SAMPLING_CANDIDATES: BenchmarkSamplingCandidate[] = [
  {
    id: "deterministic",
    label: "Deterministic",
    description: "Stable comparison baseline.",
    temperature: 0,
    topP: 0.9,
    topK: 20,
    minP: 0,
    presencePenalty: 0,
    repeatPenalty: 1,
    seed: 42,
  },
  {
    id: "instruct",
    label: "Instruct",
    description: "Non-thinking instruction/tool candidate.",
    temperature: 0.7,
    topP: 0.8,
    topK: 20,
    minP: 0,
    presencePenalty: 1.5,
    repeatPenalty: 1,
    seed: 42,
  },
  {
    id: "coding",
    label: "Coding",
    description: "Precise coding/repository candidate.",
    temperature: 0.6,
    topP: 0.95,
    topK: 20,
    minP: 0,
    presencePenalty: 0,
    repeatPenalty: 1,
    seed: 42,
  },
];

export const BENCHMARK_RUNTIME_CANDIDATES: BenchmarkRuntimeCandidate[] = [
  {
    id: "auto",
    label: "Runtime auto",
    description: "Use IB's detected defaults: validated RVN Q4 uses MTP x3; other verified self-MTP models use x2.",
    mtpOnly: false,
    specType: null,
    specDraftNMax: null,
  },
  {
    id: "off",
    label: "MTP off",
    description: "Non-speculative baseline, including for models with embedded MTP heads.",
    mtpOnly: false,
    specType: "off",
    specDraftNMax: 0,
  },
  {
    id: "mtp-1",
    label: "MTP x1",
    description: "Self-MTP with one draft token.",
    mtpOnly: true,
    specType: "draft-mtp",
    specDraftNMax: 1,
  },
  {
    id: "mtp-2",
    label: "MTP x2",
    description: "Self-MTP with two draft tokens.",
    mtpOnly: true,
    specType: "draft-mtp",
    specDraftNMax: 2,
  },
  {
    id: "mtp-3",
    label: "MTP x3",
    description: "Three-token self-MTP candidate between the detected default and aggressive depth.",
    mtpOnly: true,
    specType: "draft-mtp",
    specDraftNMax: 3,
  },
  {
    id: "mtp-4",
    label: "MTP x4",
    description: "Aggressive self-MTP candidate.",
    mtpOnly: true,
    specType: "draft-mtp",
    specDraftNMax: 4,
  },
];

export function selectedSamplingCandidates(ids: BenchmarkSamplingId[]) {
  const selected = new Set(ids);
  return BENCHMARK_SAMPLING_CANDIDATES.filter((candidate) => selected.has(candidate.id));
}

export function selectedRuntimeCandidates(ids: BenchmarkRuntimeId[], model: BenchmarkModelRuntimeInfo) {
  const selected = new Set(ids);
  return BENCHMARK_RUNTIME_CANDIDATES.filter(
    (candidate) => selected.has(candidate.id) && (!candidate.mtpOnly || model.supports_mtp),
  );
}

export function benchmarkCombinationCount(
  models: BenchmarkModelRuntimeInfo[],
  contextSizes: number[],
  testCount: number,
  samplingIds: BenchmarkSamplingId[],
  runtimeIds: BenchmarkRuntimeId[],
  cacheIds: BenchmarkCacheId[] = ["f16"],
  repetitions = 1,
  visionTestCount = 0,
  reasoningEfforts: ReasoningEffort[] = ["none"],
) {
  const samplingCount = selectedSamplingCandidates(samplingIds).length;
  return models.reduce(
    (total, model) => {
      const maxContext = model.max_context_window ?? Math.max(...contextSizes);
      const effectiveContexts = new Set(contextSizes.map((requested) => Math.max(512, Math.min(requested, maxContext))));
      return total + selectedRuntimeCandidates(runtimeIds, model).length
        * effectiveContexts.size
        * Math.max(0, testCount - (model.supports_vision && model.mmproj_available ? 0 : visionTestCount))
        * supportedEfforts(reasoningEfforts, model).length
        * samplingCount
        * new Set(cacheIds.filter(id => BENCHMARK_CACHE_CANDIDATES.some(candidate => candidate.id === id))).size
        * Math.max(1, Math.min(10, Math.floor(repetitions)));
    },
    0,
  );
}

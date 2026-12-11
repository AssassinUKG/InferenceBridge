export interface RecordedSampler {
  temperature: number;
  topP: number;
  topK: number;
  minP: number;
  presencePenalty: number;
  repeatPenalty: number;
}

export interface RecordedCodingTask {
  name: string;
  verified: boolean;
  checks: number;
  totalChecks: number;
  seconds: number;
  toolCalls: number;
  failedExecutions: number;
  duplicateTestRequests: number;
  generatedTokens: number;
  finishReason: string;
}

export interface RecordedRuntimeTrial {
  cache: string;
  mtp: number;
  decodeTps: number;
  recallFirstAnswerSeconds: number;
  sampledVramMiB: number;
  recallPassed: boolean;
  visionPassed: boolean;
  selected?: boolean;
}

export interface BenchmarkRecord {
  id: string;
  model: string;
  quant: string;
  gpu: string;
  build: string;
  context: number;
  measuredAt: string;
  reportFiles: string[];
  cache: string;
  mtp: number;
  runtimeSettings: string[];
  selectionNote: string;
  decodeTps: number;
  decodeWorkload: string;
  loadSeconds: number;
  sampledVramMiB: number;
  recall: { passed: boolean; promptTokens: number; firstAnswerSeconds: number; totalSeconds: number };
  vision: { passed: boolean; images: number; seconds: number };
  chat?: { name: string; sampler: RecordedSampler; launch?: BenchmarkLaunch };
  coding: {
    name: string;
    sampler: RecordedSampler;
    thinkingTokens: number;
    replyTokens: number;
    adapter?: string;
    launch?: BenchmarkLaunch;
    tasks: RecordedCodingTask[];
  };
  trials?: RecordedRuntimeTrial[];
}

export function summarizeRecordedCoding(tasks: readonly RecordedCodingTask[]) {
  const totals = { verified: 0, checks: 0, totalChecks: 0, seconds: 0, toolCalls: 0 };
  for (const task of tasks) {
    totals.verified += Number(task.verified);
    totals.checks += task.checks;
    totals.totalChecks += task.totalChecks;
    totals.seconds += task.seconds;
    totals.toolCalls += task.toolCalls;
  }
  return {
    ...totals,
    score: totals.totalChecks > 0 ? Math.round(100 * totals.checks / totals.totalChecks) : null,
  };
}
import type { BenchmarkLaunch } from "./benchmarkLaunch";


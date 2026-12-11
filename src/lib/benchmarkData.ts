import type { BenchmarkRecord } from "./benchmarkRecords";

export interface BenchmarkDataRecord {
  id: string;
}

export interface BenchmarkArchive {
  version: number;
  results: unknown[];
  history: unknown[];
  promptTable?: string[];
  records?: BenchmarkRecord[];
}

function mapArchiveRows(data: BenchmarkArchive, map: (row: unknown) => unknown): BenchmarkArchive {
  return {
    ...data,
    results: data.results.map(map),
    history: data.history.map(run => {
      if (!run || typeof run !== "object" || !("results" in run) || !Array.isArray(run.results)) return run;
      return { ...run, results: run.results.map(map) };
    }),
  };
}

/** Store repeated long-context prompts once across current results and history. */
export function packBenchmarkPrompts(data: BenchmarkArchive): BenchmarkArchive {
  const promptTable: string[] = [];
  const indices = new Map<string, number>();
  const packed = mapArchiveRows(data, row => {
    if (!row || typeof row !== "object" || !("stats" in row) || !row.stats || typeof row.stats !== "object"
      || !("prompt" in row.stats) || typeof row.stats.prompt !== "string") return row;
    const prompt = row.stats.prompt;
    let promptIndex = indices.get(prompt);
    if (promptIndex == null) {
      promptIndex = promptTable.length;
      indices.set(prompt, promptIndex);
      promptTable.push(prompt);
    }
    return { ...row, stats: { ...row.stats, prompt: "" }, promptIndex };
  });
  return { ...packed, promptTable };
}

export function unpackBenchmarkPrompts(data: BenchmarkArchive): BenchmarkArchive {
  if (!data.promptTable) return data;
  const { promptTable, ...rest } = data;
  return mapArchiveRows(rest, row => {
    if (!row || typeof row !== "object" || !("promptIndex" in row)) return row;
    const { promptIndex, ...record } = row;
    if (typeof promptIndex !== "number" || !Number.isInteger(promptIndex) || typeof promptTable[promptIndex] !== "string"
      || !("stats" in record) || !record.stats || typeof record.stats !== "object") {
      throw new Error("Invalid benchmark prompt reference; saved data has been left intact.");
    }
    return { ...record, stats: { ...record.stats, prompt: promptTable[promptIndex] } };
  });
}

export interface BenchmarkComparisonInput {
  modelKey: string;
  label: string;
  cohortKey: string;
  testId: string;
  score: number | null;
  decodeTokensPerSecond: number | null;
}

export interface BenchmarkComparison {
  label: string;
  composite: number;
  scoredTests: number;
  expectedTests: number;
  decode: number;
}

const THROUGHPUT_TESTS = new Set(["chat", "decode", "decode_controlled", "prompt"]);

function median(values: number[]) {
  if (values.length === 0) return 0;
  const ordered = [...values].sort((a, b) => a - b);
  const midpoint = Math.floor(ordered.length / 2);
  return ordered.length % 2 ? ordered[midpoint] : (ordered[midpoint - 1] + ordered[midpoint]) / 2;
}

/** Compare like-for-like configurations; missing/error quality cases score zero. */
export function summarizeBenchmarkComparisons(results: readonly BenchmarkComparisonInput[]): BenchmarkComparison[] {
  const expectedByCohort = new Map<string, Set<string>>();
  const grouped = new Map<string, { label: string; cohortKey: string; quality: Map<string, number[]>; speed: number[] }>();
  for (const result of results) {
    const key = `${result.cohortKey}\u0000${result.modelKey}`;
    const entry = grouped.get(key) ?? { label: result.label, cohortKey: result.cohortKey, quality: new Map<string, number[]>(), speed: [] as number[] };
    if (THROUGHPUT_TESTS.has(result.testId)) {
      if ((result.testId === "chat" || result.testId === "decode" || result.testId === "decode_controlled") && result.decodeTokensPerSecond != null && Number.isFinite(result.decodeTokensPerSecond) && result.decodeTokensPerSecond > 0) {
        entry.speed.push(result.decodeTokensPerSecond);
      }
    } else {
      const expected = expectedByCohort.get(result.cohortKey) ?? new Set<string>();
      expected.add(result.testId);
      expectedByCohort.set(result.cohortKey, expected);
      const values = entry.quality.get(result.testId) ?? [];
      values.push(result.score != null && Number.isFinite(result.score) ? Math.max(0, Math.min(1, result.score)) : 0);
      entry.quality.set(result.testId, values);
    }
    grouped.set(key, entry);
  }
  return [...grouped.values()].map((entry) => {
    const expected = expectedByCohort.get(entry.cohortKey) ?? new Set<string>();
    const total = [...expected].reduce((sum, testId) => {
      const values = entry.quality.get(testId);
      return sum + (values ? values.reduce((a, b) => a + b, 0) / values.length : 0);
    }, 0);
    return {
      label: entry.label,
      composite: expected.size ? total / expected.size : 0,
      scoredTests: entry.quality.size,
      expectedTests: expected.size,
      decode: median(entry.speed),
    };
  }).sort((a, b) => b.composite - a.composite || b.scoredTests - a.scoredTests || b.decode - a.decode);
}

export interface BenchmarkDataState<
  TResult extends BenchmarkDataRecord,
  THistory extends BenchmarkDataRecord,
> {
  results: ReadonlyArray<TResult>;
  history: ReadonlyArray<THistory>;
}

export type BenchmarkDeletion =
  | { scope: "result"; id: string }
  | { scope: "current-results" }
  | { scope: "history-run"; id: string }
  | { scope: "history" }
  | { scope: "all" };

/**
 * Applies one explicitly scoped benchmark deletion without touching saved
 * presets. Current results and saved run history are intentionally separate;
 * only the `all` scope clears both collections.
 */
export function applyBenchmarkDeletion<
  TResult extends BenchmarkDataRecord,
  THistory extends BenchmarkDataRecord,
>(
  state: BenchmarkDataState<TResult, THistory>,
  deletion: BenchmarkDeletion,
): { results: TResult[]; history: THistory[] } {
  const results = [...state.results];
  const history = [...state.history];

  switch (deletion.scope) {
    case "result":
      return {
        results: results.filter((result) => result.id !== deletion.id),
        history,
      };
    case "current-results":
      return { results: [], history };
    case "history-run":
      return {
        results,
        history: history.filter((run) => run.id !== deletion.id),
      };
    case "history":
      return { results, history: [] };
    case "all":
      return { results: [], history: [] };
  }
}

export function retainExpandedBenchmarkRows(
  expanded: Readonly<Record<string, boolean>>,
  remainingResultIds: ReadonlySet<string>,
) {
  return Object.fromEntries(
    Object.entries(expanded).filter(
      ([id, isExpanded]) => isExpanded && remainingResultIds.has(id),
    ),
  );
}

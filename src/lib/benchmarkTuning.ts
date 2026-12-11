export interface TuningTrial {
  id: string;
  modelKey: string;
  modelLabel: string;
  contextSize: number;
  settingsKey: string;
  settingsLabel: string;
  testId: string;
  expectedTestIds?: readonly string[];
  repetitions: number;
  score: number | null;
  status: string;
  decode: number | null;
  ttft: number | null;
  prefill: number | null;
  vram?: number | null;
}

export function percentile(values: readonly number[], fraction: number): number | null {
  const sorted = values.filter(Number.isFinite).sort((a, b) => a - b);
  if (!sorted.length) return null;
  const index = Math.max(0, Math.min(1, fraction)) * (sorted.length - 1);
  const lower = Math.floor(index);
  return sorted[lower] + (sorted[Math.ceil(index)] - sorted[lower]) * (index - lower);
}

const speedCases = new Set(["chat", "decode", "decode_controlled", "prompt"]);
const valid = (values: Array<number | null>) => values.filter((value): value is number => value != null && Number.isFinite(value) && value > 0);

/** Rank complete quality coverage before speed, separately for each model/context. */
export function summarizeTuningTrials(trials: readonly TuningTrial[]) {
  const expected = new Map<string, Map<string, number>>();
  const groups = new Map<string, TuningTrial[]>();
  for (const trial of trials) {
    const cohort = `${trial.modelKey}\0${trial.contextSize}`;
    const tests = expected.get(cohort) ?? new Map<string, number>();
    for (const testId of trial.expectedTestIds ?? []) {
      tests.set(testId, Math.max(tests.get(testId) ?? 1, trial.repetitions));
    }
    tests.set(trial.testId, Math.max(tests.get(trial.testId) ?? 1, trial.repetitions));
    expected.set(cohort, tests);
    const key = `${cohort}\0${trial.settingsKey}`;
    groups.set(key, [...(groups.get(key) ?? []), trial]);
  }
  return [...groups.entries()].map(([key, rows]) => {
    const sample = rows[0];
    const tests = expected.get(`${sample.modelKey}\0${sample.contextSize}`)!;
    const qualityTests = [...tests.keys()].filter(id => !speedCases.has(id));
    let quality = 0;
    let qualityAttempts = 0;
    let expectedQualityAttempts = 0;
    for (const testId of qualityTests) {
      const cases = rows.filter(row => row.testId === testId && (row.status === "passed" || row.status === "failed"));
      const count = tests.get(testId)!;
      expectedQualityAttempts += count;
      qualityAttempts += Math.min(count, cases.length);
      quality += cases.reduce((sum, row) => sum + (row.status === "passed" || row.status === "failed" ? Math.max(0, Math.min(1, row.score ?? 0)) : 0), 0) / Math.max(count, cases.length);
    }
    const speeds = valid(rows.filter(row => (row.testId === "chat" || row.testId === "decode" || row.testId === "decode_controlled") && row.status === "passed").map(row => row.decode));
    const latencies = rows.filter(row => row.status === "passed").map(row => row.ttft)
      .filter((value): value is number => value != null && Number.isFinite(value) && value >= 0);
    const memorySamples = valid(rows.map(row => row.vram ?? null));
    const completed = rows.filter(row => row.status === "passed" || row.status === "failed");
    const errors = rows.filter(row => row.status === "failed" || row.status === "cancelled").length;
    const skipped = rows.filter(row => row.status === "skipped").length;
    const qualityScore = qualityTests.length ? quality / qualityTests.length : null;
    const coverage = expectedQualityAttempts ? qualityAttempts / expectedQualityAttempts : 0;
    const complete = [...tests].every(([id, count]) => rows.filter(row => row.testId === id && (row.status === "passed" || row.status === "failed")).length >= count);
    return {
      key, modelKey: sample.modelKey, modelLabel: sample.modelLabel, contextSize: sample.contextSize,
      settingsLabel: sample.settingsLabel, settingsKey: sample.settingsKey, sampleId: sample.id,
      qualityScore, qualityTests: qualityTests.length, coverage, errors, skipped, trials: completed.length,
      minimumRepeats: Math.min(...[...tests.keys()].map(id => rows.filter(row => row.testId === id && (row.status === "passed" || row.status === "failed")).length)),
      medianDecode: percentile(speeds, 0.5), minDecode: speeds.length ? Math.min(...speeds) : null,
      maxDecode: speeds.length ? Math.max(...speeds) : null,
      medianTtft: percentile(latencies, 0.5), p95Ttft: percentile(latencies, 0.95),
      medianPrefill: percentile(valid(rows.filter(row => row.status === "passed").map(row => row.prefill)), 0.5),
      maxSampledVram: memorySamples.length ? Math.max(...memorySamples) : null,
      eligible: qualityScore != null && qualityScore >= 0.9 && coverage === 1 && complete && errors === 0 && skipped === 0,
    };
  }).sort((a, b) => a.modelLabel.localeCompare(b.modelLabel) || b.contextSize - a.contextSize
    || Number(b.eligible) - Number(a.eligible) || (b.qualityScore ?? -1) - (a.qualityScore ?? -1)
    || b.coverage - a.coverage || (b.medianDecode ?? 0) - (a.medianDecode ?? 0));
}

const CODING_FORMAT = "Write plain JavaScript with a synchronous function solve(input). Return the requested JSON-compatible value from the function. Use standard JavaScript only. Respond with only the code.";

export const ADVANCED_BENCHMARK_CASES = [
  {
    id: "advanced_calendar", name: "Scheduling across calendars", kind: "coding",
    prompt: `${CODING_FORMAT}\n\ninput has {window: [start, end], duration, busy}, where busy is an array of people's calendars and each calendar is an array of [start, end] busy intervals. All endpoints and the positive duration are integer minutes. Intervals are half-open. Busy intervals may be unsorted, overlap, or extend outside the window. Find the earliest start in the window with duration consecutive free minutes for everyone. Return [start, start + duration] or null if no slot fits. Endpoints may touch a busy interval or the end of the window.`,
  },
  {
    id: "advanced_ledger", name: "Replay an idempotent ledger", kind: "coding",
    prompt: `${CODING_FORMAT}\n\ninput has {balances, events}. balances maps account IDs to nonnegative integer balances. Each event is [id, from, to, amount]. Process events in order. The first occurrence of an event ID consumes the ID even if rejected. Ignore later occurrences entirely. Reject transfers when either account is absent, the accounts are the same, the amount is not positive, or the source balance is insufficient. A rejected transfer makes no balance changes. An accepted transfer subtracts from from and adds to to. Account and event IDs are ordinary strings and may overlap JavaScript built-in property names. Return {balances, rejected} with all original accounts and the ordered array of rejected first-seen event IDs.`,
  },
  {
    id: "advanced_scheduler", name: "Simulate a dependency scheduler", kind: "coding",
    prompt: `${CODING_FORMAT}\n\ninput has {workers, jobs}. workers is a positive integer. Each job is [id, duration, releaseTime, dependencyIds] with a unique lowercase alphabetic ID, positive integer duration and nonnegative integer releaseTime. Starting at time 0 with all workers free, a job can start if it has been released and all its dependencies have finished. At any time process all simultaneous completions first, then immediately fill free workers with ready jobs in lexicographically ascending ID order. Jobs are never interrupted. If nothing can start, advance to the next completion or release. Return {timeline, finishedAt}, where timeline has [id, start, end] tuples in start order (ID order for ties) and finishedAt is the last end or 0 with no jobs. Return null if any dependency is missing or a cycle prevents completion.`,
  },
  { id: "advanced_returns", name: "Reconcile refunds", kind: "agent", prompt: "Read order records and policy, compute refunds, patch and verify the report." },
  { id: "advanced_rollout", name: "Recover from a revision conflict", kind: "agent", prompt: "Choose rollout regions, recover from a conflicting update and verify the plan." },
  { id: "advanced_dispatch", name: "Plan a capacity-limited dispatch", kind: "agent", prompt: "Apply dispatch rules, schedule the eligible orders and verify the final record." },
] as const;

export type AdvancedBenchmarkId = (typeof ADVANCED_BENCHMARK_CASES)[number]["id"];
export interface AdvancedCheck { name: string; passed: boolean }

export function scoreAdvancedChecks(checks: readonly AdvancedCheck[] | undefined) {
  if (checks?.length !== 8) throw new Error("The advanced grader did not return eight checks.");
  const passed = checks.filter(check => check.passed).length;
  const missed = checks.filter(check => !check.passed).map(check => check.name);
  return { passed: passed === checks.length, score: passed / checks.length,
    note: missed.length ? `${passed}/${checks.length} passed. Missed ${missed.join(", ")}.` : `${passed}/${checks.length} checks passed.` };
}

export function summarizeAdvancedChecks(rows: readonly {
  modelKey: string; model: string; context: number; testId: string;
  checks: readonly AdvancedCheck[] | undefined;
}[]) {
  const groups = new Map<string, { model: string; context: number; cases: Map<AdvancedBenchmarkId, number> }>();
  for (const row of rows) {
    const test = ADVANCED_BENCHMARK_CASES.find(candidate => candidate.id === row.testId);
    if (!test) continue;
    const key = JSON.stringify([row.modelKey, row.context]);
    const group = groups.get(key) ?? { model: row.model, context: row.context, cases: new Map<AdvancedBenchmarkId, number>() };
    if (row.checks?.length === 8) group.cases.set(test.id, row.checks.filter(check => check.passed).length);
    groups.set(key, group);
  }
  return [...groups.entries()].map(([key, group]) => {
    const cases = ADVANCED_BENCHMARK_CASES.map(test => ({ ...test, passed: group.cases.get(test.id) ?? null }));
    const band = (kind: "coding" | "agent") => {
      const tasks = cases.filter(test => test.kind === kind);
      return { passed: tasks.reduce((sum, test) => sum + (test.passed ?? 0), 0), checked: tasks.filter(test => test.passed != null).length * 8, total: tasks.length * 8 };
    };
    const coding = band("coding");
    const agent = band("agent");
    const total = coding.total + agent.total;
    const checked = coding.checked + agent.checked;
    return { key, model: group.model, context: group.context, cases, coding, agent, total, checked,
      percent: checked === total ? Math.round(100 * (coding.passed + agent.passed) / total) : null };
  });
}

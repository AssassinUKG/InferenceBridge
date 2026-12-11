import type { summarizeAdvancedChecks } from "../../lib/benchmarkAdvanced";

export function BenchmarkAdvancedScores({ scores, compact = false }: {
  scores: ReturnType<typeof summarizeAdvancedChecks>;
  compact?: boolean;
}) {
  if (!scores.length) return null;
  return <section aria-label="Advanced quality scores" className={`rounded border ${compact ? "p-3" : "p-4"}`} style={{ background: "var(--surface-2)", borderColor: "var(--border)" }}>
    <h3 className="text-sm font-semibold">Advanced quality score</h3>
    <p className="mt-1 text-xs" style={{ color: "var(--text-2)" }}>48 checks across executable code and verified tool workflows.</p>
    <div className={compact ? "mt-3 grid gap-3" : "mt-3 grid gap-3 sm:grid-cols-2 xl:grid-cols-3"}>
      {scores.map(score => <div key={score.key} className="min-w-0 rounded border p-3" style={{ background: "var(--surface-1)", borderColor: "var(--border)" }}>
        <div className="break-all text-xs font-semibold">{score.model}</div>
        <div className="mt-1 flex flex-wrap items-baseline gap-x-2 gap-y-1">
          <strong className="text-2xl tabular-nums text-cyan-300">{score.percent == null ? "Incomplete" : `${score.percent}%`}</strong>
          <span className="text-xs" style={{ color: "var(--text-2)" }}>{score.percent == null ? `${score.checked}/${score.total} checked` : `${score.coding.passed + score.agent.passed}/${score.total} passed`} · {score.context.toLocaleString()} ctx</span>
        </div>
        <dl className="mt-2 grid gap-1 text-xs" style={{ color: "var(--text-1)" }}>
          {([ ["Coding", score.coding], ["Agent workflows", score.agent] ] as const).map(([label, band]) => <div className="flex justify-between gap-2" key={label}>
            <dt>{label}</dt><dd className="tabular-nums">{band.checked === band.total ? `${Math.round(100 * band.passed / band.total)}% (${band.passed}/${band.total})` : `${band.checked}/${band.total} checked`}</dd>
          </div>)}
        </dl>
        {!compact && <dl className="mt-2 grid gap-1 border-t pt-2 text-xs" style={{ borderColor: "var(--border)", color: "var(--text-2)" }}>
          {score.cases.map(test => <div className="flex justify-between gap-2" key={test.id}>
            <dt>{test.name}</dt><dd>{test.passed == null ? "Pending" : `${test.passed}/8`}</dd>
          </div>)}
        </dl>}
      </div>)}
    </div>
  </section>;
}

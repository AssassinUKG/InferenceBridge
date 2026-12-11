import type { summarizeQualityChecks } from "../../lib/benchmarkQuality";

export function BenchmarkQualityScores({ scores, compact = false }: {
  scores: ReturnType<typeof summarizeQualityChecks>;
  compact?: boolean;
}) {
  if (!scores.length) return null;

  return <section aria-label="Model quality scores" className={`rounded border ${compact ? "p-3" : "p-4"}`} style={{ background: "var(--surface-2)", borderColor: "var(--border)" }}>
    <h3 className="text-sm font-semibold">Model quality score</h3>
    <p className="mt-1 text-xs" style={{ color: "var(--text-2)" }}>Accuracy on this 12-question check.</p>
    <div className={compact ? "mt-3 grid gap-3" : "mt-3 grid gap-3 sm:grid-cols-2 xl:grid-cols-3"}>
      {scores.map(score => <div key={score.key} className="min-w-0 rounded border p-3" style={{ background: "var(--surface-1)", borderColor: "var(--border)" }}>
        <div className="break-all text-xs font-semibold">{score.model}</div>
        <div className="mt-1 flex flex-wrap items-baseline gap-x-2 gap-y-1">
          <strong className="text-2xl tabular-nums text-cyan-300">{score.percent == null ? "Incomplete" : `${score.percent}%`}</strong>
          <span className="text-xs" style={{ color: "var(--text-2)" }}>{score.percent == null ? `${score.checked} / ${score.total} checked` : `${score.correct} / ${score.total} correct`} · {score.context.toLocaleString()} ctx</span>
        </div>
        {!compact && <dl className="mt-2 grid gap-1 text-xs" style={{ color: "var(--text-2)" }}>
          {score.cases.map(test => <div className="flex justify-between gap-2" key={test.name}>
            <dt>{test.name}</dt><dd>{test.correct == null ? "Pending" : `${test.correct} / ${score.answersPerCase}`}</dd>
          </div>)}
        </dl>}
      </div>)}
    </div>
  </section>;
}

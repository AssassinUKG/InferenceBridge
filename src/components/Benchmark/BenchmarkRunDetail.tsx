import { useMemo, useState, type ReactNode } from "react";
import { Check, Code2, Gauge, Timer } from "lucide-react";
import { BENCHMARK_RUNTIME_CANDIDATES, BENCHMARK_SAMPLING_CANDIDATES } from "../../lib/benchmarkMatrix";
import { launchOptionsFromBenchmark, type BenchmarkLaunch } from "../../lib/benchmarkLaunch";
import { percentile } from "../../lib/benchmarkTuning";
import { effortLabel } from "../../lib/reasoning";
import type { BenchmarkResult } from "./BenchmarkPanel";
import { Metric } from "./BenchmarkRecords";

const speedTests = new Set(["chat", "decode", "decode_controlled", "prompt"]);
const generatedSpeedTests = ["decode_controlled", "decode", "chat"] as const;
const count = (value: number) => value.toLocaleString();
const ms = (value: number | null | undefined) => value == null ? "—" : value >= 1000 ? `${(value / 1000).toFixed(2)} s` : `${Math.round(value)} ms`;
const rate = (value: number | null | undefined) => value == null ? "—" : `${value.toFixed(2)} tok/s`;

function label(row: BenchmarkResult) {
  return row.model.filename.replace(/\.gguf$/i, "");
}

function groupKey(row: BenchmarkResult) {
  return JSON.stringify([row.model.path || row.model.filename, row.contextSize, row.cacheId, row.runtimeId, row.samplingId, row.reasoningEffort]);
}

function optionLabel(row: BenchmarkResult) {
  const sampler = BENCHMARK_SAMPLING_CANDIDATES.find(candidate => candidate.id === row.samplingId)?.label ?? row.samplingId;
  const runtime = BENCHMARK_RUNTIME_CANDIDATES.find(candidate => candidate.id === row.runtimeId)?.label ?? row.runtimeId;
  const cache = row.cacheId === "legacy" ? "Recorded cache" : row.cacheId.toUpperCase();
  return `${count(row.contextSize)} ctx · ${cache} · ${runtime} · ${sampler} · ${effortLabel(row.reasoningEffort)}`;
}

function median(rows: readonly BenchmarkResult[], value: (row: BenchmarkResult) => number | null | undefined) {
  return percentile(rows.flatMap(row => {
    const measured = value(row);
    return measured == null ? [] : [measured];
  }), .5);
}

function TrialEvidence({ row }: { row: BenchmarkResult }) {
  const stats = row.stats;
  const checks = stats?.quality_checks ?? [];
  const steps = stats?.agent_steps ?? [];
  return (
    <div className="ib-record-trial-evidence">
      {row.error && <p className="ib-record-fail">{row.error}</p>}
      {row.advice.length > 0 && <ul>{row.advice.map((note, i) => <li key={i}>{note}</li>)}</ul>}
      {checks.length > 0 && <ul>{checks.map((check, i) => <li key={i} className={check.passed ? "ib-record-pass" : "ib-record-fail"}>{check.passed ? "Passed" : "Failed"} · {check.name}</li>)}</ul>}
      {steps.length > 0 && <ol>{steps.map((step, i) => <li key={i}>Turn {step.turn} · {step.tool} · {step.ok ? "Passed" : "Failed"}</li>)}</ol>}
      {stats?.response && <pre>{stats.response}</pre>}
    </div>
  );
}

export function BenchmarkRunDetail({ rows, initialTrialId, recordedAt, renderActions }: {
  rows: readonly BenchmarkResult[];
  initialTrialId?: string;
  recordedAt?: string;
  renderActions: (launch: BenchmarkLaunch | undefined, unavailable?: string) => ReactNode;
}) {
  const groups = useMemo(() => {
    const output = new Map<string, BenchmarkResult[]>();
    for (const row of rows) {
      const key = groupKey(row);
      const group = output.get(key);
      if (group) group.push(row);
      else output.set(key, [row]);
    }
    return output;
  }, [rows]);
  const [chosenTrialId, setChosenTrialId] = useState(initialTrialId);
  const [chosenGroupKey, setChosenGroupKey] = useState(() => {
    const selected = rows.find(row => row.id === initialTrialId);
    return selected ? groupKey(selected) : undefined;
  });
  const group = (chosenGroupKey && groups.get(chosenGroupKey)) || groups.values().next().value;
  if (!group?.length) {
    return <section className="ib-record-empty"><h3>No trials yet</h3><p>Run a benchmark to see its settings and measurements here.</p></section>;
  }

  const first = group[0];
  const trial = group.find(row => row.id === chosenTrialId) ?? group.find(row => row.status === "passed" && row.stats) ?? first;
  const scored = group.filter(row => !speedTests.has(row.test.id) && row.score != null);
  const passed = group.filter(row => row.status === "passed");
  const speedId = generatedSpeedTests.find(id => passed.some(row => row.test.id === id && row.stats?.decode_tokens_per_second));
  const speedRows = passed.filter(row => row.test.id === speedId && row.stats?.decode_tokens_per_second);
  const recalls = passed.filter(row => row.test.id === "context_recall");
  const latencies = (recalls.length > 0 ? recalls : speedRows).filter(row => row.stats?.ttft_ms != null);
  const score = scored.length ? Math.round(100 * scored.reduce((sum, row) => sum + (row.score ?? 0), 0) / scored.length) : null;
  const runtime = trial.stats?.runtime;
  const options = trial.stats ? launchOptionsFromBenchmark(trial.stats, trial.contextSize) : null;
  const actualContext = runtime?.actual_context_size;
  const shownCache = runtime?.cache_type_k && runtime?.cache_type_v
    ? runtime.cache_type_k === runtime.cache_type_v ? runtime.cache_type_k.toUpperCase() : `${runtime.cache_type_k.toUpperCase()} / ${runtime.cache_type_v.toUpperCase()}`
    : options?.kvCachePrecision?.toUpperCase();
  const mtp = runtime?.spec_type === "draft-mtp" && runtime.spec_draft_n_max > 0 ? `MTP ×${runtime.spec_draft_n_max}` : runtime?.spec_type || "Speculation off";
  const groupName = optionLabel(first);
  const launch = options ? { modelName: trial.model.filename, profileName: `Benchmark · ${groupName} · ${trial.test.name}`, options } : undefined;
  const shownStats = trial.stats?.sampling;

  return (
    <>
      <label className="ib-record-select">Configuration
        <select value={groupKey(first)} onChange={event => { setChosenGroupKey(event.target.value); setChosenTrialId(undefined); }}>
          {[...groups].map(([key, [row]]) => <option key={key} value={key}>{label(row)} · {optionLabel(row)}</option>)}
        </select>
      </label>
      <article className="ib-record-overview">
        <div className="ib-record-heading">
          <div>
            <h3>{label(first)}</h3>
            <p>{[first.model.quant, runtime?.backend_version, recordedAt ? new Date(recordedAt).toLocaleString() : undefined].filter(Boolean).join(" · ")}</p>
          </div>
          <ul className="ib-record-tags" aria-label="Selected trial settings">
            <li>{count(actualContext ?? first.contextSize)} context</li>
            {shownCache && <li>{shownCache} KV</li>}
            {runtime && <li>{mtp}</li>}
          </ul>
        </div>
        <p className="ib-record-note">{groupName}</p>
        <dl className="ib-record-metrics">
          <Metric icon={<Gauge />} label="Decode speed" value={rate(median(speedRows, row => row.stats?.decode_tokens_per_second))}
            detail={speedRows.length ? `Median · ${speedRows[0].test.name} · ${speedRows.length} trials` : "No completed speed trial"} />
          <Metric icon={<Timer />} label={recalls.length ? "Recall first token" : "Time to first token"} value={ms(median(latencies, row => row.stats?.ttft_ms))}
            detail={latencies.length ? `Median · ${latencies[0].test.name} · ${latencies.length} trials` : "No first-token measurement"} />
          <Metric icon={<Code2 />} label="Scored tests" value={score == null ? "—" : `${score}/100`}
            detail={scored.length ? `Mean of ${scored.length} graded trials` : "No graded trials"} />
          <Metric icon={<Check />} label="Trials passed" value={`${passed.length}/${group.length}`} detail="Includes all trial statuses" />
        </dl>
      </article>
      <section className="ib-record-section" aria-label="Tested settings">
        <h3>Tested settings</h3>
        <p>Choose a trial to see or reuse the settings it actually recorded.</p>
        <label className="ib-record-select mt-3">Trial
          <select value={trial.id} onChange={event => setChosenTrialId(event.target.value)}>
            {group.map(row => <option key={row.id} value={row.id}>{row.test.name} · {row.repetition}/{row.repetitions} · {row.status}</option>)}
          </select>
        </label>
        {options && <p className="mt-2">
          {[
            options.reasoningMode && `Thinking ${options.reasoningMode}`,
            options.gpuLayers != null && `GPU layers ${options.gpuLayers}`,
            options.parallelSlots != null && `${options.parallelSlots} parallel slots`,
            options.flashAttn && "Flash Attention",
            options.useMmap && "mmap",
            options.attachMmproj && "Vision projector",
          ].filter(Boolean).join(" · ")}
        </p>}
        {shownStats && <dl className="ib-record-sampling">
          {([
            ["Temp", shownStats.temperature], ["Top P", shownStats.top_p], ["Top K", shownStats.top_k],
            ["Min P", shownStats.min_p], ["Presence", shownStats.presence_penalty], ["Repeat", shownStats.repeat_penalty],
            ["Seed", shownStats.seed],
          ] as const).filter(([, value]) => value != null).map(([name, value]) => <div key={name}><dt>{name}</dt><dd>{value}</dd></div>)}
        </dl>}
        {renderActions(launch, "This trial has no complete reusable launch settings.")}
      </section>
      <section className="ib-record-section" aria-label="Benchmark trials">
        <h3>Trial results</h3>
        <div className="ib-record-table-wrap ib-scroll-region" role="region" aria-label="Recorded trials" tabIndex={0}>
          <table>
            <thead><tr>{["Test", "Trial", "Status", "Score", "Prompt tokens", "First token", "Decode", "Total", "VRAM"].map(col => <th scope="col" key={col}>{col}</th>)}</tr></thead>
            <tbody>{group.map(row => <tr key={row.id} className={row.id === trial.id ? "ib-record-chosen" : undefined}>
              <th scope="row"><button className="ib-record-trial-link" type="button" onClick={() => setChosenTrialId(row.id)} aria-pressed={row.id === trial.id}>{row.test.name}</button></th>
              <td>{row.repetition}/{row.repetitions}</td>
              <td className={row.status === "passed" ? "ib-record-pass" : row.status === "failed" ? "ib-record-fail" : undefined}>{row.stats?.output_limit_reached && row.score == null ? "incomplete" : row.status}</td>
              <td>{row.score == null ? "—" : `${Math.round(row.score * 100)}/100`}</td>
              <td>{row.stats?.prompt_tokens == null ? "—" : count(row.stats.prompt_tokens)}</td>
              <td>{ms(row.stats?.ttft_ms)}</td>
              <td>{rate(row.stats?.decode_tokens_per_second)}</td>
              <td>{ms(row.stats?.elapsed_ms)}</td>
              <td>{row.stats?.gpu_memory_used_mb == null ? "—" : `${(row.stats.gpu_memory_used_mb / 1024).toFixed(2)} GiB`}</td>
            </tr>)}</tbody>
          </table>
        </div>
        <TrialEvidence row={trial} />
      </section>
    </>
  );
}

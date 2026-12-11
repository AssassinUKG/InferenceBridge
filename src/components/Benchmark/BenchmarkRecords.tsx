import { useState, type ReactNode } from "react";
import { ArrowRight, Check, Code2, Eye, Gauge, Timer } from "lucide-react";
import type { BenchmarkLaunch } from "../../lib/benchmarkLaunch";
import {
  summarizeRecordedCoding,
  type BenchmarkRecord,
  type RecordedSampler,
} from "../../lib/benchmarkRecords";
import "./benchmarkRecords.css";

const number = (value: number) => value.toLocaleString();
const decimal = (value: number) => value.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const seconds = (value: number) => `${decimal(value)} s`;
const memory = (value: number) => `${(value / 1024).toFixed(2)} GiB`;
const drafting = (depth: number) => depth > 0 ? `MTP ×${depth}` : "MTP off";

function Sampler({ sampler }: { sampler: RecordedSampler }) {
  return (
    <details className="ib-record-sampler">
      <summary>Sampling settings</summary>
      <dl>
        {([
          ["Temperature", sampler.temperature], ["Top P", sampler.topP], ["Top K", sampler.topK],
          ["Min P", sampler.minP], ["Presence penalty", sampler.presencePenalty], ["Repeat penalty", sampler.repeatPenalty],
        ] as const).map(([label, value]) => (
          <div key={label}><dt>{label}</dt><dd>{value}</dd></div>
        ))}
      </dl>
    </details>
  );
}

export function Metric({ icon, label, value, detail }: { icon: ReactNode; label: string; value: string; detail: string }) {
  return (
    <div className="ib-record-metric">
      <dt>{icon}{label}</dt>
      <dd>{value}<small>{detail}</small></dd>
    </div>
  );
}

function Outcome({ passed }: { passed: boolean }) {
  return <span className={passed ? "ib-record-pass" : "ib-record-fail"}>{passed && <Check size={13} />}{passed ? "Passed" : "Failed"}</span>;
}

export function BenchmarkRecords({ records, storeReady, renderActions }: {
  records: readonly BenchmarkRecord[];
  storeReady: boolean;
  renderActions?: (launch?: BenchmarkLaunch) => ReactNode;
}) {
  const [selectedId, setSelectedId] = useState<string>();
  const record = records.find(entry => entry.id === selectedId) ?? records[0];
  if (!record) {
    return (
      <section className="ib-records ib-record-empty">
        <h3>Best results</h3>
        <p>{storeReady ? "No benchmark records have been saved yet." : "Saved benchmark results will appear here when the archive is available."}</p>
      </section>
    );
  }
  const coding = summarizeRecordedCoding(record.coding.tasks);
  const sampledDate = new Date(record.measuredAt).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" });
  return (
    <div className="ib-records">
      <div className="ib-record-picker" role="group" aria-label="Recorded models">
        {records.map(entry => {
          const summary = summarizeRecordedCoding(entry.coding.tasks);
          return (
            <button type="button" key={entry.id} aria-pressed={entry.id === record.id} onClick={() => setSelectedId(entry.id)}>
              <span>
                <strong>{entry.model}</strong>
                <small>{entry.quant} · {number(entry.context)} ctx · {entry.build}</small>
              </span>
              <span className="ib-record-picker-score">
                <strong>{summary.score == null ? "—" : `${summary.score}/100`}</strong>
                <small>{summary.verified}/{entry.coding.tasks.length} coding tasks</small>
              </span>
              <ArrowRight size={16} aria-hidden="true" />
            </button>
          );
        })}
      </div>

      <article className="ib-record-overview" aria-labelledby="record-model">
        <div className="ib-record-heading">
          <div>
            <h3 id="record-model">{record.model}</h3>
            <p>{record.quant} · llama.cpp {record.build} · {record.gpu} · {sampledDate}</p>
          </div>
          <ul className="ib-record-tags" aria-label="Tested runtime">
            <li>{number(record.context)} context</li>
            <li>{record.cache} KV</li>
            <li>{drafting(record.mtp)}</li>
          </ul>
        </div>
        <p className="ib-record-note">{record.selectionNote}</p>

        <dl className="ib-record-metrics">
          <Metric icon={<Gauge />} label="Decode speed" value={`${decimal(record.decodeTps)} tok/s`} detail={record.decodeWorkload} />
          <Metric icon={<Timer />} label="Recall first answer" value={seconds(record.recall.firstAnswerSeconds)}
            detail={`${number(record.recall.promptTokens)} prompt tokens · ${record.recall.passed ? "passed" : "failed"}`} />
          <Metric icon={<Code2 />} label="Coding checks" value={coding.score == null ? "—" : `${coding.score}/100`}
            detail={`${coding.checks}/${coding.totalChecks} checks · ${coding.verified}/${record.coding.tasks.length} tasks verified`} />
          <Metric icon={<Eye />} label="Vision" value={record.vision.passed ? "Passed" : "Failed"}
            detail={`${number(record.vision.images)} images · ${seconds(record.vision.seconds)} total`} />
        </dl>
        <p className="ib-record-footnote">{memory(record.sampledVramMiB)} sampled whole-GPU memory · {seconds(record.loadSeconds)} model load · {seconds(record.recall.totalSeconds)} total recall request</p>
      </article>

      <section className="ib-record-section" aria-labelledby="record-settings">
        <h3 id="record-settings">Tested settings</h3>
        <p>{record.runtimeSettings.join(" · ")}</p>
        <div className="ib-record-profiles">
          {record.chat && <div>
            <h4>{record.chat.name}</h4>
            <p>Thinking off</p>
            <Sampler sampler={record.chat.sampler} />
            {renderActions?.(record.chat.launch)}
          </div>}
          <div>
            <h4>{record.coding.name}</h4>
            <p>Thinking on · {number(record.coding.thinkingTokens)} thinking tokens · {number(record.coding.replyTokens)} reply limit per request</p>
            {record.coding.adapter && <p>{record.coding.adapter}</p>}
            <Sampler sampler={record.coding.sampler} />
            {renderActions?.(record.coding.launch)}
          </div>
        </div>
      </section>

      <section className="ib-record-section" aria-labelledby="record-coding">
        <h3 id="record-coding">Verified coding tasks</h3>
        <p>{seconds(coding.seconds)} across {record.coding.tasks.length} tasks · {number(coding.toolCalls)} tool calls · Score based on automated checks</p>
        <div className="ib-record-table-wrap ib-scroll-region" role="region" aria-label="Coding task results" tabIndex={0}>
          <table>
            <thead><tr>{["Task", "Verification", "Checks", "Time", "Tool calls", "Failed tests", "Duplicate test requests", "Generated tokens", "Finish"].map(label => <th key={label} scope="col">{label}</th>)}</tr></thead>
            <tbody>{record.coding.tasks.map(task => (
              <tr key={task.name}>
                <th scope="row" className="capitalize">{task.name}</th>
                <td><Outcome passed={task.verified} /></td>
                <td>{task.checks}/{task.totalChecks}</td>
                <td>{seconds(task.seconds)}</td>
                <td>{task.toolCalls}</td>
                <td>{task.failedExecutions}</td>
                <td>{task.duplicateTestRequests}</td>
                <td>{number(task.generatedTokens)}</td>
                <td>{task.finishReason}</td>
              </tr>
            ))}</tbody>
          </table>
        </div>
      </section>

      {record.trials?.length ? <section className="ib-record-section" aria-labelledby="record-trials">
        <h3 id="record-trials">Runtime comparison</h3>
        <p>Controlled median decode and long-context recall for each tested cache and MTP setting.</p>
        <div className="ib-record-table-wrap ib-scroll-region" role="region" aria-label="Runtime comparison results" tabIndex={0}>
          <table>
            <thead><tr>{["Settings", "Decode", "Recall first answer", "VRAM sample", "Recall", "Vision"].map(label => <th key={label} scope="col">{label}</th>)}</tr></thead>
            <tbody>{record.trials.map(trial => (
              <tr key={`${trial.cache}-${trial.mtp}`} className={trial.selected ? "ib-record-chosen" : undefined}>
                <th scope="row">{trial.cache} · {drafting(trial.mtp)} {trial.selected && <span className="ib-record-selected-label">Selected</span>}</th>
                <td>{decimal(trial.decodeTps)} tok/s</td>
                <td>{seconds(trial.recallFirstAnswerSeconds)}</td>
                <td>{memory(trial.sampledVramMiB)}</td>
                <td><Outcome passed={trial.recallPassed} /></td>
                <td><Outcome passed={trial.visionPassed} /></td>
              </tr>
            ))}</tbody>
          </table>
        </div>
      </section> : null}

      <details className="ib-record-source">
        <summary>Source reports</summary>
        <ul>{record.reportFiles.map(file => <li key={file}><code>{file}</code></li>)}</ul>
      </details>
    </div>
  );
}

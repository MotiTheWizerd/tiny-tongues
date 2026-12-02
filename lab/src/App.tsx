import { useEffect, useMemo, useState } from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { fetchExperiment, fetchExperiments } from "./api";
import RunSetup from "./RunSetup";
import PilotChat from "./PilotChat";
import DatasetEditor from "./DatasetEditor";
import type {
  CompletionCase,
  CompletionMetrics,
  ExperimentManifest,
  ExperimentSnapshot,
  TokenMetrics,
} from "./types";

const POLL_INTERVAL_MS = 5_000;

function formatLoss(value: number | undefined): string {
  return value === undefined ? "—" : value.toFixed(4);
}

function formatPercent(value: number | undefined): string {
  return value === undefined ? "—" : `${(value * 100).toFixed(1)}%`;
}

function formatInteger(value: number | undefined): string {
  return value === undefined ? "—" : new Intl.NumberFormat().format(value);
}

function formatDuration(seconds: number | undefined): string {
  if (seconds === undefined) return "—";
  if (seconds < 60) return `${seconds.toFixed(1)}s`;
  return `${Math.floor(seconds / 60)}m ${Math.round(seconds % 60)}s`;
}

function statusLabel(status: ExperimentManifest["status"]): string {
  if (status === "running") return "Live run";
  if (status === "completed") return "Complete";
  if (status === "interrupted") return "Interrupted";
  return "Failed";
}

function MetricCard({
  label,
  value,
  note,
}: {
  label: string;
  value: string;
  note: string;
}) {
  return (
    <article className="metric-card">
      <p>{label}</p>
      <strong>{value}</strong>
      <span>{note}</span>
    </article>
  );
}

function RunPicker({
  experiments,
  selectedRunId,
  onSelect,
}: {
  experiments: ExperimentManifest[];
  selectedRunId: string | null;
  onSelect: (runId: string) => void;
}) {
  return (
    <aside className="run-picker" aria-label="Experiment runs">
      <div className="run-picker-heading">
        <span>Research log</span>
        <strong>{experiments.length}</strong>
      </div>
      <div className="run-list">
        {experiments.map((experiment) => (
          <button
            className={experiment.run_id === selectedRunId ? "run active" : "run"}
            key={experiment.run_id}
            onClick={() => onSelect(experiment.run_id)}
            type="button"
          >
            <span className={`status-dot ${experiment.status}`} aria-hidden="true" />
            <span className="run-copy">
              <strong>{experiment.name}</strong>
              <small>{experiment.run_id}</small>
            </span>
            <span className="run-epoch">
              e{experiment.latest_metrics?.epoch ?? 0}
            </span>
          </button>
        ))}
      </div>
    </aside>
  );
}

function LossPanel({ snapshot }: { snapshot: ExperimentSnapshot }) {
  return (
    <section className="panel chart-panel">
      <div className="panel-heading">
        <div>
          <p className="eyebrow">Learning curve</p>
          <h2>Loss across epochs</h2>
        </div>
        <span className="quiet-label">lower is better</span>
      </div>
      {snapshot.metrics.length === 0 ? (
        <div className="empty-chart">Waiting for the first completed epoch…</div>
      ) : (
        <div className="chart" aria-label="Training and validation loss chart">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={snapshot.metrics} margin={{ top: 8, right: 12, left: -14, bottom: 0 }}>
              <CartesianGrid stroke="#d9ded7" strokeDasharray="3 5" vertical={false} />
              <XAxis dataKey="epoch" stroke="#65706a" tickLine={false} axisLine={false} />
              <YAxis stroke="#65706a" tickLine={false} axisLine={false} domain={[0, "auto"]} />
              <Tooltip
                contentStyle={{
                  background: "#fbfcf8",
                  border: "1px solid #cdd5ce",
                  borderRadius: 10,
                }}
              />
              <Legend iconType="plainline" />
              <Line
                type="monotone"
                dataKey="train_loss"
                name="Train loss"
                stroke="#1b6b57"
                strokeWidth={3}
                dot={{ r: 3, fill: "#1b6b57" }}
                activeDot={{ r: 5 }}
              />
              <Line
                type="monotone"
                dataKey="validation_loss"
                name="Validation loss"
                stroke="#c9684f"
                strokeWidth={3}
                dot={{ r: 3, fill: "#c9684f" }}
                activeDot={{ r: 5 }}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}
    </section>
  );
}

function AccuracyRow({ name, metrics }: { name: string; metrics?: TokenMetrics }) {
  const width = `${Math.max(0, Math.min(100, (metrics?.accuracy ?? 0) * 100))}%`;
  return (
    <div className="accuracy-row">
      <div className="accuracy-copy">
        <strong>{name}</strong>
        <span>{formatPercent(metrics?.accuracy)}</span>
      </div>
      <div className="accuracy-track" aria-label={`${name} accuracy ${width}`}>
        <span style={{ width }} />
      </div>
      <small>
        {metrics
          ? `${formatInteger(metrics.correct_tokens)} / ${formatInteger(metrics.total_tokens)} tokens`
          : "Evaluation pending"}
      </small>
    </div>
  );
}

function CompletionSummary({
  label,
  metrics,
}: {
  label: string;
  metrics?: CompletionMetrics;
}) {
  return (
    <article className="completion-summary">
      <div>
        <p>{label}</p>
        <strong>
          {metrics ? `${metrics.forced_meaning_preserved}/${metrics.total}` : "—"}
        </strong>
      </div>
      <span>meaning-preserving</span>
      <small>
        {metrics
          ? `${metrics.grammatical}/${metrics.total} grammatical · ${metrics.ended_on_eos}/${metrics.total} EOS`
          : "Evaluation pending"}
      </small>
    </article>
  );
}

function EvaluationPanel({ snapshot }: { snapshot: ExperimentSnapshot }) {
  const evaluation = snapshot.evaluation;
  return (
    <section className="panel evaluation-panel">
      <div className="panel-heading">
        <div>
          <p className="eyebrow">Generalization</p>
          <h2>Structured evaluation</h2>
        </div>
        <span className="quiet-label">
          {evaluation ? `checkpoint e${evaluation.checkpoint.epoch}` : "pending"}
        </span>
      </div>
      <div className="evaluation-grid">
        <div className="accuracy-list">
          <AccuracyRow name="Train" metrics={evaluation?.token_metrics.train} />
          <AccuracyRow name="Validation" metrics={evaluation?.token_metrics.validation} />
          <AccuracyRow name="Test" metrics={evaluation?.token_metrics.test} />
        </div>
        <div className="completion-grid">
          <CompletionSummary
            label="Validation pairs"
            metrics={evaluation?.held_out_completions.validation}
          />
          <CompletionSummary
            label="Test pairs"
            metrics={evaluation?.held_out_completions.test}
          />
        </div>
      </div>
    </section>
  );
}

function SamplesPanel({ cases }: { cases: CompletionCase[] }) {
  return (
    <section className="panel samples-panel">
      <div className="panel-heading">
        <div>
          <p className="eyebrow">Held-out prompts</p>
          <h2>Composed samples</h2>
        </div>
        <span className="quiet-label">{cases.length} cases</span>
      </div>
      {cases.length === 0 ? (
        <p className="empty-copy">Samples will appear after structured evaluation.</p>
      ) : (
        <div className="sample-list">
          {cases.slice(0, 6).map((sample) => (
            <article className="sample" key={`${sample.prompt}-${sample.generated_text}`}>
              <div>
                <small>prompt</small>
                <code>{sample.prompt}</code>
              </div>
              <div>
                <small>completion</small>
                <strong>{sample.generated_text}</strong>
              </div>
              <span className={sample.forced_meaning_preserved ? "pass" : "fail"}>
                {sample.forced_meaning_preserved ? "passes" : "review"}
              </span>
            </article>
          ))}
        </div>
      )}
    </section>
  );
}

function IdentityPanel({ manifest }: { manifest: ExperimentManifest }) {
  const rows = [
    ["Corpus", String(manifest.dataset.path ?? "—")],
    ["Attention heads", String(manifest.model.number_of_heads ?? "—")],
    ["Context length", String(manifest.model.maximum_sequence_length ?? "—")],
    ["Language", String(manifest.dataset.language ?? "—")],
    ["Blocks", String(manifest.model.number_of_blocks ?? "—")],
    ["Embedding", String(manifest.model.embedding_size ?? "—")],
    ["Batch size", String(manifest.training.batch_size ?? "—")],
    ["Learning rate", String(manifest.training.learning_rate ?? "—")],
    ["Seed", String(manifest.training.seed ?? "—")],
    ["Device", String(manifest.environment.device ?? "—")],
    ["PyTorch", String(manifest.environment.pytorch ?? "—")],
    ["Git revision", manifest.code.revision?.slice(0, 8) ?? "—"],
  ];
  return (
    <section className="panel identity-panel">
      <div className="panel-heading">
        <div>
          <p className="eyebrow">Reproducibility</p>
          <h2>Run identity</h2>
        </div>
        {manifest.code.dirty && <span className="dirty-label">dirty tree</span>}
      </div>
      <dl>
        {rows.map(([label, value]) => (
          <div key={label}>
            <dt>{label}</dt>
            <dd>{value}</dd>
          </div>
        ))}
      </dl>
    </section>
  );
}

function Dashboard({ snapshot }: { snapshot: ExperimentSnapshot }) {
  const { manifest } = snapshot;
  const latest = manifest.latest_metrics ?? snapshot.metrics.at(-1);
  const testMetrics = snapshot.evaluation?.token_metrics.test;
  const cases = useMemo(
    () => [
      ...(snapshot.evaluation?.held_out_completions.validation?.cases ?? []),
      ...(snapshot.evaluation?.held_out_completions.test?.cases ?? []),
    ],
    [snapshot.evaluation],
  );

  return (
    <main className="dashboard">
      <header className="run-header">
        <div>
          <div className="run-kicker">
            <span className={`status-pill ${manifest.status}`}>
              {statusLabel(manifest.status)}
            </span>
            <span>{manifest.run_id}</span>
          </div>
          <h1>{manifest.name}</h1>
          <p>
            How teaching shapes a language model. Updated {new Date(manifest.updated_at).toLocaleString()}.
          </p>
        </div>
      </header>

      {manifest.failure && <p className="panel run-notice" role="alert">{manifest.failure.message}</p>}
      {manifest.status === "running" && manifest.training.epochs && (
        <label className="run-progress">Training progress
          <progress value={latest?.epoch ?? 0} max={manifest.training.epochs} />
          <span>{latest?.epoch ?? 0} of {manifest.training.epochs} epochs</span>
        </label>
      )}
      <section className={latest?.peak_memory_bytes != null ? "metric-grid with-memory" : "metric-grid"} aria-label="Run summary">
        <MetricCard
          label="Epoch"
          value={latest ? `${latest.epoch}/${manifest.training.epochs ?? latest.epoch}` : "0"}
          note={`${formatInteger(latest?.step)} optimizer steps`}
        />
        <MetricCard
          label="Validation loss"
          value={formatLoss(latest?.validation_loss)}
          note={`train ${formatLoss(latest?.train_loss)}`}
        />
        <MetricCard
          label="Held-out accuracy"
          value={formatPercent(testMetrics?.accuracy)}
          note={testMetrics ? `${formatInteger(testMetrics.total_tokens)} test tokens` : "evaluation pending"}
        />
        <MetricCard
          label="Model size"
          value={formatInteger(manifest.model.parameter_count)}
          note={`${manifest.model.number_of_blocks ?? "—"} transformer blocks`}
        />
        <MetricCard
          label="Elapsed"
          value={formatDuration(latest?.elapsed_seconds)}
          note={
            latest?.tokens_per_second
              ? `${formatInteger(Math.round(latest.tokens_per_second))} tokens/s`
              : String(manifest.environment.device ?? "unknown device")
          }
        />
        {latest?.peak_memory_bytes != null && <MetricCard
          label="Peak GPU memory"
          value={`${formatInteger(Math.round(latest.peak_memory_bytes / 1048576))} MiB`}
          note={String(manifest.environment.gpu ?? manifest.environment.device ?? "CUDA")}
        />}
      </section>

      {manifest.status === "completed" && manifest.dataset.format === "assistant-reply" &&
        <PilotChat key={manifest.run_id} runId={manifest.run_id} />}
      <div className="dashboard-grid">
        <LossPanel snapshot={snapshot} />
        <EvaluationPanel snapshot={snapshot} />
        <SamplesPanel cases={cases} />
        <IdentityPanel manifest={manifest} />
      </div>
    </main>
  );
}

export default function App() {
  const [view, setView] = useState<"monitor" | "setup" | "editor">("monitor");
  const [setupVisited, setSetupVisited] = useState(false);
  const [editorVisited, setEditorVisited] = useState(false);
  const [experiments, setExperiments] = useState<ExperimentManifest[]>([]);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [snapshot, setSnapshot] = useState<ExperimentSnapshot | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let active = true;
    const load = async () => {
      try {
        const response = await fetchExperiments();
        if (!active) return;
        setExperiments(response.experiments);
        setSelectedRunId((current) => {
          if (current && response.experiments.some((item) => item.run_id === current)) {
            return current;
          }
          return response.experiments[0]?.run_id ?? null;
        });
        setError(null);
      } catch (caught) {
        if (active) setError(caught instanceof Error ? caught.message : "Unable to reach Lab API");
      } finally {
        if (active) setLoading(false);
      }
    };
    void load();
    const interval = window.setInterval(load, POLL_INTERVAL_MS);
    return () => {
      active = false;
      window.clearInterval(interval);
    };
  }, []);

  useEffect(() => {
    if (!selectedRunId) {
      setSnapshot(null);
      return;
    }
    let active = true;
    const load = async () => {
      try {
        const nextSnapshot = await fetchExperiment(selectedRunId);
        if (active) {
          setSnapshot(nextSnapshot);
          setError(null);
        }
      } catch (caught) {
        if (active) setError(caught instanceof Error ? caught.message : "Unable to load experiment");
      }
    };
    setSnapshot(null);
    void load();
    const interval = window.setInterval(load, POLL_INTERVAL_MS);
    return () => {
      active = false;
      window.clearInterval(interval);
    };
  }, [selectedRunId]);

  return (
    <div className="app-shell">
      <header className="app-header">
        <a className="brand" href="/" aria-label="Tiny Tongues Lab home">
          <span className="brand-mark">tt</span>
          <span>
            <strong>Tiny Tongues</strong>
            <small>research lab</small>
          </span>
        </a>
        <nav className="lab-nav" aria-label="Lab views">
          <button type="button" aria-pressed={view === "monitor"} onClick={() => setView("monitor")}>Monitor</button>
          <button type="button" aria-pressed={view === "setup"} onClick={() => {
            setSetupVisited(true);
            setView("setup");
          }}>Run setup</button>
          <button type="button" aria-pressed={view === "editor"} onClick={() => {
            setEditorVisited(true);
            setView("editor");
          }}>Dataset Editor</button>
        </nav>
        <div className="connection-state">
          <span className={error ? "connection-dot error" : "connection-dot"} />
          {error ? "API issue" : "Lab API"}
        </div>
      </header>

      <div className="workspace">
        <RunPicker
          experiments={experiments}
          selectedRunId={selectedRunId}
          onSelect={(runId) => { setSelectedRunId(runId); setView("monitor"); }}
        />
        {setupVisited && <div hidden={view !== "setup"}>
          <RunSetup runIds={experiments.map((run) => run.run_id)} />
        </div>}
        {editorVisited && <div hidden={view !== "editor"}><DatasetEditor /></div>}
        {view === "monitor" && (error && !snapshot ? (
          <main className="state-page">
            <p className="eyebrow">Connection problem</p>
            <h1>The experiment shelf is unavailable.</h1>
            <p>{error}</p>
            <code>.venv/bin/python -m tiny_tongues.serve_lab</code>
          </main>
        ) : loading || (selectedRunId && !snapshot) ? (
          <main className="state-page">
            <p className="eyebrow">Reading experiment files</p>
            <h1>Opening Tiny Tongues Lab…</h1>
          </main>
        ) : snapshot ? (
          <Dashboard snapshot={snapshot} />
        ) : (
          <main className="state-page">
            <p className="eyebrow">No runs yet</p>
            <h1>Train the first recorded experiment.</h1>
            <code>.venv/bin/python -m tiny_tongues.train_baseline --run-id baseline-001</code>
          </main>
        ))}
      </div>
    </div>
  );
}

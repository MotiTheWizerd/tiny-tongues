import { useEffect, useState } from "react";

type Example = { user: string; assistant: string; teacher?: string };
type Rejection = { row: number; user: string; reason: string; assistant?: string };
type Score = { correct: number; total: number; cases: {
  user: string; reply: string; expected: number; correct: boolean;
}[] };
type Pilot = {
  run_id: string;
  status: "preparing" | "training" | "scoring" | "completed" | "failed";
  rejected: Rejection[];
  answer_format?: "number-word" | "sentence";
  counts?: { train: number; validation: number; test: number };
  scores?: { validation: Score; test: Score };
  error?: string;
};

const LAST_PILOT = "tiny-tongues.last-addition-pilot";
const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "";

export default function AdditionPilot({ dataset }: {
  dataset?: { name: string; examples: Example[] };
}) {
  const [runId, setRunId] = useState(() => localStorage.getItem(LAST_PILOT));
  const [pilot, setPilot] = useState<Pilot | null>(null);
  const [epochs, setEpochs] = useState(15);
  const [numberOnly, setNumberOnly] = useState(false);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState("");
  const [rejected, setRejected] = useState<Rejection[]>([]);
  const processing = Boolean(runId && (!pilot || !["completed", "failed"].includes(pilot.status)));

  useEffect(() => {
    if (!runId || !processing) return;
    const controller = new AbortController();
    async function poll() {
      try {
        const response = await fetch(`${API_BASE}/api/pilots/${encodeURIComponent(runId!)}`, { signal: controller.signal });
        if (response.status === 404) {
          setRunId(null);
          localStorage.removeItem(LAST_PILOT);
          throw new Error("The previous pilot could not be found on this Lab backend.");
        }
        if (!response.ok) throw new Error("Could not read pilot status.");
        const next: Pilot = await response.json();
        if (!controller.signal.aborted) { setPilot(next); setError(""); }
      } catch (issue) {
        if (!controller.signal.aborted) setError(issue instanceof Error ? issue.message : "Could not read pilot status.");
      }
    }
    void poll();
    const timer = window.setInterval(poll, 2000);
    return () => { controller.abort(); window.clearInterval(timer); };
  }, [runId, processing]);

  async function startPilot() {
    if (!dataset) return;
    setStarting(true);
    setError("");
    setRejected([]);
    try {
      const response = await fetch(`${API_BASE}/api/pilots`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: dataset.name, examples: dataset.examples, epochs, number_only: numberOnly }),
      });
      const result = await response.json();
      if (!response.ok) {
        setRejected(result.detail?.rejected ?? []);
        throw new Error(typeof result.detail === "string" ? result.detail : result.detail?.message ?? "Check example lengths and pilot settings.");
      }
      setPilot(result);
      setRunId(result.run_id);
      localStorage.setItem(LAST_PILOT, result.run_id);
    } catch (issue) {
      setError(issue instanceof Error ? issue.message : "Could not start pilot.");
    } finally {
      setStarting(false);
    }
  }

  const skipped = rejected.length ? rejected : pilot?.rejected ?? [];
  return <section className="panel setup-section">
    <div className="panel-heading"><h2>Addition discovery pilot</h2></div>
    <p>Checks the active dataset, trains on one-arrival replies, and scores the first generated answer on fresh one-arrival and group-arrival questions.</p>
    <label className="editor-count">Pilot epochs<input type="number" min={1} max={100} value={epochs || ""} onChange={(event) => setEpochs(event.target.valueAsNumber)} /></label>
    <div className="editor-actions"><label>
      <input type="checkbox" checked={numberOnly} onChange={(event) => setNumberOnly(event.target.checked)} /> Number word only
    </label></div>
    <button type="button" disabled={!dataset || dataset.examples.length < 4 || starting || processing || !Number.isInteger(epochs) || epochs < 1 || epochs > 100} onClick={startPilot}>Run addition pilot</button>
    {!dataset || dataset.examples.length < 4 ? <p>Save at least four examples to the active dataset to enable the pilot.</p> : null}
    {pilot && <p role="status">{pilot.run_id} · {pilot.status}{pilot.answer_format === "number-word" && " · number word only"}{pilot.counts && ` · ${pilot.counts.train} train · ${pilot.counts.validation} validation · ${pilot.counts.test} group-arrival test`}</p>}
    {(error || pilot?.error) && <p role="alert">{error || pilot?.error}</p>}
    {skipped.length > 0 && <details><summary>{skipped.length} examples skipped by validation</summary><ul>{skipped.map((item) => <li key={item.row}>
      <strong>Row {item.row}: {item.reason}.</strong><br />
      Question: {item.user}
      {item.assistant !== undefined && <><br />Reply: {item.assistant}</>}
    </li>)}</ul></details>}
    {pilot?.scores && <>
      {([ ["Fresh one-arrival", pilot.scores.validation], ["Group arrivals", pilot.scores.test] ] as const).map(([label, score]) => (
        <details key={label}>
          <summary>{label}: {score.correct} of {score.total} correct</summary>
          <ul>{score.cases.map((item) => <li key={item.user}>{item.user} Expected {item.expected}. Model: {item.reply || "(empty reply)"} {item.correct ? "✓" : "✗"}</li>)}</ul>
        </details>
      ))}
    </>}
  </section>;
}

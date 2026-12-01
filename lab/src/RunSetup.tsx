import { useEffect, useState } from "react";
import { fetchDatasets, type Dataset } from "./api";

const fields = [
  { flag: "epochs", label: "Epochs", value: 5 },
  { flag: "batch-size", label: "Batch size", value: 16 },
  { flag: "learning-rate", label: "Learning rate", value: 0.003 },
  { flag: "seed", label: "Seed", value: 7 },
  { flag: "embedding-size", label: "Embedding width", value: 16 },
  { flag: "number-of-blocks", label: "Transformer blocks", value: 2 },
  { flag: "number-of-heads", label: "Attention heads", value: 1 },
  { flag: "expansion-factor", label: "Feed-forward expansion", value: 4 },
  { flag: "maximum-sequence-length", label: "Context length", value: 64 },
];

export default function RunSetup({ runIds }: { runIds: string[] }) {
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [path, setPath] = useState("");
  const [loadState, setLoadState] = useState("Loading datasets…");
  const [command, setCommand] = useState("");
  const [message, setMessage] = useState("");
  const dataset = datasets.find((item) => item.path === path);

  async function loadDatasets(signal?: AbortSignal) {
    setLoadState("Loading datasets…");
    try {
      const { datasets: available } = await fetchDatasets(signal);
      setDatasets(available);
      setPath((current) => available.some((item) => item.path === current)
        ? current : available[0]?.path ?? "");
      setLoadState(available.length ? "" : "No prepared corpora found under data/.");
    } catch (error) {
      if (!signal?.aborted) setLoadState(error instanceof Error ? error.message : "Unable to load datasets.");
    }
  }

  useEffect(() => {
    const controller = new AbortController();
    void loadDatasets(controller.signal);
    return () => controller.abort();
  }, []);

  return (
    <main className="dashboard setup">
      <header className="run-header"><div><h1>Prepare a run</h1><p>Choose a corpus, preview its training examples, and set up a new experiment.</p></div></header>
      <form onChange={() => { setCommand(""); setMessage(""); }} onSubmit={(event) => {
        event.preventDefault();
        const data = new FormData(event.currentTarget);
        const runId = String(data.get("run-id"));
        if (!dataset) return;
        if (Number(data.get("learning-rate")) <= 0) {
          setMessage("Learning rate must be greater than zero.");
          return;
        }
        if (runIds.includes(runId)) {
          setMessage("That run ID already exists. Choose a new ID.");
          return;
        }
        if (Number(data.get("embedding-size")) % Number(data.get("number-of-heads")) !== 0) {
          setMessage("Embedding width must be divisible by the number of attention heads.");
          return;
        }
        const powershell = data.get("shell") === "powershell";
        const quote = (value: string) => `'${powershell
          ? value.replace(/['‘’]/g, "$&$&")
          : value.replaceAll("'", "'\\''")}'`;
        const args = ["--corpus", quote(dataset.path), "--tokenizer", quote(String(data.get("tokenizer"))), "--run-id", quote(runId), "--device", String(data.get("device"))];
        for (const { flag } of fields) args.push(`--${flag}`, String(Number(data.get(flag))));
        const python = powershell ? ".\\.venv\\Scripts\\python.exe" : "./.venv/bin/python";
        setCommand(`${python} -m tiny_tongues.train_baseline ${args.join(" ")}`);
        setMessage("");
      }}>
        <section className="panel setup-section">
          <div className="panel-heading"><h2>Dataset</h2><button type="button" onClick={() => { setCommand(""); void loadDatasets(); }} disabled={loadState === "Loading datasets…"}>Reload datasets</button></div>
          <p>Put each prepared corpus in a folder under <code>data/</code> with its manifest and train, validation, and test JSONL files.</p>
          {loadState && <p role="status">{loadState}</p>}
          <label>Corpus<select value={path} onChange={(event) => setPath(event.target.value)} disabled={!datasets.length}>
            {!datasets.length && <option value="">Choose a corpus</option>}
            {datasets.map((item) => <option key={item.path} value={item.path}>{item.path}</option>)}
          </select></label>
          {dataset && <><p>{dataset.language} · {dataset.counts.train} train · {dataset.counts.validation} validation · {dataset.counts.test} test</p>
            <ul aria-label="Training examples">{dataset.samples.map((sample, index) => <li key={index}><code>{sample}</code></li>)}</ul></>}
        </section>
        <section className="panel setup-section">
          <div className="panel-heading"><h2>Training parameters</h2></div>
          <div className="setup-fields">
            <label>Run ID<input name="run-id" defaultValue="experiment-001" pattern="[A-Za-z0-9][A-Za-z0-9_.\-]*" required /></label>
            <label>Tokenizer path<input name="tokenizer" defaultValue="artifacts/tokenizer.json" required /></label>
            <label>Device<select name="device"><option value="auto">Auto</option><option value="cuda">CUDA</option><option value="cpu">CPU</option></select></label>
            {fields.map(({ flag, label, value }) => <label key={flag}>{label}<input name={flag} type="number" defaultValue={value} min={flag === "seed" ? 0 : flag === "learning-rate" ? undefined : 1} step={flag === "learning-rate" ? "any" : 1} required /></label>)}
            <label>Terminal<select name="shell"><option value="powershell">PowerShell</option><option value="bash">Bash</option></select></label>
          </div>
          <button type="submit" disabled={!dataset}>Generate training command</button>
          {command && <>
            <p>Run this from the project root. The run appears in Monitor once training initializes.</p>
            <textarea aria-label="Training command" value={command} readOnly rows={4} />
            <button type="button" onClick={async () => {
              try { await navigator.clipboard.writeText(command); setMessage("Command copied."); }
              catch { setMessage("Select the command text to copy it manually."); }
            }}>Copy command</button>
          </>}
          {message && <p role="status">{message}</p>}
        </section>
      </form>
    </main>
  );
}

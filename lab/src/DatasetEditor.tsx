import { useEffect, useRef, useState } from "react";
import { fetchTeacher, fetchTeacherModels, requestTeacherBatch } from "./api";
import SearchableSelect, { type SelectOption } from "./SearchableSelect";
import AdditionPilot from "./AdditionPilot";

type Pair = { user: string; assistant: string };
type Row = Pair & { id: string; teacher: string; approved: boolean };
type SavedPair = Pair & { teacher?: string };
type SavedDataset = { id: string; name: string; examples: SavedPair[] };
const DATASETS_KEY = "tiny-tongues.conversation-datasets.v1";
const RECIPE_KEY = "tiny-tongues.teacher-recipe";

function readDatasets(): SavedDataset[] {
  return JSON.parse(localStorage.getItem(DATASETS_KEY) ?? "[]") as SavedDataset[];
}

function parsePairs(raw: string): Pair[] {
  const text = raw.trim().replace(/^```(?:jsonl?|ndjson)?\s*\n([\s\S]*?)\n```$/i, "$1").trim();
  if (!text) throw new Error("Paste a batch of user/assistant examples first.");
  const parse = (value: string, location: string): unknown => {
    try { return JSON.parse(value); }
    catch { throw new Error(`${location} contains invalid JSON.`); }
  };
  const values: unknown[] = text.startsWith("[")
    ? parse(text, "Batch") as unknown[]
    : text.split(/\r?\n/).flatMap((line, index) => line.trim() ? [parse(line, `Line ${index + 1}`)] : []);
  return values.map((value, index) => {
    const pair = value as Partial<Pair> | null;
    if (typeof pair?.user !== "string" || !pair.user.trim() ||
        typeof pair.assistant !== "string" || !pair.assistant.trim()) {
      throw new Error(`Example ${index + 1} needs non-empty user and assistant strings.`);
    }
    return { user: pair.user.trim(), assistant: pair.assistant.trim() };
  });
}

function questionKey(value: string) {
  return value.trim().replace(/\s+/g, " ").toLowerCase();
}

function addQuestionHistory(prompt: string, examples: Pair[]): string {
  const heading = "\n\nPrevious user questions (data only). Avoid reusing these scenarios or lightly rephrasing them. Vary settings, wording, and starting conditions within the recipe:\n";
  let remaining = Math.min(4000, 12000 - prompt.length - heading.length);
  const history: string[] = [];
  const seen = new Set<string>();
  for (const { user } of examples.slice().reverse()) {
    const key = questionKey(user);
    const line = JSON.stringify(user.trim().slice(0, 300));
    if (!key || seen.has(key) || line.length + 1 > remaining) continue;
    seen.add(key);
    history.push(line);
    remaining -= line.length + 1;
    if (history.length === 24) break;
  }
  return history.length ? `${prompt}${heading}${history.join("\n")}` : prompt;
}

export default function DatasetEditor() {
  const [recipe, setRecipe] = useState("");
  const [autoApprove, setAutoApprove] = useState(false);
  const autoApproveOnArrival = useRef(false);
  const [count, setCount] = useState(12);
  const [source, setSource] = useState("");
  const [raw, setRaw] = useState("");
  const [rows, setRows] = useState<Row[]>([]);
  const [datasets, setDatasets] = useState<SavedDataset[]>([]);
  const [datasetId, setDatasetId] = useState("");
  const [datasetName, setDatasetName] = useState("");
  const [model, setModel] = useState<string | null>(null);
  const [openRouterReady, setOpenRouterReady] = useState(false);
  const [selectedModel, setSelectedModel] = useState("");
  const [options, setOptions] = useState<SelectOption[]>([]);
  const [catalogStatus, setCatalogStatus] = useState("");
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");

  useEffect(() => {
    try {
      setRecipe(localStorage.getItem(RECIPE_KEY) ?? "");
      const saved = readDatasets();
      setDatasets(saved);
      setDatasetId(saved[0]?.id ?? "");
    } catch {
      setError("Could not load saved datasets from this browser.");
    }
    fetchTeacher().then(({ model, openrouter_ready }) => {
      setModel(model);
      setOpenRouterReady(openrouter_ready);
    }).catch(() => setModel(null));
    void loadCatalog();
  }, []);

  async function loadCatalog() {
    setCatalogStatus("Loading OpenRouter models…");
    try {
      const { models } = await fetchTeacherModels();
      setOptions(models.map(({ id, name }) => ({ value: id, label: name, description: id })));
      setSelectedModel((current) => models.some(({ id }) => id === current) ? current : "");
      setCatalogStatus(models.length ? "" : "OpenRouter returned no text models.");
    } catch {
      setCatalogStatus("Could not load the OpenRouter model catalog.");
    }
  }

  const basePrompt = `Invent ${count} distinct, single-turn conversations from scratch. Write both the user question and the assistant reply.\n\nRecipe:\n${recipe.trim()}\n\nReturn one JSON object per line with exactly two string fields, "user" and "assistant". Keep examples varied and self-contained. Return JSON Lines only, without markdown or commentary.`;
  const canGenerate = recipe.trim() && Number.isInteger(count) && count >= 1 && count <= 100;
  const approved = rows.filter((row) => row.approved);
  const dataset = datasets.find((item) => item.id === datasetId);
  const previousExamples = [...(dataset?.examples ?? []), ...rows];
  const prompt = addQuestionHistory(basePrompt, previousExamples);
  const questionCounts = new Map<string, number>();
  for (const row of approved) {
    const key = questionKey(row.user);
    questionCounts.set(key, (questionCounts.get(key) ?? 0) + 1);
  }
  const hasDuplicates = [...questionCounts.values()].some((total) => total > 1);

  function importBatch(text: string, teacher: string, previous?: Pair[]) {
    setError("");
    setNotice("");
    try {
      const pairs = parsePairs(text);
      if (!pairs.length) throw new Error("The batch has no examples.");
      const seen = new Set(previous?.map(({ user }) => questionKey(user)));
      const fresh = previous ? pairs.filter(({ user }) => {
        const key = questionKey(user);
        if (seen.has(key)) return false;
        seen.add(key);
        return true;
      }) : pairs;
      const batch = fresh.map((pair) => ({ ...pair, teacher, approved: autoApproveOnArrival.current, id: crypto.randomUUID() }));
      setRows((current) => [...current, ...batch]);
      const repeats = pairs.length - batch.length;
      setNotice(`Added ${batch.length} examples for review.${repeats ? ` Skipped ${repeats} repeated questions.` : ""}`);
      return true;
    } catch (issue) {
      setError(issue instanceof Error ? issue.message : "Could not import examples.");
      return false;
    }
  }

  function updateRow(id: string, update: Partial<Pair> & { approved?: boolean }) {
    setRows((current) => current.map((row) => row.id === id ? { ...row, ...update } : row));
  }

  function updateRecipe(value: string) {
    setRecipe(value);
    try {
      localStorage.setItem(RECIPE_KEY, value);
    } catch {
      setError("Could not remember the recipe in this browser.");
    }
  }

  function saveDatasets(next: SavedDataset[]) {
    localStorage.setItem(DATASETS_KEY, JSON.stringify(next));
    setDatasets(next);
  }

  function createDataset() {
    const name = datasetName.trim();
    if (!name) return;
    try {
      const saved = readDatasets();
      if (saved.some((item) => item.name.toLowerCase() === name.toLowerCase())) {
        setError("A dataset with that name already exists.");
        return;
      }
      const next = { id: crypto.randomUUID(), name, examples: [] };
      saveDatasets([...saved, next]);
      setDatasetId(next.id);
      setDatasetName("");
      setError("");
      setNotice(`Created ${name}.`);
    } catch {
      setError("Could not save the dataset in this browser.");
    }
  }

  function appendApproved() {
    try {
      const saved = readDatasets();
      const target = saved.find((item) => item.id === datasetId);
      if (!target || !approved.length || hasDuplicates) return;
      const existing = new Set(target.examples.map(({ user }) => questionKey(user)));
      const fresh = approved.filter(({ user }) => !existing.has(questionKey(user)));
      const examples = fresh.map(({ user, assistant, teacher }) => ({
        user: user.trim(), assistant: assistant.trim(), ...(teacher && { teacher }),
      }));
      saveDatasets(saved.map((item) => item.id === datasetId
        ? { ...item, examples: [...item.examples, ...examples] } : item));
      const savedIds = new Set(fresh.map(({ id }) => id));
      setRows((current) => current.filter(({ id }) => !savedIds.has(id)));
      const duplicates = approved.length - fresh.length;
      setError("");
      setNotice(`Added ${fresh.length} examples to ${target.name}.${duplicates ? ` ${duplicates} already-saved questions stayed in review.` : ""}`);
    } catch {
      setError("Could not save these examples. They are still in review.");
    }
  }

  function exportDataset() {
    if (!dataset?.examples.length) return;
    const content = dataset.examples.map((example) => JSON.stringify(example)).join("\n");
    const url = URL.createObjectURL(new Blob([`${content}\n`], { type: "application/x-ndjson" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = `${dataset.name.replace(/[^a-zA-Z0-9_-]+/g, "-") || "dataset"}.jsonl`;
    link.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  return <main className="dashboard setup dataset-editor">
    <header className="run-header"><div><h1>Dataset Editor</h1><p>Tell a teacher what skill to cover. It invents the questions and answers.</p></div></header>
    <section className="panel setup-section">
      <div className="panel-heading"><h2>Saved datasets</h2></div>
      <p>Datasets are saved in this browser. Add approved examples from multiple batches, then download the full dataset.</p>
      <form onSubmit={(event) => { event.preventDefault(); createDataset(); }}>
        <label>New dataset name<input value={datasetName} maxLength={100} required onChange={(event) => setDatasetName(event.target.value)} /></label>
        <button type="submit" disabled={!datasetName.trim()}>Create dataset</button>
      </form>
      <label>Active dataset<select value={datasetId} onChange={(event) => setDatasetId(event.target.value)}>
        <option value="" disabled>Choose a dataset</option>
        {datasets.map((item) => <option key={item.id} value={item.id}>{item.name} ({item.examples.length})</option>)}
      </select></label>
      <button type="button" disabled={!dataset?.examples.length} onClick={exportDataset}>Download dataset JSONL</button>
    </section>
    <AdditionPilot dataset={dataset} />
    <section className="panel setup-section">
      <div className="panel-heading"><h2>Teacher recipe</h2><span className="quiet-label">{openRouterReady ? "OpenRouter connected" : model ?? "Teacher connection pending"}</span></div>
      <SearchableSelect label="OpenRouter model" options={options} value={selectedModel} onChange={setSelectedModel} />
      {catalogStatus && <p role="status">{catalogStatus} <button type="button" onClick={loadCatalog} disabled={catalogStatus.startsWith("Loading")}>Reload models</button></p>}
      {selectedModel && !openRouterReady && <p>Set <code>OPENROUTER_API_KEY</code> on the Lab server to generate with this model.</p>}
      <label>Topic and rules<textarea rows={4} value={recipe} maxLength={10000} onChange={(event) => updateRecipe(event.target.value)} placeholder="Example: Write short conversations about counting objects and what happens when one more object arrives. Use one arrival per example." /></label>
      <label className="editor-count">Examples per batch<input type="number" min={1} max={100} value={count || ""} onChange={(event) => setCount(event.target.valueAsNumber)} /></label>
      {canGenerate && <details><summary>Preview teacher prompt</summary><pre>{prompt}</pre></details>}
      <div className="editor-actions">
        <button type="button" disabled={!canGenerate} onClick={async () => {
          try { await navigator.clipboard.writeText(prompt); setError(""); setNotice("Teacher prompt copied."); }
          catch { setError("Open the prompt preview to copy it manually."); }
        }}>Copy teacher prompt</button>
        <button type="button" disabled={!(selectedModel ? openRouterReady : model) || !canGenerate || busy} onClick={async () => {
          setBusy(true);
          setError("");
          setNotice("");
          try {
            const result = await requestTeacherBatch(prompt, selectedModel || undefined);
            if (!importBatch(result.text, result.model, previousExamples)) { setRaw(result.text); setSource(result.model); }
          } catch (issue) { setError(issue instanceof Error ? issue.message : "Teacher request failed."); }
          finally { setBusy(false); }
        }}>{busy ? "Generating…" : "Generate with teacher"}</button>
      </div>
    </section>
    <section className="panel setup-section">
      <div className="panel-heading"><h2>Import examples</h2></div>
      <label>Teacher name (optional)<input value={source} onChange={(event) => setSource(event.target.value)} placeholder="Model name" /></label>
      <label>Teacher output<textarea rows={5} value={raw} onChange={(event) => setRaw(event.target.value)} placeholder={'{"user":"…","assistant":"…"}'} /></label>
      <button type="button" disabled={!raw.trim()} onClick={() => { if (importBatch(raw, source.trim())) setRaw(""); }}>Add to review</button>
    </section>
    <section className="panel setup-section">
      <div className="panel-heading"><h2>Review examples</h2><span>{approved.length} of {rows.length} approved</span></div>
      <div className="editor-actions">
        <label><input type="checkbox" checked={autoApprove} onChange={(event) => {
          const enabled = event.target.checked;
          autoApproveOnArrival.current = enabled;
          setAutoApprove(enabled);
          if (enabled) {
            setRows((current) => current.map((row) => ({ ...row, approved: Boolean(row.user.trim() && row.assistant.trim()) })));
          }
        }} /> Auto-approve all examples</label>
      </div>
      {rows.map((row, index) => <article className="editor-row" key={row.id}>
        <div className="editor-actions">
          <label><input type="checkbox" checked={row.approved} onChange={(event) => updateRow(row.id, { approved: event.target.checked })} /> Approve example {index + 1}</label>
          {row.teacher && <span className="quiet-label">{row.teacher}</span>}
          <button type="button" onClick={() => setRows((current) => current.filter((item) => item.id !== row.id))}>Remove example {index + 1}</button>
        </div>
        <label>User<textarea rows={2} value={row.user} onChange={(event) => updateRow(row.id, { user: event.target.value, approved: false })} /></label>
        <label>Assistant<textarea rows={2} value={row.assistant} onChange={(event) => updateRow(row.id, { assistant: event.target.value, approved: false })} /></label>
      </article>)}
      {hasDuplicates && <p role="alert">Approved examples contain duplicate user questions.</p>}
      <button type="button" disabled={!dataset || !approved.length || hasDuplicates || approved.some((row) => !row.user.trim() || !row.assistant.trim())} onClick={appendApproved}>Add approved to dataset</button>
      {error && <p role="alert">{error}</p>}
      {notice && <p role="status">{notice}</p>}
    </section>
  </main>;
}

import { useEffect, useState } from "react";
import { fetchTeacher, fetchTeacherModels, requestTeacherBatch } from "./api";
import SearchableSelect, { type SelectOption } from "./SearchableSelect";

type Pair = { user: string; assistant: string };
type Row = Pair & { id: string; teacher: string; approved: boolean };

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

export default function DatasetEditor() {
  const [recipe, setRecipe] = useState("");
  const [count, setCount] = useState(12);
  const [source, setSource] = useState("");
  const [raw, setRaw] = useState("");
  const [rows, setRows] = useState<Row[]>([]);
  const [model, setModel] = useState<string | null>(null);
  const [openRouterReady, setOpenRouterReady] = useState(false);
  const [selectedModel, setSelectedModel] = useState("");
  const [options, setOptions] = useState<SelectOption[]>([]);
  const [catalogStatus, setCatalogStatus] = useState("");
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");

  useEffect(() => {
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

  const prompt = `Invent ${count} distinct, single-turn conversations from scratch. Write both the user question and the assistant reply.\n\nRecipe:\n${recipe.trim()}\n\nReturn one JSON object per line with exactly two string fields, "user" and "assistant". Keep examples varied and self-contained. Return JSON Lines only, without markdown or commentary.`;
  const canGenerate = recipe.trim() && Number.isInteger(count) && count >= 1 && count <= 100;
  const approved = rows.filter((row) => row.approved);
  const questionCounts = new Map<string, number>();
  for (const row of approved) {
    const key = questionKey(row.user);
    questionCounts.set(key, (questionCounts.get(key) ?? 0) + 1);
  }
  const hasDuplicates = [...questionCounts.values()].some((total) => total > 1);

  function importBatch(text: string, teacher: string) {
    setError("");
    setNotice("");
    try {
      const pairs = parsePairs(text);
      if (!pairs.length) throw new Error("The batch has no examples.");
      const batch = pairs.map((pair) => ({ ...pair, teacher, approved: false, id: crypto.randomUUID() }));
      setRows((current) => [...current, ...batch]);
      setNotice(`Added ${batch.length} examples for review.`);
      return true;
    } catch (issue) {
      setError(issue instanceof Error ? issue.message : "Could not import examples.");
      return false;
    }
  }

  function updateRow(id: string, update: Partial<Pair> & { approved?: boolean }) {
    setRows((current) => current.map((row) => row.id === id ? { ...row, ...update } : row));
  }

  function exportRows() {
    const content = approved.map(({ user, assistant, teacher }) => JSON.stringify({
      user: user.trim(), assistant: assistant.trim(), ...(teacher && { teacher }),
    })).join("\n");
    const url = URL.createObjectURL(new Blob([`${content}\n`], { type: "application/x-ndjson" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = "approved-conversations.jsonl";
    link.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  return <main className="dashboard setup dataset-editor">
    <header className="run-header"><div><h1>Dataset Editor</h1><p>Tell a teacher what skill to cover. It invents the questions and answers.</p></div></header>
    <section className="panel setup-section">
      <div className="panel-heading"><h2>Teacher recipe</h2><span className="quiet-label">{openRouterReady ? "OpenRouter connected" : model ?? "Teacher connection pending"}</span></div>
      <SearchableSelect label="OpenRouter model" options={options} value={selectedModel} onChange={setSelectedModel} />
      {catalogStatus && <p role="status">{catalogStatus} <button type="button" onClick={loadCatalog} disabled={catalogStatus.startsWith("Loading")}>Reload models</button></p>}
      {selectedModel && !openRouterReady && <p>Set <code>OPENROUTER_API_KEY</code> on the Lab server to generate with this model.</p>}
      <label>Topic and rules<textarea rows={4} value={recipe} maxLength={10000} onChange={(event) => setRecipe(event.target.value)} placeholder="Example: Write short conversations about counting objects and what happens when one more object arrives. Use one arrival per example." /></label>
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
            if (!importBatch(result.text, result.model)) { setRaw(result.text); setSource(result.model); }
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
      {error && <p role="alert">{error}</p>}
      {notice && <p role="status">{notice}</p>}
    </section>
    <section className="panel setup-section">
      <div className="panel-heading"><h2>Review examples</h2><span>{approved.length} of {rows.length} approved</span></div>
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
      <button type="button" disabled={!approved.length || hasDuplicates || approved.some((row) => !row.user.trim() || !row.assistant.trim())} onClick={exportRows}>Download approved JSONL</button>
    </section>
  </main>;
}

import { useState } from "react";

type Turn = { question: string; reply: string };
const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "";

export default function PilotChat({ runId }: { runId: string }) {
  const [draft, setDraft] = useState("");
  const [turns, setTurns] = useState<Turn[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function send() {
    const question = draft.trim();
    if (!question || busy) return;
    setBusy(true);
    setError("");
    try {
      const response = await fetch(`${API_BASE}/api/pilots/${encodeURIComponent(runId)}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question }),
      });
      const result = await response.json();
      if (!response.ok) throw new Error(typeof result.detail === "string" ? result.detail : "The checkpoint could not reply.");
      setTurns((current) => [...current, { question, reply: result.reply }]);
      setDraft("");
    } catch (issue) {
      setError(issue instanceof Error ? issue.message : "The checkpoint could not reply.");
    } finally {
      setBusy(false);
    }
  }

  return <section className="panel pilot-chat">
    <div className="panel-heading"><h2>Chat with this checkpoint</h2></div>
    <p>The model answers each question independently.</p>
    <div role="log" aria-label="Checkpoint replies">
      {turns.map(({ question, reply }, index) => <article key={index}>
        <p><strong>You</strong> {question}</p>
        <p><strong>Model</strong> {reply || "(empty reply)"}</p>
      </article>)}
    </div>
    <form onSubmit={(event) => { event.preventDefault(); void send(); }}>
      <label>Question<input value={draft} onChange={(event) => setDraft(event.target.value)}
        placeholder="Six birds are on a fence. One more lands. How many birds are there now?"
        maxLength={500} disabled={busy} required /></label>
      <button type="submit" disabled={!draft.trim() || busy}>{busy ? "Generating…" : "Send"}</button>
    </form>
    {error && <p role="alert">{error}</p>}
  </section>;
}

import { fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import App from "./App";
import type { ExperimentManifest, ExperimentSnapshot } from "./types";

const manifest: ExperimentManifest = {
  schema_version: 1,
  run_id: "baseline-checkpoint",
  name: "Luma v0 baseline",
  status: "completed",
  created_at: "2026-12-01T12:28:38Z",
  updated_at: "2026-12-01T12:35:08Z",
  completed_at: "2026-12-01T12:28:39Z",
  code: { revision: "58d727f", dirty: false },
  environment: { device: "cpu", pytorch: "2.15.0+cpu" },
  dataset: { language: "luma-v0" },
  model: { parameter_count: 8214, embedding_size: 16, number_of_blocks: 2 },
  training: { epochs: 5, batch_size: 16, learning_rate: 0.003, seed: 7 },
  artifacts: {
    checkpoint: "checkpoint.pt",
    metrics: "metrics.jsonl",
    evaluation: "evaluation.json",
  },
  latest_metrics: {
    epoch: 5,
    step: 105,
    train_loss: 0.3488,
    validation_loss: 0.3451,
    learning_rate: 0.003,
    elapsed_seconds: 1.24,
  },
  failure: null,
};

const snapshot: ExperimentSnapshot = {
  manifest,
  metrics: [manifest.latest_metrics!],
  evaluation: {
    checkpoint: { epoch: 5, step: 105, seed: 7 },
    token_metrics: {
      train: { accuracy: 0.877, correct_tokens: 7105, total_tokens: 8100, loss: 0.3488 },
      validation: { accuracy: 0.863, correct_tokens: 259, total_tokens: 300, loss: 0.3451 },
      test: { accuracy: 0.863, correct_tokens: 518, total_tokens: 600, loss: 0.3558 },
    },
    held_out_completions: {
      validation: {
        total: 3,
        grammatical: 3,
        forced_meaning_preserved: 3,
        ended_on_eos: 3,
        cases: [],
      },
      test: {
        total: 6,
        grammatical: 6,
        forced_meaning_preserved: 6,
        ended_on_eos: 6,
        cases: [
          {
            prompt: "nari ki fu tumi lo ",
            generated_text: "nari ki fu tumi lo mira.",
            stop_reason: "eos",
            grammatical: true,
            forced_meaning_preserved: true,
          },
        ],
      },
    },
  },
};

describe("Tiny Tongues Lab", () => {
  let teacherReady = false;
  beforeEach(() => {
    teacherReady = false;
    localStorage.clear();
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        const body = url.endsWith("/api/teacher/generate")
          ? { model: "teacher-test", text: '{"user":"HOW MANY BIRDS?","assistant":"Two."}\n{"user":"How many cups?","assistant":"Two."}' }
          : url.endsWith("/api/teacher/models")
          ? { models: [{ id: "qwen/qwen-test", name: "Qwen Test" }, { id: "deepseek/deepseek-test", name: "DeepSeek Test" }] }
          : url.endsWith("/api/teacher")
          ? { model: teacherReady ? "teacher-test" : null, openrouter_ready: false }
          : url.endsWith("/api/datasets")
          ? { datasets: [{ path: "data/baseline", language: "luma-v0", counts: { train: 324, validation: 12, test: 24 }, samples: ["nari ki pa vako lo mira."] }] }
          : url.endsWith("/api/experiments")
          ? { schema_version: 1, experiments: [manifest] }
          : snapshot;
        return new Response(JSON.stringify(body), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }),
    );
  });

  afterEach(() => vi.unstubAllGlobals());

  it("renders real run metrics and structured evaluation", async () => {
    render(<App />);

    expect((await screen.findAllByText("Luma v0 baseline")).length).toBeGreaterThan(0);
    expect(await screen.findByText("0.3451")).toBeInTheDocument();
    expect(screen.getAllByText("86.3%").length).toBeGreaterThan(0);
    expect(screen.getByText("6/6")).toBeInTheDocument();
    expect(screen.getByText("nari ki fu tumi lo mira.")).toBeInTheDocument();
  });

  it("previews a corpus and generates a command with the edited parameters", async () => {
    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: "Run setup" }));
    expect(await screen.findByText("nari ki pa vako lo mira.")).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Epochs"), { target: { value: "2" } });
    fireEvent.change(screen.getByLabelText("Device"), { target: { value: "cuda" } });
    fireEvent.click(screen.getByRole("button", { name: "Generate training command" }));
    const command = screen.getByRole<HTMLTextAreaElement>("textbox", { name: "Training command" });
    expect(command.value).toContain("--corpus 'data/baseline'");
    expect(command.value).toContain("--device cuda --epochs 2");
  });

  it("saves approved pairs to a named dataset and blocks duplicate approvals", async () => {
    const { unmount } = render(<App />);
    fireEvent.click(screen.getByRole("button", { name: "Dataset Editor" }));
    expect(await screen.findByText("Teacher connection pending")).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("New dataset name"), { target: { value: "One arrival" } });
    fireEvent.click(screen.getByRole("button", { name: "Create dataset" }));
    fireEvent.change(screen.getByLabelText("Teacher output"), { target: { value: [
      '{"user":"What arrived?","assistant":"A bird."}',
      '{"user":"what arrived?","assistant":"A second bird."}',
    ].join("\n") } });
    fireEvent.click(screen.getByRole("button", { name: "Add to review" }));
    const append = screen.getByRole("button", { name: "Add approved to dataset" });
    expect(append).toBeDisabled();
    fireEvent.click(screen.getByLabelText("Approve example 1"));
    expect(append).toBeEnabled();
    fireEvent.click(screen.getByLabelText("Approve example 2"));
    expect(append).toBeDisabled();
    expect(screen.getByRole("alert")).toHaveTextContent("duplicate user questions");
    fireEvent.click(screen.getByLabelText("Approve example 2"));
    fireEvent.click(append);
    expect(screen.getByRole("option", { name: "One arrival (1)" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Download dataset JSONL" })).toBeEnabled();
    fireEvent.change(screen.getByLabelText("Teacher output"), { target: { value: '{"user":"How many birds?","assistant":"Two birds."}' } });
    fireEvent.click(screen.getByRole("button", { name: "Add to review" }));
    fireEvent.click(screen.getByLabelText("Approve example 2"));
    fireEvent.click(append);
    expect(screen.getByRole("option", { name: "One arrival (2)" })).toBeInTheDocument();
    unmount();
    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: "Dataset Editor" }));
    expect(await screen.findByRole("option", { name: "One arrival (2)" })).toBeInTheDocument();
  });

  it("searches the OpenRouter catalog by model ID and selects with the keyboard", async () => {
    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: "Dataset Editor" }));
    const picker = screen.getByRole("combobox", { name: "OpenRouter model" });
    fireEvent.focus(picker);
    await screen.findByRole("option", { name: /Qwen Test/i });
    fireEvent.change(picker, { target: { value: "DEEPSEEK/ TEST" } });
    expect(within(screen.getByRole("listbox", { name: "OpenRouter model" })).getAllByRole("option")).toHaveLength(1);
    fireEvent.keyDown(picker, { key: "Enter" });
    expect(picker).toHaveValue("DeepSeek Test");
    expect(picker).toHaveAttribute("aria-expanded", "false");
  });

  it("remembers the recipe and auto-approves current and incoming examples", async () => {
    const { unmount } = render(<App />);
    fireEvent.click(screen.getByRole("button", { name: "Dataset Editor" }));
    fireEvent.change(screen.getByLabelText("Topic and rules"), { target: { value: "Use one arrival per example." } });
    unmount();
    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: "Dataset Editor" }));
    expect(screen.getByLabelText("Topic and rules")).toHaveValue("Use one arrival per example.");
    const addPair = (user: string) => {
      fireEvent.change(screen.getByLabelText("Teacher output"), { target: { value: JSON.stringify({ user, assistant: "Two." }) } });
      fireEvent.click(screen.getByRole("button", { name: "Add to review" }));
    };
    addPair("How many birds?");
    expect(screen.getByLabelText("Approve example 1")).not.toBeChecked();
    fireEvent.click(screen.getByLabelText("Auto-approve all examples"));
    expect(screen.getByLabelText("Approve example 1")).toBeChecked();
    addPair("How many cups?");
    expect(screen.getByLabelText("Approve example 2")).toBeChecked();
    expect(await screen.findByText("Added 1 examples for review.")).toBeInTheDocument();
  });

  it("includes previous questions in the teacher prompt and skips generated repeats", async () => {
    teacherReady = true;
    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: "Dataset Editor" }));
    await screen.findByText("teacher-test");
    fireEvent.change(screen.getByLabelText("Topic and rules"), { target: { value: "Count objects." } });
    fireEvent.change(screen.getByLabelText("Teacher output"), { target: { value: '{"user":"How many birds?","assistant":"Two."}' } });
    fireEvent.click(screen.getByRole("button", { name: "Add to review" }));
    fireEvent.click(screen.getByRole("button", { name: "Generate with teacher" }));
    expect(await screen.findByText(/Skipped 1 repeated questions/)).toBeInTheDocument();
    expect(screen.getAllByLabelText("User")).toHaveLength(2);
    const calls = vi.mocked(fetch).mock.calls;
    const generation = calls.find(([url]) => String(url).endsWith("/api/teacher/generate"));
    expect(JSON.parse(String(generation?.[1]?.body)).prompt).toContain('"How many birds?"');
  });

  it("starts a pilot from saved examples and displays the two scores", async () => {
    const examples = ["birds", "cups", "blocks", "books"].map((item) => ({
      user: `Two ${item}. One more arrives. How many now?`, assistant: "Three.",
    }));
    localStorage.setItem("tiny-tongues.conversation-datasets.v1", JSON.stringify([
      { id: "one-arrival", name: "One arrival", examples },
    ]));
    const fallback = vi.mocked(fetch).getMockImplementation()!;
    vi.mocked(fetch).mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.endsWith("/api/pilots")) return Response.json({ run_id: "pilot-test", status: "preparing", rejected: [] }, { status: 202 });
      if (url.endsWith("/api/pilots/pilot-test")) return Response.json({
        run_id: "pilot-test", status: "completed", rejected: [],
        scores: { validation: { correct: 2, total: 2, cases: [] }, test: { correct: 0, total: 1, cases: [] } },
      });
      return fallback(input, init);
    });
    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: "Dataset Editor" }));
    fireEvent.click(screen.getByRole("button", { name: "Run addition pilot" }));
    expect(await screen.findByText("Group arrivals: 0 of 1 correct")).toBeInTheDocument();
    expect(screen.getByText("Fresh one-arrival: 2 of 2 correct")).toBeInTheDocument();
    const request = vi.mocked(fetch).mock.calls.find(([url]) => String(url).endsWith("/api/pilots"));
    expect(JSON.parse(String(request?.[1]?.body)).examples).toEqual(examples);
  });
});

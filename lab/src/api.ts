import type { ExperimentListResponse, ExperimentSnapshot } from "./types";

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? "";

export interface Dataset {
  path: string;
  language: string;
  counts: Record<"train" | "validation" | "test", number>;
  samples: string[];
}

async function getJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, { signal });
  if (!response.ok) {
    throw new Error(`Lab API returned ${response.status} for ${path}`);
  }
  return (await response.json()) as T;
}

export function fetchExperiments(signal?: AbortSignal) {
  return getJson<ExperimentListResponse>("/api/experiments", signal);
}

export function fetchDatasets(signal?: AbortSignal) {
  return getJson<{ datasets: Dataset[] }>("/api/datasets", signal);
}

export function fetchTeacher() {
  return getJson<{ model: string | null; openrouter_ready: boolean }>("/api/teacher");
}

export function fetchTeacherModels() {
  return getJson<{ models: { id: string; name: string }[] }>("/api/teacher/models");
}

export async function requestTeacherBatch(prompt: string, model?: string) {
  const response = await fetch(`${API_BASE_URL}/api/teacher/generate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prompt, model }),
  });
  if (!response.ok) throw new Error(`Teacher request failed (${response.status}).`);
  return (await response.json()) as { model: string; text: string };
}

export function fetchExperiment(runId: string, signal?: AbortSignal) {
  return getJson<ExperimentSnapshot>(
    `/api/experiments/${encodeURIComponent(runId)}`,
    signal,
  );
}

export type JsonRecord = Record<string, unknown>;

export interface EpochMetrics {
  epoch: number;
  step: number;
  train_loss: number;
  validation_loss: number;
  learning_rate: number;
  elapsed_seconds: number;
  tokens_processed?: number;
  tokens_per_second?: number;
  peak_memory_bytes?: number | null;
}

export interface ExperimentManifest {
  schema_version: number;
  run_id: string;
  name: string;
  status: "running" | "completed" | "failed" | "interrupted";
  created_at: string;
  updated_at: string;
  completed_at: string | null;
  code: {
    revision?: string | null;
    dirty?: boolean | null;
  };
  environment: JsonRecord;
  dataset: JsonRecord & {
    language?: string;
    counts?: Record<string, number>;
  };
  model: JsonRecord & {
    parameter_count?: number;
    embedding_size?: number;
    number_of_blocks?: number;
  };
  training: JsonRecord & {
    epochs?: number;
    batch_size?: number;
    learning_rate?: number;
    seed?: number;
  };
  artifacts: Record<string, string>;
  latest_metrics: EpochMetrics | null;
  failure: { type: string; message: string } | null;
}

export interface TokenMetrics {
  accuracy: number;
  correct_tokens: number;
  loss: number;
  total_tokens: number;
}

export interface CompletionCase {
  prompt: string;
  generated_text: string;
  stop_reason: string;
  grammatical: boolean;
  forced_meaning_preserved: boolean;
}

export interface CompletionMetrics {
  total: number;
  grammatical: number;
  forced_meaning_preserved: number;
  ended_on_eos: number;
  cases: CompletionCase[];
}

export interface EvaluationReport {
  checkpoint: {
    epoch: number;
    step: number;
    seed: number;
  };
  token_metrics: Record<string, TokenMetrics>;
  held_out_completions: Record<string, CompletionMetrics>;
}

export interface ExperimentSnapshot {
  manifest: ExperimentManifest;
  metrics: EpochMetrics[];
  evaluation: EvaluationReport | null;
}

export interface ExperimentListResponse {
  schema_version: number;
  experiments: ExperimentManifest[];
}

export type ModelKind = "rnn" | "lstm";
export const KINDS: ModelKind[] = ["rnn", "lstm"];
export const CLASS_LABELS = ["Negative", "Neutral", "Positive"] as const;

export interface EpochRow {
  epoch: number;
  loss: number;
  accuracy: number;
  val_loss: number;
  val_accuracy: number;
  val_macro_f1: number;
  seconds: number;
}

export interface TestResult {
  accuracy: number;
  macro_f1: number;
  per_class: Record<string, { precision: number; recall: number; f1: number; support: number }>;
  confusion_matrix: number[][];
  by_length: { bucket: string; n: number; accuracy: number | null; macro_f1: number | null }[];
}

export interface ModelResult {
  kind: ModelKind;
  name: string;
  params: number;
  recurrent_params: number;
  epochs_run: number;
  best_epoch: number;
  best_val_macro_f1: number;
  train_seconds: number;
  history: EpochRow[];
  onnx_check: { max_abs_diff: number; argmax_agreement: number };
  latency_ms_per_review: number;
  onnx_kb: number;
  test: TestResult;
  /** the test reviews' titles alone: a short-text test */
  test_titles?: TestResult;
}

export interface SplitCounts {
  total: number;
  negative: number;
  neutral: number;
  positive: number;
}

export interface PartBMetrics {
  created: string;
  dataset: {
    source: string;
    total: number;
    splits: Record<"train" | "val" | "test", SplitCounts>;
    words_per_review: { median: number; p95: number; max: number };
    ratings: Record<string, number>;
  };
  classes: string[];
  settings: {
    vocab_size: number;
    max_len: number;
    embed_dim: number;
    units: number;
    dropout: number;
    learning_rate: number;
    batch_size: number;
    max_epochs: number;
    patience: number;
    test_oov_rate: number;
    class_weights: Record<string, number>;
  };
  models: Record<ModelKind, ModelResult>;
  comparison: {
    winner: ModelKind;
    macro_f1_gain: number;
    accuracy_gain: number;
    both_right: number;
    only_lstm_right: number;
    only_rnn_right: number;
    both_wrong: number;
  };
}

export interface Example {
  id: number;
  rating: number;
  label: string;
  text: string;
  why: string;
  probs: Record<ModelKind, number[]>;
}

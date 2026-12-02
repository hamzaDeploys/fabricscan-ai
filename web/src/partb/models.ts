/**
 * Loads the Part B vocabulary and both ONNX models (Simple RNN, LSTM) with onnxruntime-web and runs them.
 * Input "tokens" int32 [batch, 128], output "probs" float32 [batch, 3] (negative, neutral, positive).
 */
import * as ort from "onnxruntime-web/wasm";

import { PART_B_FILES } from "../config/partb";
import { Encoder, tokenize, type Vocab } from "./text";
import type { ModelKind } from "./types";

export interface Analysis {
  tokens: string[];
  ids: number[]; // before truncation
  truncated: boolean;
  /** final prediction per model */
  probs: Record<ModelKind, Float32Array>;
  /** score after each word (P(positive) - P(negative)), one entry per kept token */
  trace: Record<ModelKind, number[]>;
  ms: Record<ModelKind, number>;
}

interface Loaded {
  encoder: Encoder;
  sessions: Record<ModelKind, ort.InferenceSession>;
}

let loading: Promise<Loaded> | null = null;

export async function fetchJson<T>(url: string): Promise<T> {
  const res = await fetch(url, { cache: "no-cache" });
  if (!res.ok) throw new Error(`Could not load ${url} (HTTP ${res.status})`);
  return (await res.json()) as T;
}

export function loadModels(): Promise<Loaded> {
  if (!loading) {
    loading = (async () => {
      ort.env.wasm.numThreads = 1; // see src/lib/model.ts: worker threads crash in the bundled build
      const opts: ort.InferenceSession.SessionOptions = { executionProviders: ["wasm"], graphOptimizationLevel: "all" };
      const [vocab, rnn, lstm] = await Promise.all([
        fetchJson<Vocab>(PART_B_FILES.vocab),
        ort.InferenceSession.create(PART_B_FILES.rnn, opts),
        ort.InferenceSession.create(PART_B_FILES.lstm, opts),
      ]);
      return { encoder: new Encoder(vocab), sessions: { rnn, lstm } };
    })().catch((err: unknown) => {
      loading = null;
      throw err;
    });
  }
  return loading;
}

async function run(session: ort.InferenceSession, rows: Int32Array[], maxLen: number): Promise<Float32Array> {
  const data = new Int32Array(rows.length * maxLen);
  rows.forEach((r, i) => data.set(r, i * maxLen));
  const out = await session.run({ tokens: new ort.Tensor("int32", data, [rows.length, maxLen]) });
  return out.probs.data as Float32Array;
}

/** Runs both models on the text and on every prefix of it (word 1, words 1-2, ...) in one batch per model. */
export async function analyze(text: string): Promise<Analysis | null> {
  const { encoder, sessions } = await loadModels();
  const tokens = tokenize(text);
  if (tokens.length === 0) return null;
  const ids = encoder.ids(tokens);
  const kept = ids.slice(0, encoder.maxLen);
  const rows = kept.map((_, i) => encoder.pad(kept.slice(0, i + 1)));
  const result: Analysis = {
    tokens,
    ids,
    truncated: ids.length > encoder.maxLen,
    probs: {} as Record<ModelKind, Float32Array>,
    trace: {} as Record<ModelKind, number[]>,
    ms: {} as Record<ModelKind, number>,
  };
  for (const kind of ["rnn", "lstm"] as ModelKind[]) {
    const t0 = performance.now();
    const probs = await run(sessions[kind], rows, encoder.maxLen);
    result.ms[kind] = performance.now() - t0;
    const n = rows.length;
    result.probs[kind] = probs.slice((n - 1) * 3, n * 3);
    result.trace[kind] = rows.map((_, i) => probs[i * 3 + 2] - probs[i * 3]);
  }
  return result;
}

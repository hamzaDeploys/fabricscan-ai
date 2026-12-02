import { createContext, useContext, useEffect, useState, type ReactNode } from "react";

import { PART_B_FILES } from "../config/partb";
import { fetchJson } from "./models";
import type { Example, ModelKind, PartBMetrics } from "./types";

interface PartBData {
  metrics: PartBMetrics | null;
  examples: Example[];
  error: string | null;
}

const Ctx = createContext<PartBData>({ metrics: null, examples: [], error: null });

/** metrics.json + examples.json, loaded once for the whole page. */
export function PartBDataProvider({ children }: { children: ReactNode }) {
  const [data, setData] = useState<PartBData>({ metrics: null, examples: [], error: null });
  useEffect(() => {
    Promise.all([fetchJson<PartBMetrics>(PART_B_FILES.metrics), fetchJson<Example[]>(PART_B_FILES.examples)])
      .then(([metrics, examples]) => setData({ metrics, examples, error: null }))
      .catch((err: unknown) => setData((d) => ({ ...d, error: err instanceof Error ? err.message : String(err) })));
  }, []);
  return <Ctx.Provider value={data}>{children}</Ctx.Provider>;
}

export const usePartBData = () => useContext(Ctx);

/** One colour per model in every chart (same as the Python figures). */
export const MODEL_COLOR: Record<ModelKind, string> = { rnn: "var(--chart-2)", lstm: "var(--chart-1)" };
export const MODEL_NAME: Record<ModelKind, string> = { rnn: "Simple RNN", lstm: "LSTM" };
/** Status colours for the three classes; a text label always accompanies them. */
export const CLASS_COLOR = ["var(--sev-high)", "var(--muted)", "var(--sev-none)"] as const;
export const CLASS_INK = ["var(--sev-high-ink)", "var(--ink-2)", "var(--sev-none-ink)"] as const;

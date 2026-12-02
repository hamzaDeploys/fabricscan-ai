import { CircleAlert, Loader2, Sparkles, Star } from "lucide-react";
import { motion } from "motion/react";
import { useCallback, useEffect, useRef, useState } from "react";

import { SectionHeader } from "../../components/layout/SectionHeader";
import { fmtMs, pct } from "../../lib/format";
import { Legend, LineChart, ProbBars } from "../charts";
import { CLASS_INK, MODEL_COLOR, MODEL_NAME, usePartBData } from "../data";
import { analyze, loadModels, type Analysis } from "../models";
import { CLASS_LABELS, KINDS, type Example } from "../types";

const MAX_CHARS = 1500;
const LABEL_INDEX: Record<string, number> = { negative: 0, neutral: 1, positive: 2 };

const argmax = (p: ArrayLike<number>) => {
  let b = 0;
  for (let i = 1; i < p.length; i++) if (p[i] > p[b]) b = i;
  return b;
};

function ModelResultCard({ kind, a }: { kind: (typeof KINDS)[number]; a: Analysis }) {
  const probs = a.probs[kind];
  const k = argmax(probs);
  return (
    <div className="card p-5" data-testid={`result-${kind}`}>
      <div className="flex items-center justify-between gap-3">
        <p className="flex items-center gap-2 font-display font-semibold text-ink">
          <span className="size-2.5 rounded-sm" style={{ background: MODEL_COLOR[kind] }} aria-hidden="true" />
          {MODEL_NAME[kind]}
        </p>
        <span className="text-xs text-muted tabular-nums">{fmtMs(a.ms[kind])}</span>
      </div>
      <p className="mt-3 font-display text-2xl font-bold" style={{ color: CLASS_INK[k] }} data-testid={`label-${kind}`}>
        {CLASS_LABELS[k]} <span className="text-base font-semibold text-ink-2 tabular-nums">{pct(probs[k])}</span>
      </p>
      <div className="mt-4">
        <ProbBars probs={probs} />
      </div>
    </div>
  );
}

function Tokens({ a, oovId }: { a: Analysis; oovId: number }) {
  return (
    <div>
      <p className="text-sm text-ink-2">
        <strong className="text-ink">{Math.min(a.tokens.length, 128)}</strong> words read
        {a.truncated && " (only the first 128 are used)"} ·{" "}
        <span className="text-muted">unknown words are dashed: they were too rare in the training reviews to get their own embedding</span>
      </p>
      <ul className="mt-3 flex max-h-40 flex-wrap gap-1.5 overflow-y-auto" aria-label="Tokens the models read">
        {a.tokens.map((t, i) => {
          const unknown = a.ids[i] === oovId;
          return (
            <li
              key={i}
              className={`rounded-md px-1.5 py-0.5 font-mono text-xs ${unknown ? "border border-dashed border-line text-muted" : "bg-surface-3 text-ink"} ${i >= 128 ? "opacity-40" : ""}`}
              title={unknown ? "unknown word (id 1)" : `id ${a.ids[i]}`}
            >
              {t}
            </li>
          );
        })}
      </ul>
    </div>
  );
}

export function TryIt() {
  const { examples } = usePartBData();
  const [text, setText] = useState("");
  const [active, setActive] = useState<Example | null>(null);
  const [result, setResult] = useState<Analysis | null>(null);
  const [state, setState] = useState<"idle" | "loading" | "ready" | "error">("idle");
  const [error, setError] = useState<string | null>(null);
  const run = useRef(0);

  const warmUp = useCallback(() => {
    if (state !== "idle") return;
    setState("loading");
    loadModels()
      .then(() => setState("ready"))
      .catch((err: unknown) => {
        setState("error");
        setError(`The models could not be loaded: ${err instanceof Error ? err.message : String(err)}`);
      });
  }, [state]);

  // Analyse while typing (debounced) once the models are ready.
  useEffect(() => {
    if (state !== "ready") return;
    const id = ++run.current;
    const timer = window.setTimeout(() => {
      analyze(text)
        .then((r) => id === run.current && setResult(r))
        .catch((err: unknown) => id === run.current && setError(err instanceof Error ? err.message : String(err)));
    }, 250);
    return () => window.clearTimeout(timer);
  }, [text, state]);

  const pick = (ex: Example) => {
    warmUp();
    setActive(ex);
    setText(ex.text);
  };

  const truth = active && active.text === text ? active : null;
  const oovId = 1;

  return (
    <section id="try" className="scroll-mt-20 py-20 sm:py-24">
      <motion.div className="container-page" onViewportEnter={warmUp} viewport={{ once: true, margin: "200px" }}>
        <SectionHeader eyebrow="Live demo" title="Type a review, both models answer">
          Write any short clothing review in English, or pick a real review from the test set. The models run on your device with ONNX Runtime Web; nothing
          is uploaded.
        </SectionHeader>

        <div className="mt-10 grid gap-6 lg:grid-cols-[1.1fr_1fr]">
          <div className="card p-5 sm:p-6">
            <label htmlFor="review" className="text-sm font-semibold text-ink">
              Review text
            </label>
            <textarea
              id="review"
              data-testid="review-input"
              value={text}
              maxLength={MAX_CHARS}
              onFocus={warmUp}
              onChange={(e) => setText(e.target.value)}
              rows={6}
              placeholder="e.g. Love the colour, but the fabric is thin and it shrank after one wash."
              className="mt-2 block w-full resize-y rounded-xl border border-line bg-surface p-3 text-base text-ink placeholder:text-muted focus:border-brand focus:outline-none"
            />
            <div className="mt-2 flex items-center justify-between text-xs text-muted">
              <span aria-live="polite" data-testid="model-state">
                {state === "loading" && (
                  <span className="inline-flex items-center gap-1.5">
                    <Loader2 className="size-3.5 animate-spin" aria-hidden="true" /> Loading both models…
                  </span>
                )}
                {state === "ready" && "Models ready: results update as you type"}
                {state === "idle" && "The models load when you start"}
              </span>
              <span className="tabular-nums">
                {text.length}/{MAX_CHARS}
              </span>
            </div>

            {examples.length > 0 && (
              <div className="mt-5">
                <p className="text-sm font-semibold text-ink">Real reviews from the test set</p>
                <ul className="mt-2 flex flex-wrap gap-2">
                  {examples.map((ex, i) => (
                    <li key={ex.id}>
                      <button
                        type="button"
                        onClick={() => pick(ex)}
                        data-testid={`example-${i}`}
                        className={`chip cursor-pointer transition-colors hover:border-brand/60 hover:text-ink ${active?.id === ex.id ? "border-brand/70 text-ink" : ""}`}
                        title={ex.text}
                      >
                        <span className="size-2 rounded-full" style={{ background: `var(--${ex.label === "negative" ? "sev-high" : ex.label === "positive" ? "sev-none" : "muted"})` }} aria-hidden="true" />
                        {ex.rating}★ · {ex.why.replace("both models agree: ", "")}
                      </button>
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>

          <div className="space-y-4" aria-live="polite">
            {error && (
              <p className="card flex items-start gap-2 border-[var(--sev-high)] p-4 text-sm text-ink" role="alert">
                <CircleAlert className="mt-0.5 size-4 shrink-0 text-[var(--sev-high-ink)]" aria-hidden="true" /> {error}
              </p>
            )}
            {result ? (
              <>
                {truth && (
                  <p className="flex flex-wrap items-center gap-2 text-sm text-ink-2" data-testid="true-label">
                    <Star className="size-4 text-[var(--sev-low)]" aria-hidden="true" />
                    The customer gave {truth.rating} star{truth.rating > 1 ? "s" : ""}, so the true label is{" "}
                    <strong style={{ color: CLASS_INK[LABEL_INDEX[truth.label]] }}>{CLASS_LABELS[LABEL_INDEX[truth.label]]}</strong>
                  </p>
                )}
                <div className="grid gap-4 sm:grid-cols-2">
                  {KINDS.map((k) => (
                    <ModelResultCard key={k} kind={k} a={result} />
                  ))}
                </div>
                <p className="text-sm text-ink-2" data-testid="agreement">
                  {argmax(result.probs.rnn) === argmax(result.probs.lstm) ? "Both models agree." : "The two models disagree on this review."}
                </p>
              </>
            ) : (
              <div className="card flex min-h-56 flex-col items-center justify-center gap-3 p-6 text-center text-ink-2">
                <Sparkles className="size-6 text-brand" aria-hidden="true" />
                <p className="max-w-xs text-sm">Start typing or pick a real review. Both predictions will appear here.</p>
              </div>
            )}
          </div>
        </div>

        {result && (
          <div className="mt-6 grid gap-6 lg:grid-cols-[1.4fr_1fr]">
            <div className="card p-5 sm:p-6">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <h3 className="font-display text-lg font-semibold text-ink">How the opinion changes while reading</h3>
                <Legend items={KINDS.map((k) => ({ label: MODEL_NAME[k], color: MODEL_COLOR[k] }))} />
              </div>
              <p className="mt-1 text-sm text-ink-2">
                After every word, each model's P(Positive) minus P(Negative). Above 0 leans positive, below 0 leans negative. A recurrent network carries a
                memory from word to word; this line shows that memory at work.
              </p>
              <div className="mt-4" data-testid="reading-chart">
                <LineChart
                  series={KINDS.map((k) => ({ label: MODEL_NAME[k], color: MODEL_COLOR[k], values: result.trace[k] }))}
                  xLabels={result.tokens.slice(0, 128).map((t, i) => `word ${i + 1}: “${t}”`)}
                  yMin={-1}
                  yMax={1}
                  yTicks={[-1, -0.5, 0, 0.5, 1]}
                  fmt={(v) => (v > 0 ? `+${v.toFixed(2)}` : v.toFixed(2))}
                  zeroLine
                  xTitle="words read →"
                  ariaLabel="Sentiment score of both models after each word of the review"
                />
              </div>
            </div>
            <div className="card p-5 sm:p-6">
              <h3 className="font-display text-lg font-semibold text-ink">What the models actually see</h3>
              <div className="mt-3">
                <Tokens a={result} oovId={oovId} />
              </div>
            </div>
          </div>
        )}
      </motion.div>
    </section>
  );
}

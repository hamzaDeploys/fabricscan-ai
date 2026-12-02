import { ArrowDown, BarChart3, MessageSquareText } from "lucide-react";
import { motion } from "motion/react";

import { useVideoLink } from "../../components/layout/VideoDialog";
import { YouTubeIcon } from "../../components/layout/icons";
import { PART_B } from "../../config/partb";
import { pct } from "../../lib/format";
import { MODEL_COLOR, usePartBData } from "../data";
import { KINDS } from "../types";

export function Hero() {
  const { metrics } = usePartBData();
  const videoLink = useVideoLink();
  return (
    <section id="top" className="hero-bg dark relative overflow-hidden border-b border-line">
      <div className="weave pointer-events-none absolute inset-0 opacity-40" aria-hidden="true" />
      <div className="container-page relative grid gap-10 py-14 sm:py-20 lg:grid-cols-[1.15fr_1fr] lg:items-center">
        <motion.div initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.5 }}>
          <p className="eyebrow">Project Part B · Assignment 3 · RNN and LSTM</p>
          <h1 className="mt-4 font-display text-4xl font-bold tracking-tight text-balance text-ink sm:text-5xl">
            Simple RNN vs LSTM: <span className="text-gradient">who reads a review better?</span>
          </h1>
          <p className="mt-5 max-w-xl text-lg leading-relaxed text-ink-2">
            Both networks were trained on the same {metrics ? metrics.dataset.total.toLocaleString("en-US") : "22,000+"} clothing reviews, with the
            same settings, to label each review <strong className="text-ink">Positive</strong>, <strong className="text-ink">Neutral</strong> or{" "}
            <strong className="text-ink">Negative</strong>. Only the recurrent layer is different. Type a review and watch both models read it word by
            word, right here in your browser.
          </p>
          <div className="mt-8 flex flex-wrap gap-3">
            <a href="#try" className="btn btn-primary">
              <MessageSquareText className="size-4" aria-hidden="true" /> Try it
            </a>
            <a href="#results" className="btn btn-secondary">
              <BarChart3 className="size-4" aria-hidden="true" /> See the comparison
            </a>
            {PART_B.videoFile && (
              <a {...videoLink} className="btn btn-secondary" data-testid="partb-hero-video">
                <YouTubeIcon className="size-4 text-[#ff0033]" /> YouTube
              </a>
            )}
          </div>
        </motion.div>

        <motion.div
          className="card p-6"
          initial={{ opacity: 0, y: 18 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.55, delay: 0.1 }}
          data-testid="hero-scores"
        >
          <p className="text-sm font-semibold text-ink">Test set ({metrics ? metrics.dataset.splits.test.total.toLocaleString("en-US") : "…"} unseen reviews)</p>
          <div className="mt-5 grid grid-cols-2 gap-4">
            {KINDS.map((k) => {
              const m = metrics?.models[k];
              const win = metrics?.comparison.winner === k;
              return (
                <div key={k} className={`rounded-xl border p-4 ${win ? "border-brand/60" : "border-line"}`}>
                  <p className="flex items-center gap-2 text-sm font-semibold text-ink">
                    <span className="size-2.5 rounded-sm" style={{ background: MODEL_COLOR[k] }} aria-hidden="true" />
                    {m?.name ?? (k === "rnn" ? "Simple RNN" : "LSTM")}
                  </p>
                  <p className="mt-3 text-xs text-muted">Macro F1</p>
                  <p className="font-display text-3xl font-bold text-ink tabular-nums">{m ? pct(m.test.macro_f1) : "…"}</p>
                  <p className="mt-2 text-xs text-muted">Accuracy</p>
                  <p className="font-display text-lg font-semibold text-ink-2 tabular-nums">{m ? pct(m.test.accuracy) : "…"}</p>
                  {win && <p className="mt-2 text-xs font-semibold text-brand">Higher macro F1</p>}
                </div>
              );
            })}
          </div>
          <p className="mt-4 text-xs leading-relaxed text-muted">
            Macro F1 averages the three classes equally, so the rare Neutral and Negative reviews count as much as the many Positive ones.
          </p>
          <a href="#how" className="mt-4 inline-flex items-center gap-1.5 text-sm font-medium text-brand hover:underline">
            How the comparison was made <ArrowDown className="size-4" aria-hidden="true" />
          </a>
        </motion.div>
      </div>
      <p className="sr-only">{PART_B.tagline}</p>
    </section>
  );
}

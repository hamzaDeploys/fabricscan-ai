import { Award, TriangleAlert } from "lucide-react";

import { SectionHeader } from "../../components/layout/SectionHeader";
import { compact, fmtMs, pct } from "../../lib/format";
import { ConfusionGrid, GroupedBars, Legend, LineChart } from "../charts";
import { MODEL_COLOR, MODEL_NAME, usePartBData } from "../data";
import { CLASS_LABELS, KINDS, type ModelResult } from "../types";

function ModelCard({ m, win }: { m: ModelResult; win: boolean }) {
  const stats: [string, string][] = [
    ["Test accuracy", pct(m.test.accuracy)],
    ["Macro F1", pct(m.test.macro_f1)],
    ["Short texts (macro F1)", m.test_titles ? pct(m.test_titles.macro_f1) : "–"],
    ["Parameters", compact(m.params)],
    ["Training", `${m.epochs_run} ep · ${Math.round(m.train_seconds)} s`],
    ["Inference (CPU)", fmtMs(m.latency_ms_per_review)],
  ];
  return (
    <div className={`card p-6 ${win ? "ring-2 ring-brand/60" : ""}`} data-testid={`card-${m.kind}`}>
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="flex items-center gap-2 font-display text-lg font-bold text-ink">
            <span className="size-3 rounded-sm" style={{ background: MODEL_COLOR[m.kind] }} aria-hidden="true" />
            {m.name}
          </p>
          <p className="mt-1 text-sm text-ink-2">
            Embedding 64 → {m.kind === "rnn" ? "SimpleRNN" : "LSTM"}(64) → Dropout 0.3 → Dense 3
          </p>
        </div>
        {win && (
          <span className="chip shrink-0 border-brand/40 text-brand">
            <Award className="size-3.5" aria-hidden="true" /> Higher macro F1
          </span>
        )}
      </div>
      <dl className="mt-5 grid grid-cols-2 gap-x-4 gap-y-4 sm:grid-cols-3">
        {stats.map(([k, v]) => (
          <div key={k}>
            <dt className="text-xs text-muted">{k}</dt>
            <dd className="mt-0.5 font-display text-xl font-semibold text-ink tabular-nums">{v}</dd>
          </div>
        ))}
      </dl>
      <p className="mt-4 text-xs text-muted">
        Best epoch {m.best_epoch} of {m.epochs_run} (early stopping on validation macro F1). Browser model {(m.onnx_kb / 1024).toFixed(1)} MB; ONNX and Keras
        outputs differ by at most {m.onnx_check.max_abs_diff.toExponential(0)}.
      </p>
    </div>
  );
}

export function Results() {
  const { metrics, error } = usePartBData();
  if (!metrics) {
    return (
      <section id="results" className="border-y border-line bg-surface-2/40 py-20">
        <div className="container-page text-ink-2">{error ? `Results could not be loaded: ${error}` : "Loading results…"}</div>
      </section>
    );
  }
  const { models, comparison: c } = metrics;
  const rnn = models.rnn;
  const lstm = models.lstm;
  const legend = KINDS.map((k) => ({ label: MODEL_NAME[k], color: MODEL_COLOR[k] }));
  const maxEpochs = Math.max(rnn.history.length, lstm.history.length);
  const longR = rnn.test.by_length[2]?.macro_f1 ?? 0;
  const longL = lstm.test.by_length[2]?.macro_f1 ?? 0;

  return (
    <section id="results" className="scroll-mt-20 border-y border-line bg-surface-2/40 py-20 sm:py-24">
      <div className="container-page">
        <SectionHeader eyebrow="Results" title="LSTM vs Simple RNN on 3,396 unseen reviews">
          The LSTM has the higher macro F1 ({pct(lstm.test.macro_f1)} vs {pct(rnn.test.macro_f1)});{" "}
          {Math.abs(c.accuracy_gain) < 0.005
            ? `overall accuracy is practically the same (${pct(lstm.test.accuracy)} vs ${pct(rnn.test.accuracy)}).`
            : `accuracy is ${pct(lstm.test.accuracy)} vs ${pct(rnn.test.accuracy)}.`}{" "}
          The clearest difference is on long reviews ({pct(longL)} vs {pct(longR)} macro F1 for 80+ words), where the Simple RNN has to carry
          information across many steps and its gradients fade.
          {rnn.test_titles && lstm.test_titles && (
            <>
              {" "}
              On very short texts (the review titles alone, about 3 words) there is little to remember and the two are close: {pct(rnn.test_titles.macro_f1)}{" "}
              (Simple RNN) vs {pct(lstm.test_titles.macro_f1)} (LSTM).
            </>
          )}
        </SectionHeader>

        <div className="mt-10 grid gap-6 lg:grid-cols-2">
          {KINDS.map((k) => (
            <ModelCard key={k} m={models[k]} win={c.winner === k} />
          ))}
        </div>

        <div className="mt-6 grid gap-6 lg:grid-cols-2">
          <div className="card p-5 sm:p-6">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h3 className="font-display text-lg font-semibold text-ink">Test metrics</h3>
              <Legend items={legend} />
            </div>
            <div className="mt-4">
              <GroupedBars
                groups={["Accuracy", "Macro F1", ...CLASS_LABELS.map((l) => `F1 ${l}`)]}
                series={KINDS.map((k) => ({
                  label: MODEL_NAME[k],
                  color: MODEL_COLOR[k],
                  values: [models[k].test.accuracy, models[k].test.macro_f1, ...metrics.classes.map((cl) => models[k].test.per_class[cl].f1)],
                }))}
                ariaLabel="Accuracy, macro F1 and per-class F1 of both models on the test set"
              />
            </div>
          </div>
          <div className="card p-5 sm:p-6">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h3 className="font-display text-lg font-semibold text-ink">Macro F1 by review length</h3>
              <Legend items={legend} />
            </div>
            <div className="mt-4">
              <GroupedBars
                groups={lstm.test.by_length.map((b) => `${b.bucket.split(" ")[0]} (${b.n})`)}
                series={KINDS.map((k) => ({ label: MODEL_NAME[k], color: MODEL_COLOR[k], values: models[k].test.by_length.map((b) => b.macro_f1 ?? 0) }))}
                ariaLabel="Test macro F1 of both models for short, medium and long reviews"
              />
            </div>
            <p className="mt-3 text-xs text-muted">Short: under 40 words · medium: 40 to 79 · long: 80 or more. Number of test reviews in brackets.</p>
          </div>
        </div>

        <div className="mt-6 grid gap-6 lg:grid-cols-2">
          {KINDS.map((k) => (
            <div key={k} className="card p-5 sm:p-6">
              <h3 className="flex items-center gap-2 font-display text-lg font-semibold text-ink">
                <span className="size-3 rounded-sm" style={{ background: MODEL_COLOR[k] }} aria-hidden="true" />
                {MODEL_NAME[k]}: confusion matrix
              </h3>
              <div className="mt-4">
                <ConfusionGrid cm={models[k].test.confusion_matrix} color={MODEL_COLOR[k]} />
              </div>
            </div>
          ))}
        </div>

        <div className="mt-6 grid gap-6 lg:grid-cols-[1.4fr_1fr]">
          <div className="card p-5 sm:p-6">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h3 className="font-display text-lg font-semibold text-ink">Validation macro F1 per epoch</h3>
              <Legend items={legend} />
            </div>
            <div className="mt-4">
              <LineChart
                series={KINDS.map((k) => ({ label: MODEL_NAME[k], color: MODEL_COLOR[k], values: models[k].history.map((h) => h.val_macro_f1) }))}
                xLabels={Array.from({ length: maxEpochs }, (_, i) => `epoch ${i + 1}`)}
                yMin={0.4}
                yMax={0.7}
                yTicks={[0.4, 0.5, 0.6, 0.7]}
                fmt={(v) => pct(v, 0)}
                xTitle="epoch"
                ariaLabel="Validation macro F1 of both models after each training epoch"
              />
            </div>
            <p className="mt-3 text-xs text-muted">
              Training stops 3 epochs after the best validation score and keeps the best weights. Both models start to overfit after a few epochs (training
              loss keeps falling, validation loss rises).
            </p>
          </div>
          <div className="card p-5 sm:p-6">
            <h3 className="font-display text-lg font-semibold text-ink">Review by review</h3>
            <dl className="mt-4 space-y-3 text-sm">
              {[
                ["Both right", c.both_right],
                ["Only the LSTM right", c.only_lstm_right],
                ["Only the Simple RNN right", c.only_rnn_right],
                ["Both wrong", c.both_wrong],
              ].map(([k, v]) => (
                <div key={k} className="flex items-baseline justify-between gap-3 border-b border-line pb-2">
                  <dt className="text-ink-2">{k}</dt>
                  <dd className="font-display text-lg font-semibold text-ink tabular-nums">{Number(v).toLocaleString("en-US")}</dd>
                </div>
              ))}
            </dl>
            <p className="mt-4 flex items-start gap-2 text-xs leading-relaxed text-muted">
              <TriangleAlert className="mt-0.5 size-3.5 shrink-0" aria-hidden="true" />
              Neutral (3-star) is the hardest class for both: these reviews usually mix praise and complaints, so many are predicted Positive or Negative.
            </p>
          </div>
        </div>
      </div>
    </section>
  );
}

import { ArrowRight, Brain, Hash, Layers, MessageSquareText, Percent, Repeat } from "lucide-react";

import { SectionHeader } from "../../components/layout/SectionHeader";
import { usePartBData } from "../data";

export function HowItWorks() {
  const { metrics } = usePartBData();
  const s = metrics?.settings;
  const steps = [
    { icon: MessageSquareText, title: "Review text", text: "Title + review body, as written by the customer." },
    { icon: Hash, title: "Tokens → ids", text: `Lower-case words, each mapped to one of ${s ? s.vocab_size.toLocaleString("en-US") : "7,490"} ids. Padded to ${s?.max_len ?? 128} steps.` },
    { icon: Layers, title: "Embedding", text: `Every id becomes a learned ${s?.embed_dim ?? 64}-number vector.` },
    { icon: Repeat, title: "Recurrent layer", text: `Simple RNN or LSTM with ${s?.units ?? 64} units reads the vectors one by one, updating its memory.` },
    { icon: Percent, title: "Softmax", text: "The final memory goes through Dense(3): Negative, Neutral, Positive." },
  ];
  const same = [
    ["Data", "same train / validation / test split (70 / 15 / 15, stratified, seed 42)"],
    ["Text encoding", "same vocabulary (words seen at least twice in training); padding is masked, so only real words are read"],
    ["Short texts", "every review's title is also a training example on its own (\"Love it!\", \"Runs small\"), so one-line reviews work too"],
    ["Size", "64-dim embedding, 64 recurrent units, dropout 0.3, Dense(3) softmax"],
    ["Training", `Adam (lr ${s?.learning_rate ?? 0.001}, clipnorm 1.0), batch ${s?.batch_size ?? 64}, up to ${s?.max_epochs ?? 15} epochs`],
    ["Imbalance", "softened class weights (square root of balanced): Negative and Neutral count more in the loss, but mild praise is not pushed into Neutral"],
    ["Model choice", "early stopping on validation macro F1, patience 3; test set used once at the end"],
  ];
  return (
    <section id="how" className="scroll-mt-20 py-20 sm:py-24">
      <div className="container-page">
        <SectionHeader eyebrow="How it works" title="One pipeline, two recurrent cells">
          Everything is the same for both models except the recurrent layer, so any difference in the results comes from the cell itself.
        </SectionHeader>

        <ol className="mt-10 grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
          {steps.map((st, i) => (
            <li key={st.title} className="card relative p-5">
              <span className="icon-tile size-10">
                <st.icon className="size-5" aria-hidden="true" />
              </span>
              <p className="mt-3 text-xs font-semibold text-muted">Step {i + 1}</p>
              <h3 className="font-display font-semibold text-ink">{st.title}</h3>
              <p className="mt-1 text-sm leading-relaxed text-ink-2">{st.text}</p>
              {i < steps.length - 1 && <ArrowRight className="absolute top-1/2 -right-3 hidden size-4 text-muted lg:block" aria-hidden="true" />}
            </li>
          ))}
        </ol>

        <div className="mt-8 grid gap-6 lg:grid-cols-2">
          <div className="card p-6">
            <h3 className="flex items-center gap-2 font-display text-lg font-semibold text-ink">
              <span className="size-3 rounded-sm" style={{ background: "var(--chart-2)" }} aria-hidden="true" /> Simple RNN
            </h3>
            <p className="mt-2 font-mono text-sm text-ink">hₜ = tanh(W·xₜ + U·hₜ₋₁ + b)</p>
            <p className="mt-3 text-sm leading-relaxed text-ink-2">
              One hidden state, rewritten completely at every word. During training the error signal is multiplied by U and the tanh slope at every step
              back in time, so it shrinks quickly (vanishing gradient). In practice the model mostly remembers the last few words.
            </p>
            <p className="mt-3 text-xs text-muted">Recurrent layer: 64·64 + 64·64 + 64 = 8,256 parameters.</p>
          </div>
          <div className="card p-6">
            <h3 className="flex items-center gap-2 font-display text-lg font-semibold text-ink">
              <span className="size-3 rounded-sm" style={{ background: "var(--chart-1)" }} aria-hidden="true" /> LSTM
            </h3>
            <p className="mt-2 font-mono text-sm text-ink">cₜ = fₜ ⊙ cₜ₋₁ + iₜ ⊙ c̃ₜ, hₜ = oₜ ⊙ tanh(cₜ)</p>
            <p className="mt-3 text-sm leading-relaxed text-ink-2">
              A separate cell state c with three gates: forget (f), input (i) and output (o). Because c is updated by addition, the error signal can flow
              back through many words without fading, so an opinion stated early ("Disappointed.") can still count at the end.
            </p>
            <p className="mt-3 text-xs text-muted">Recurrent layer: 4 × 8,256 = 33,024 parameters (four gates/candidates instead of one).</p>
          </div>
        </div>

        <div className="card mt-6 p-6">
          <h3 className="flex items-center gap-2 font-display text-lg font-semibold text-ink">
            <Brain className="size-5 text-brand" aria-hidden="true" /> Kept identical for a fair comparison
          </h3>
          <dl className="mt-4 grid gap-x-8 gap-y-3 text-sm sm:grid-cols-2">
            {same.map(([k, v]) => (
              <div key={k}>
                <dt className="font-semibold text-ink">{k}</dt>
                <dd className="text-ink-2">{v}</dd>
              </div>
            ))}
          </dl>
        </div>
      </div>
    </section>
  );
}

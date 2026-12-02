import { Database, ExternalLink } from "lucide-react";

import { SectionHeader } from "../../components/layout/SectionHeader";
import { PART_B } from "../../config/partb";
import { pct } from "../../lib/format";
import { CLASS_COLOR, usePartBData } from "../data";
import { CLASS_LABELS } from "../types";

const STARS: [string, string, number][] = [
  ["1 ★ and 2 ★", "Negative", 0],
  ["3 ★", "Neutral", 1],
  ["4 ★ and 5 ★", "Positive", 2],
];

export function Dataset() {
  const { metrics } = usePartBData();
  const d = metrics?.dataset;
  const keys = ["negative", "neutral", "positive"] as const;
  return (
    <section id="dataset" className="scroll-mt-20 border-y border-line bg-surface-2/40 py-20 sm:py-24">
      <div className="container-page">
        <SectionHeader eyebrow="Dataset" title="Women's E-Commerce Clothing Reviews">
          Real customer reviews from an online clothing shop, published on Kaggle under CC0 (public domain). The star rating each customer gave becomes the
          sentiment label, so no review was labelled by hand.
        </SectionHeader>

        <div className="mt-10 grid gap-6 lg:grid-cols-[1fr_1.3fr]">
          <div className="card p-6">
            <h3 className="font-display text-lg font-semibold text-ink">From stars to labels</h3>
            <ul className="mt-4 space-y-3">
              {STARS.map(([stars, label, i]) => (
                <li key={label} className="flex items-center justify-between gap-3 rounded-xl border border-line p-3 text-sm">
                  <span className="text-ink-2">{stars}</span>
                  <span className="flex items-center gap-2 font-semibold text-ink">
                    <span className="size-2.5 rounded-full" style={{ background: CLASS_COLOR[i] }} aria-hidden="true" />
                    {label}
                  </span>
                </li>
              ))}
            </ul>
            <ul className="mt-5 space-y-1.5 text-sm text-ink-2">
              <li>23,486 rows in the original file; 845 without review text removed, 5 exact duplicates removed.</li>
              <li>{d ? d.total.toLocaleString("en-US") : "22,636"} reviews used; median {d?.words_per_review.median ?? 62} words, longest {d?.words_per_review.max ?? 120}.</li>
              <li>The data is imbalanced: about 77% Positive. That is why the site reports macro F1 and training uses class weights.</li>
            </ul>
          </div>

          <div className="card overflow-x-auto p-6">
            <h3 className="font-display text-lg font-semibold text-ink">Split (stratified 70 / 15 / 15)</h3>
            <table className="mt-4 w-full min-w-[26rem] text-sm" data-testid="split-table">
              <thead>
                <tr className="border-b border-line text-left text-xs text-muted">
                  <th className="py-2 font-medium">Split</th>
                  {CLASS_LABELS.map((l) => (
                    <th key={l} className="py-2 text-right font-medium">
                      {l}
                    </th>
                  ))}
                  <th className="py-2 text-right font-medium">Total</th>
                </tr>
              </thead>
              <tbody>
                {d &&
                  (["train", "val", "test"] as const).map((s) => (
                    <tr key={s} className="border-b border-line/60">
                      <td className="py-2.5 font-medium text-ink">{s === "val" ? "Validation" : s[0].toUpperCase() + s.slice(1)}</td>
                      {keys.map((k) => (
                        <td key={k} className="py-2.5 text-right text-ink-2 tabular-nums">
                          {d.splits[s][k].toLocaleString("en-US")} <span className="text-xs text-muted">({pct(d.splits[s][k] / d.splits[s].total, 0)})</span>
                        </td>
                      ))}
                      <td className="py-2.5 text-right font-semibold text-ink tabular-nums">{d.splits[s].total.toLocaleString("en-US")}</td>
                    </tr>
                  ))}
              </tbody>
            </table>
            <div className="mt-6 flex flex-wrap gap-3">
              <a href={PART_B.dataFolderUrl} target="_blank" rel="noopener noreferrer" className="btn btn-primary" data-testid="partb-data-link">
                <Database className="size-4" aria-hidden="true" /> Cleaned splits (CSV) on GitHub
              </a>
              <a href={PART_B.datasetUrl} target="_blank" rel="noopener noreferrer" className="btn btn-secondary">
                <ExternalLink className="size-4" aria-hidden="true" /> Original on Kaggle
              </a>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}

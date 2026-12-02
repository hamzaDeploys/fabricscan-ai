/**
 * Small SVG charts for Part B, in the style of src/components/performance/charts.tsx: one colour per model,
 * hairline grid, text in ink colours, a legend on every multi-series chart, hover details.
 */
import { useState } from "react";

import { useElementWidth } from "../hooks/useElementWidth";
import { pct } from "../lib/format";
import { CLASS_COLOR, CLASS_INK } from "./data";
import { CLASS_LABELS } from "./types";

export { Legend } from "../components/performance/charts";

/** Three horizontal probability bars (Negative, Neutral, Positive). */
export function ProbBars({ probs, testId }: { probs: ArrayLike<number>; testId?: string }) {
  const best = Array.from(probs).indexOf(Math.max(...Array.from(probs)));
  return (
    <ul className="space-y-2.5" data-testid={testId}>
      {CLASS_LABELS.map((label, i) => (
        <li key={label} className="grid grid-cols-[4.75rem_1fr_3.25rem] items-center gap-2 text-sm">
          <span className={i === best ? "font-semibold text-ink" : "text-ink-2"}>{label}</span>
          <span className="h-2.5 overflow-hidden rounded-full bg-surface-3">
            <span
              className="block h-full rounded-full transition-[width] duration-500"
              style={{ width: `${Math.max(1, probs[i] * 100)}%`, background: CLASS_COLOR[i], opacity: i === best ? 1 : 0.55 }}
            />
          </span>
          <span className="text-right tabular-nums" style={{ color: i === best ? CLASS_INK[i] : "var(--muted)" }}>
            {pct(probs[i])}
          </span>
        </li>
      ))}
    </ul>
  );
}

export interface Series {
  label: string;
  color: string;
  values: number[];
}

/** Line chart with a shared x axis. `xLabels[i]` names point i (shown on hover). */
export function LineChart({
  series,
  xLabels,
  yMin,
  yMax,
  yTicks,
  fmt = (v) => v.toFixed(2),
  height = 220,
  ariaLabel,
  zeroLine = false,
  xTitle,
}: {
  series: Series[];
  xLabels: string[];
  yMin: number;
  yMax: number;
  yTicks: number[];
  fmt?: (v: number) => string;
  height?: number;
  ariaLabel: string;
  zeroLine?: boolean;
  xTitle?: string;
}) {
  const [ref, width] = useElementWidth<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const n = xLabels.length;
  const left = 40;
  const right = 10;
  const top = 10;
  const bottom = xTitle ? 34 : 18;
  const plotW = Math.max(40, width - left - right);
  const plotH = height - top - bottom;
  const x = (i: number) => left + (n <= 1 ? plotW / 2 : (i / (n - 1)) * plotW);
  const y = (v: number) => top + (1 - (v - yMin) / (yMax - yMin)) * plotH;

  const onMove = (e: React.PointerEvent<SVGSVGElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    const px = e.clientX - box.left;
    const i = n <= 1 ? 0 : Math.round(((px - left) / plotW) * (n - 1));
    setHover(Math.min(n - 1, Math.max(0, i)));
  };

  return (
    <div ref={ref} className="relative">
      {width > 0 && n > 0 && (
        <svg width={width} height={height} role="img" aria-label={ariaLabel} onPointerMove={onMove} onPointerLeave={() => setHover(null)} className="touch-pan-y">
          {yTicks.map((t) => (
            <g key={t}>
              <line x1={left} x2={left + plotW} y1={y(t)} y2={y(t)} stroke={zeroLine && t === 0 ? "var(--chart-axis)" : "var(--chart-grid)"} strokeWidth={1} />
              <text x={left - 6} y={y(t)} textAnchor="end" dominantBaseline="middle" fontSize={11} fill="var(--muted)">
                {fmt(t)}
              </text>
            </g>
          ))}
          {xTitle && (
            <text x={left + plotW / 2} y={height - 4} textAnchor="middle" fontSize={11} fill="var(--muted)">
              {xTitle}
            </text>
          )}
          {series.map((s) => (
            <g key={s.label}>
              <polyline
                points={s.values.map((v, i) => `${x(i)},${y(v)}`).join(" ")}
                fill="none"
                stroke={s.color}
                strokeWidth={2}
                strokeLinejoin="round"
                strokeLinecap="round"
              />
              {n <= 30 && s.values.map((v, i) => <circle key={i} cx={x(i)} cy={y(v)} r={2.5} fill={s.color} />)}
            </g>
          ))}
          {hover !== null && (
            <g pointerEvents="none">
              <line x1={x(hover)} x2={x(hover)} y1={top} y2={top + plotH} stroke="var(--chart-axis)" strokeWidth={1} />
              {series.map((s) => (s.values[hover] !== undefined ? <circle key={s.label} cx={x(hover)} cy={y(s.values[hover])} r={4} fill={s.color} stroke="var(--surface-2)" strokeWidth={1.5} /> : null))}
            </g>
          )}
        </svg>
      )}
      {hover !== null && width > 0 && (
        <div
          className="pointer-events-none absolute top-1 z-10 max-w-[14rem] rounded-lg border border-line bg-surface-2 px-2.5 py-1.5 text-xs shadow-lg"
          style={x(hover) > width / 2 ? { right: width - x(hover) + 8 } : { left: x(hover) + 8 }}
        >
          <p className="truncate font-semibold text-ink">{xLabels[hover]}</p>
          {series.map((s) => (
            <p key={s.label} className="flex items-center gap-1.5 text-ink-2">
              <span className="size-2 rounded-sm" style={{ background: s.color }} aria-hidden="true" />
              {s.label}: <span className="tabular-nums text-ink">{s.values[hover] !== undefined ? fmt(s.values[hover]) : "–"}</span>
            </p>
          ))}
        </div>
      )}
    </div>
  );
}

/** Horizontal grouped bars on a 0-100% axis: one group per metric, one bar per series. */
export function GroupedBars({ groups, series, ariaLabel }: { groups: string[]; series: Series[]; ariaLabel: string }) {
  const [ref, width] = useElementWidth<HTMLDivElement>();
  const labelW = width < 420 ? 92 : 120;
  const valueW = 50;
  const plotW = Math.max(60, width - labelW - valueW);
  const barH = 14;
  const gap = 3;
  const groupGap = 20;
  const groupH = series.length * barH + (series.length - 1) * gap;
  const top = 4;
  const axisH = 22;
  const height = top + groups.length * (groupH + groupGap) - groupGap + 8 + axisH;
  return (
    <div ref={ref}>
      {width > 0 && (
        <svg width={width} height={height} role="img" aria-label={ariaLabel}>
          {[0, 0.25, 0.5, 0.75, 1].map((t) => (
            <g key={t}>
              <line x1={labelW + t * plotW} x2={labelW + t * plotW} y1={top} y2={height - axisH} stroke="var(--chart-grid)" />
              <text x={labelW + t * plotW} y={height - 6} textAnchor="middle" fontSize={11} fill="var(--muted)">
                {t * 100}%
              </text>
            </g>
          ))}
          {groups.map((g, gi) => {
            const gy = top + gi * (groupH + groupGap);
            return (
              <g key={g}>
                <text x={0} y={gy + groupH / 2} dominantBaseline="middle" fontSize={12} fill="var(--ink-2)">
                  {g}
                </text>
                {series.map((s, si) => {
                  const v = s.values[gi];
                  const by = gy + si * (barH + gap);
                  const w = Math.max(2, v * plotW);
                  return (
                    <g key={s.label}>
                      <rect x={labelW} y={by} width={w} height={barH} rx={3} fill={s.color}>
                        <title>{`${s.label}, ${g}: ${pct(v)}`}</title>
                      </rect>
                      <text x={labelW + w + 6} y={by + barH / 2} dominantBaseline="middle" fontSize={11} fill="var(--ink)" className="tabular-nums">
                        {pct(v)}
                      </text>
                    </g>
                  );
                })}
              </g>
            );
          })}
        </svg>
      )}
    </div>
  );
}

/** Confusion matrix as a table; cell shade = share of the true class (row). */
export function ConfusionGrid({ cm, color }: { cm: number[][]; color: string }) {
  return (
    <table className="w-full table-fixed border-separate border-spacing-1 text-center text-xs">
      <thead>
        <tr>
          <th className="w-[28%] text-left font-medium text-muted">true ↓ / predicted →</th>
          {CLASS_LABELS.map((l) => (
            <th key={l} className="font-medium text-ink-2">
              {l}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {cm.map((row, i) => {
          const total = row.reduce((a, b) => a + b, 0) || 1;
          return (
            <tr key={i}>
              <th scope="row" className="text-left font-medium text-ink-2">
                {CLASS_LABELS[i]}
              </th>
              {row.map((v, j) => {
                const share = v / total;
                return (
                  <td
                    key={j}
                    className="rounded-md py-2.5 tabular-nums"
                    style={{
                      background: `color-mix(in oklab, ${color} ${Math.round(share * 85)}%, var(--surface-3))`,
                      color: share > 0.5 ? "#fff" : "var(--ink)",
                      fontWeight: i === j ? 700 : 400,
                    }}
                    title={`${CLASS_LABELS[i]} predicted as ${CLASS_LABELS[j]}: ${v} (${pct(share)})`}
                  >
                    {v}
                    <span className="block text-[10px] opacity-80">{pct(share, 0)}</span>
                  </td>
                );
              })}
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

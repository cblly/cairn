import { useId } from "react";

export interface Point { x: number; y: number }

interface Props {
  title: string;
  /** Used for the text alternative and the value table. */
  xLabel: string;
  yLabel: string;
  points: Point[];
  format: (y: number) => string;
  /** Fix the y range (e.g. 0..1 for accuracy). */
  domain?: [number, number];
}

const W = 320, H = 150, L = 44, R = 12, T = 12, B = 28;

export function niceRange(values: number[], domain?: [number, number]): [number, number] {
  if (domain) return domain;
  const lo = Math.min(...values), hi = Math.max(...values);
  if (lo === hi) { const pad = Math.abs(lo) * 0.1 || 0.1; return [lo - pad, hi + pad]; }
  const pad = (hi - lo) * 0.1;
  return [lo >= 0 && lo - pad < 0 ? 0 : lo - pad, hi + pad];
}

/** A small line chart in plain SVG, with a table of the same values for assistive tech and curious people. */
export function Chart({ title, xLabel, yLabel, points, format, domain }: Props) {
  const id = useId();
  const sorted = [...points].sort((a, b) => a.x - b.x);
  const first = sorted[0];
  const last = sorted[sorted.length - 1];

  if (!first || !last) {
    return (
      <figure className="chart">
        <figcaption>{title}</figcaption>
        <p className="muted">No {yLabel.toLowerCase()} has been recorded yet.</p>
      </figure>
    );
  }

  const [y0, y1] = niceRange(sorted.map((p) => p.y), domain);
  const xMin = first.x, xMax = last.x === first.x ? first.x + 1 : last.x;
  const sx = (x: number) => L + ((x - xMin) / (xMax - xMin)) * (W - L - R);
  const sy = (y: number) => T + (1 - (y - y0) / (y1 - y0)) * (H - T - B);
  const ticks = [y0, (y0 + y1) / 2, y1];
  const path = sorted.map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ");
  const summary = `${title}: ${sorted.length} ${sorted.length === 1 ? "value" : "values"}, from ${format(first.y)} at ${xLabel.toLowerCase()} ${first.x} to ${format(last.y)} at ${xLabel.toLowerCase()} ${last.x}.`;

  return (
    <figure className="chart">
      <figcaption id={`${id}-t`}>{title}</figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-labelledby={`${id}-t ${id}-d`} preserveAspectRatio="xMidYMid meet">
        <desc id={`${id}-d`}>{summary}</desc>
        {ticks.map((t, i) => (
          <g key={i}>
            <line className="chart-grid" x1={L} x2={W - R} y1={sy(t)} y2={sy(t)} />
            <text className="chart-tick" x={L - 6} y={sy(t)} textAnchor="end" dominantBaseline="middle">{format(t)}</text>
          </g>
        ))}
        <text className="chart-tick" x={L} y={H - 8} textAnchor="start">{xLabel} {first.x}</text>
        {last.x !== first.x && <text className="chart-tick" x={W - R} y={H - 8} textAnchor="end">{last.x}</text>}
        {sorted.length > 1 && <path className="chart-line" d={path} fill="none" />}
        {sorted.map((p) => <circle key={p.x} className="chart-dot" cx={sx(p.x)} cy={sy(p.y)} r={sorted.length > 40 ? 1.8 : 3} />)}
      </svg>
      <details className="chart-table">
        <summary>Show values</summary>
        <table>
          <thead><tr><th scope="col">{xLabel}</th><th scope="col">{yLabel}</th></tr></thead>
          <tbody>{sorted.map((p) => <tr key={p.x}><td>{p.x}</td><td>{format(p.y)}</td></tr>)}</tbody>
        </table>
      </details>
    </figure>
  );
}

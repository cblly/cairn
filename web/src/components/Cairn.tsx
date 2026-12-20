/**
 * The one motif: a stack of stones, one per slice of a job's rounds.
 * Filled stones are rounds that have been added; outlined ones are still to come.
 */

interface Props {
  /** Stones in the stack. */
  count: number;
  /** How many of them are filled, from the bottom. */
  filled: number;
  label: string;
  /** Rendered pixel height. */
  height?: number;
}

// Fixed, decorative proportions (not data): width as a fraction of the base stone.
const WIDTHS = [1, 0.86, 0.92, 0.7, 0.78, 0.6, 0.66, 0.5, 0.56, 0.42, 0.46, 0.34];
const TONES = ["a", "b", "c"] as const;

export function stoneCount(totalRounds: number, max = 12): number {
  return Math.max(1, Math.min(totalRounds, max));
}

export function stonesFilled(done: number, total: number, count: number): number {
  if (total <= 0) return 0;
  const ratio = Math.min(1, Math.max(0, done / total));
  // Show a stone as soon as there is any progress; show a full stack only when finished.
  const n = Math.floor(ratio * count);
  if (ratio >= 1) return count;
  return ratio > 0 ? Math.max(1, Math.min(n, count - 1)) : 0;
}

export function Cairn({ count, filled, label, height = 96 }: Props) {
  const n = Math.max(1, Math.min(count, WIDTHS.length));
  const stoneH = 9;
  const gap = 1.5;
  const W = 64;
  const H = n * stoneH + (n - 1) * gap + 2;
  const stones = Array.from({ length: n }, (_, i) => {
    const w = (WIDTHS[i] ?? 0.34) * (W - 4);
    const y = H - 1 - (i + 1) * stoneH - i * gap;
    const x = (W - w) / 2 + (i % 2 === 0 ? 0 : 1.2);
    return { i, w, x, y, on: i < filled, tone: TONES[i % 3] };
  });
  return (
    <svg
      className="cairn"
      viewBox={`0 0 ${W} ${H}`}
      height={height}
      width={(height * W) / H}
      role="img"
      aria-label={label}
    >
      {stones.map((s) => (
        <rect
          key={s.i}
          className={s.on ? `stone stone-${s.tone}` : "stone stone-empty"}
          x={s.x}
          y={s.y}
          width={s.w}
          height={stoneH}
          rx={stoneH / 2.2}
        />
      ))}
    </svg>
  );
}

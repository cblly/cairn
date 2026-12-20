export function percent(v: number | null, digits = 1): string {
  return v === null ? "—" : `${(v * 100).toFixed(digits)}%`;
}

export function loss(v: number | null): string {
  return v === null ? "—" : v.toFixed(4);
}

export function shortAddress(a: string): string {
  return a.length > 12 ? `${a.slice(0, 6)}…${a.slice(-4)}` : a;
}

export function isAddress(s: string): boolean {
  return /^0x[0-9a-fA-F]{40}$/.test(s.trim());
}

export function plural(n: number, one: string, many = `${one}s`): string {
  return `${n.toLocaleString("en")} ${n === 1 ? one : many}`;
}

/** "3 minutes ago". `ts` and `now` are unix seconds. */
export function ago(ts: number, now: number = Date.now() / 1000): string {
  const d = Math.max(0, Math.round(now - ts));
  if (d < 10) return "just now";
  if (d < 60) return `${d} seconds ago`;
  const m = Math.round(d / 60);
  if (m < 60) return plural(m, "minute") + " ago";
  const h = Math.round(m / 60);
  if (h < 48) return plural(h, "hour") + " ago";
  return plural(Math.round(h / 24), "day") + " ago";
}

export function clock(ts: number): string {
  return new Date(ts * 1000).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}

export function duration(seconds: number): string {
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return `${s} s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m} min ${s % 60} s`;
  return `${Math.floor(m / 60)} h ${m % 60} min`;
}

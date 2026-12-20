/** Exact token maths on bigint wei. Never goes through Number. */

import { config } from "./config";

const group = (digits: string): string => digits.replace(/\B(?=(\d{3})+(?!\d))/g, ",");

/**
 * Format wei as a decimal string. Truncates (never rounds up) to `maxFraction`
 * digits, so the display never shows more than the holder has.
 * A non-zero amount smaller than the precision shows as "< 0.0001".
 */
export function formatToken(value: bigint, opts: { decimals?: number; maxFraction?: number } = {}): string {
  const decimals = opts.decimals ?? config.tokenDecimals;
  const maxFraction = Math.min(opts.maxFraction ?? 4, decimals);
  const neg = value < 0n;
  const abs = neg ? -value : value;
  const base = 10n ** BigInt(decimals);
  const whole = abs / base;
  const frac = (abs % base).toString().padStart(decimals, "0").slice(0, maxFraction).replace(/0+$/, "");
  if (whole === 0n && frac === "" && abs !== 0n) {
    return `< 0.${"0".repeat(Math.max(maxFraction - 1, 0))}1`;
  }
  return `${neg ? "-" : ""}${group(whole.toString())}${frac ? `.${frac}` : ""}`;
}

export function formatWithSymbol(value: bigint, symbol: string = config.tokenSymbol): string {
  return `${formatToken(value)} ${symbol}`;
}

/** Parse what a person typed ("12", "0.5") into wei. Returns null if it is not a plain amount. */
export function parseToken(input: string, decimals: number = config.tokenDecimals): bigint | null {
  const s = input.trim().replace(/,/g, "");
  const m = /^(\d+)(?:\.(\d*))?$/.exec(s);
  if (!m) return null;
  const whole = m[1] ?? "0";
  const frac = m[2] ?? "";
  if (frac.length > decimals) return null;
  return BigInt(whole) * 10n ** BigInt(decimals) + BigInt(frac.padEnd(decimals, "0") || "0");
}

export function sum(values: readonly bigint[]): bigint {
  return values.reduce((a, b) => a + b, 0n);
}

export function maxBig(a: bigint, b: bigint): bigint {
  return a > b ? a : b;
}

/** Small runtime validators. The coordinator is not trusted to send what the types say. */

export class ParseError extends Error {
  constructor(path: string, expected: string) {
    super(`Unexpected response: ${path} should be ${expected}`);
    this.name = "ParseError";
  }
}

type Rec = Record<string, unknown>;

export function rec(v: unknown, path: string): Rec {
  if (typeof v !== "object" || v === null || Array.isArray(v)) throw new ParseError(path, "an object");
  return v as Rec;
}

export function str(v: unknown, path: string): string {
  if (typeof v !== "string") throw new ParseError(path, "a string");
  return v;
}

export function num(v: unknown, path: string): number {
  if (typeof v !== "number" || !Number.isFinite(v)) throw new ParseError(path, "a number");
  return v;
}

export function int(v: unknown, path: string): number {
  const n = num(v, path);
  if (!Number.isInteger(n)) throw new ParseError(path, "an integer");
  return n;
}

export function bool(v: unknown, path: string): boolean {
  if (typeof v !== "boolean") throw new ParseError(path, "true or false");
  return v;
}

/** Token amounts arrive as decimal strings in wei. */
export function wei(v: unknown, path: string): bigint {
  if (typeof v !== "string" || !/^\d{1,78}$/.test(v)) throw new ParseError(path, "a decimal string");
  return BigInt(v);
}

export function address(v: unknown, path: string): `0x${string}` {
  if (typeof v !== "string" || !/^0x[0-9a-fA-F]{40}$/.test(v)) throw new ParseError(path, "an address");
  return v.toLowerCase() as `0x${string}`;
}

export function hex32(v: unknown, path: string): `0x${string}` {
  if (typeof v !== "string" || !/^0x[0-9a-fA-F]{64}$/.test(v)) throw new ParseError(path, "a 32-byte hex string");
  return v as `0x${string}`;
}

export function arr<T>(v: unknown, path: string, item: (x: unknown, p: string) => T): T[] {
  if (!Array.isArray(v)) throw new ParseError(path, "a list");
  return v.map((x, i) => item(x, `${path}[${i}]`));
}

export function nullable<T>(v: unknown, path: string, inner: (x: unknown, p: string) => T): T | null {
  return v === null || v === undefined ? null : inner(v, path);
}

export function oneOf<const T extends string>(v: unknown, path: string, allowed: readonly T[]): T {
  const s = str(v, path);
  if (!(allowed as readonly string[]).includes(s)) throw new ParseError(path, `one of ${allowed.join(", ")}`);
  return s as T;
}

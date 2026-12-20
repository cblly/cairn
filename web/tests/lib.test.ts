import { describe, expect, it } from "vitest";
import { formatToken, formatWithSymbol, parseToken, sum } from "../src/lib/tokens";
import { ago, duration, isAddress, loss, percent, plural, shortAddress } from "../src/lib/format";
import { parseHash } from "../src/lib/route";
import { splitClaim, totals } from "../src/lib/earnings";
import { parseInfo, parseJob, parseNode, parsePayout, parseRound, parseStats } from "../src/lib/api";
import { ParseError } from "../src/lib/parse";
import { privacySentence, describeModel } from "../src/lib/jobtext";
import { stonesFilled, stoneCount } from "../src/components/Cairn";
import { niceRange } from "../src/components/Chart";
import { explainError } from "../src/lib/wallet";
import { job, info, node, payout, round, stats, spec } from "./fixtures";
import { parseSpec } from "../src/lib/api";

describe("token formatting", () => {
  it("is exact beyond Number precision", () => {
    expect(formatToken(123456789012345678901234567890n)).toBe("123,456,789,012.3456");
    expect(formatToken(9007199254740993n * 10n ** 18n)).toBe("9,007,199,254,740,993");
  });
  it("truncates instead of rounding up", () => {
    expect(formatToken(1999999999999999999n)).toBe("1.9999");
    expect(formatToken(1_500_000_000_000_000_000n)).toBe("1.5");
  });
  it("handles zero, tiny amounts and whole numbers", () => {
    expect(formatToken(0n)).toBe("0");
    expect(formatToken(1n)).toBe("< 0.0001");
    expect(formatToken(10n ** 18n)).toBe("1");
    expect(formatWithSymbol(5n * 10n ** 18n)).toBe("5 CAIRN");
  });
  it("shows full precision on request", () => {
    expect(formatToken(1n, { maxFraction: 18 })).toBe("0.000000000000000001");
  });
});

describe("token parsing", () => {
  it("parses plain amounts to exact wei", () => {
    expect(parseToken("25")).toBe(25n * 10n ** 18n);
    expect(parseToken("0.5")).toBe(5n * 10n ** 17n);
    expect(parseToken("1,000.000000000000000001")).toBe(1000n * 10n ** 18n + 1n);
    expect(parseToken(".5")).toBeNull();
  });
  it("rejects junk and over-precise input", () => {
    expect(parseToken("abc")).toBeNull();
    expect(parseToken("-1")).toBeNull();
    expect(parseToken("1e3")).toBeNull();
    expect(parseToken("")).toBeNull();
    expect(parseToken("0.0000000000000000001")).toBeNull();
  });
  it("round-trips", () => {
    for (const v of [0n, 1n, 123456789n, 10n ** 30n + 7n]) expect(parseToken(formatToken(v, { maxFraction: 18 }))).toBe(v);
  });
  it("sums bigints", () => expect(sum([1n, 2n, 3n])).toBe(6n));
});

describe("formatting", () => {
  it("formats numbers", () => {
    expect(percent(0.8312)).toBe("83.1%");
    expect(percent(null)).toBe("—");
    expect(loss(0.41234)).toBe("0.4123");
    expect(plural(1, "round")).toBe("1 round");
    expect(plural(2, "round")).toBe("2 rounds");
    expect(shortAddress("0x00000000000000000000000000000000000beef1")).toBe("0x0000…eef1");
    expect(duration(75)).toBe("1 min 15 s");
  });
  it("describes time", () => {
    expect(ago(1000, 1005)).toBe("just now");
    expect(ago(1000, 1000 + 180)).toBe("3 minutes ago");
    expect(ago(1000, 1000 + 3600)).toBe("1 hour ago");
  });
  it("checks addresses", () => {
    expect(isAddress("0x00000000000000000000000000000000000beef1")).toBe(true);
    expect(isAddress("0x123")).toBe(false);
  });
});

describe("routing", () => {
  it("parses hashes", () => {
    expect(parseHash("")).toEqual({ page: "network" });
    expect(parseHash("#/jobs/12")).toEqual({ page: "job", id: 12 });
    expect(parseHash("#/node")).toEqual({ page: "node", address: null });
    expect(parseHash("#/node/0xabc")).toEqual({ page: "node", address: "0xabc" });
    expect(parseHash("#/run")).toEqual({ page: "run" });
    expect(parseHash("#/jobs/x")).toEqual({ page: "missing", path: "jobs/x" });
  });
});

describe("API parsing", () => {
  it("parses a job with bigint amounts", () => {
    const j = parseJob(job);
    expect(j.spec.reward_per_round).toBe(40n * 10n ** 18n);
    expect(j.paid_total).toBe(200n * 10n ** 18n);
    expect(j.latest_val_accuracy).toBe(0.83);
  });
  it("keeps precision above 2^53", () => {
    const j = parseJob({ ...job, paid_total: "123456789012345678901234567890" });
    expect(j.paid_total).toBe(123456789012345678901234567890n);
  });
  it("accepts null metrics and lowercases addresses", () => {
    const j = parseJob({ ...job, latest_val_loss: null, latest_val_accuracy: null, sponsor: job.sponsor.toUpperCase().replace("0X", "0x") });
    expect(j.latest_val_loss).toBeNull();
    expect(j.sponsor).toBe(job.sponsor);
  });
  it("rejects wrong shapes with a path", () => {
    expect(() => parseJob({ ...job, id: "1" })).toThrow(ParseError);
    expect(() => parseJob({ ...job, paid_total: 5 })).toThrow(/paid_total/);
    expect(() => parseJob({ ...job, status: "weird" })).toThrow(/status/);
    expect(() => parseJob({ ...job, sponsor: "nope" })).toThrow(/sponsor/);
    expect(() => parseJob(null)).toThrow(ParseError);
  });
  it("parses the other payloads", () => {
    expect(parseStats(stats).rewards_allocated).toBe(200n * 10n ** 18n);
    expect(parseInfo(info).chain_id).toBe(31337);
    expect(parseInfo({ ...info, token: null }).token).toBeNull();
    expect(parseNode(node).stake).toBe(500n * 10n ** 18n);
    expect(parsePayout(payout).proof).toHaveLength(1);
    expect(parseRound(round).groups[1]?.reason).toMatch(/too far/);
    expect(() => parsePayout({ ...payout, proof: ["0x12"] })).toThrow(/proof/);
    expect(parseSpec(spec).dp?.noise_multiplier).toBe(1.1);
  });
});

describe("earnings split", () => {
  it("never overlaps buckets", () => {
    const row = splitClaim(parsePayout(payout)); // allocated 30, final 20, claimed 5
    expect(row.claimed).toBe(5n * 10n ** 18n);
    expect(row.claimable).toBe(15n * 10n ** 18n);
    expect(row.allocated).toBe(10n * 10n ** 18n);
    const t = totals([row]);
    expect(t.total).toBe(30n * 10n ** 18n);
    const held = totals([splitClaim(parsePayout({ ...payout, held: "7" }))]);
    expect(held.held).toBe(7n);
    expect(held.total).toBe(30n * 10n ** 18n); // undecided pay is not earned pay
  });
  it("copes with no final root and with fully claimed", () => {
    const none = splitClaim(parsePayout({ ...payout, cumulative_amount: "0", claimed: "0", proof: [] }));
    expect(none.claimable).toBe(0n);
    expect(none.allocated).toBe(30n * 10n ** 18n);
    const all = splitClaim(parsePayout({ ...payout, cumulative_amount: payout.allocated, claimed: payout.allocated }));
    expect(all.claimable).toBe(0n);
    expect(all.allocated).toBe(0n);
  });
  it("sums exactly across jobs", () => {
    const a = splitClaim(parsePayout({ ...payout, allocated: "1", cumulative_amount: "1", claimed: "0" }));
    const b = splitClaim(parsePayout({ ...payout, job_id: 2, allocated: "2", cumulative_amount: "0", claimed: "0" }));
    const t = totals([a, b]);
    expect(t).toEqual({ allocated: 2n, claimable: 1n, held: 0n, claimed: 0n, total: 3n });
  });
});

describe("job wording", () => {
  it("explains privacy per mode", () => {
    expect(privacySentence(parseSpec(spec))).toMatch(/never leaves your machine/);
    const compute = parseSpec({ ...spec, mode: "compute", dp: null, shard_sha256s: ["b".repeat(64)] });
    expect(privacySentence(compute)).toMatch(/de-identified.*1 shard.*20%/);
    expect(describeModel(parseSpec(spec))).toMatch(/64, 32 units/);
  });
});

describe("chart and stones", () => {
  it("fills stones proportionally and only completes when done", () => {
    expect(stoneCount(100)).toBe(12);
    expect(stoneCount(3)).toBe(3);
    expect(stonesFilled(0, 20, 12)).toBe(0);
    expect(stonesFilled(1, 100, 12)).toBe(1);
    expect(stonesFilled(99, 100, 12)).toBe(11);
    expect(stonesFilled(100, 100, 12)).toBe(12);
  });
  it("pads flat ranges and honours fixed domains", () => {
    expect(niceRange([0.5, 0.5])[0]).toBeLessThan(0.5);
    expect(niceRange([1, 2], [0, 1])).toEqual([0, 1]);
    expect(niceRange([0.01, 0.5])[0]).toBe(0);
  });
});

describe("wallet errors", () => {
  it("names a rejection plainly", () => {
    expect(explainError({ code: 4001 })).toMatch(/declined/);
    const e = Object.assign(new Error("long\nmore"), { shortMessage: "Short one" });
    expect(explainError(e)).toBe("Short one");
  });
});

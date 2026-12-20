import type { PayoutClaim } from "./api";
import { sum } from "./tokens";

export interface JobEarnings {
  jobId: number;
  /** Earned but not yet covered by a final payout root. */
  allocated: bigint;
  /** Covered by a final root and not yet paid out. */
  claimable: bigint;
  claimed: bigint;
  /** Not decided yet: part or all of it may still be paid. Never part of the total. */
  held: bigint;
  claim: PayoutClaim;
}

const nz = (v: bigint): bigint => (v < 0n ? 0n : v);

/**
 * Split one job's numbers into three buckets that never overlap:
 * claimed (paid), claimable (final root minus paid), allocated (everything after the final root).
 */
export function splitClaim(c: PayoutClaim): JobEarnings {
  const claimed = c.claimed;
  const final = c.cumulative_amount > claimed ? c.cumulative_amount : claimed;
  return {
    jobId: c.job_id,
    claimed,
    held: c.held,
    claimable: nz(c.cumulative_amount - claimed),
    allocated: nz(c.allocated - final),
    claim: c,
  };
}

export interface EarningsTotals { allocated: bigint; claimable: bigint; claimed: bigint; held: bigint; total: bigint }

export function totals(rows: readonly JobEarnings[]): EarningsTotals {
  const allocated = sum(rows.map((r) => r.allocated));
  const claimable = sum(rows.map((r) => r.claimable));
  const claimed = sum(rows.map((r) => r.claimed));
  const held = sum(rows.map((r) => r.held));
  return { allocated, claimable, claimed, held, total: allocated + claimable + claimed };
}

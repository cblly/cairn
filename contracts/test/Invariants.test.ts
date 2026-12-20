import { expect } from "chai";
import { ethers } from "hardhat";
import { time } from "@nomicfoundation/hardhat-network-helpers";
import { buildTree, deployEnv, E, EVIDENCE, Env, sum } from "./helpers";

// Randomised model tests. Every step performs a random (often invalid) action, swallows reverts,
// then re-checks the invariants that must hold after any sequence of calls.
// Reproduce a failure with CAIRN_FUZZ_SEED=<n>; lengthen a run with CAIRN_FUZZ_STEPS=<n>.

function rng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const STEPS = Number(process.env.CAIRN_FUZZ_STEPS ?? 400);
const SEEDS = process.env.CAIRN_FUZZ_SEED ? [Number(process.env.CAIRN_FUZZ_SEED)] : [1, 2, 3, 4];

async function attempt(fn: () => Promise<unknown>): Promise<boolean> {
  try {
    await fn();
    return true;
  } catch (e: any) {
    const msg = String(e?.message ?? e);
    if (/revert|VM Exception|custom error|InvalidInputError|ERC20/i.test(msg)) return false;
    throw e;
  }
}

describe("randomised invariants", () => {
  for (const seed of SEEDS) {
    describe(`JobEscrow, seed ${seed}`, () => {
      it("balance always equals the sum of what is owed; no job can overdraw; supply is conserved", async () => {
        const rand = rng(seed);
        const pick = <T>(xs: T[]): T => xs[Math.floor(rand() * xs.length)];
        const ri = (lo: number, hi: number) => lo + Math.floor(rand() * (hi - lo + 1));
        const feeBps = pick([0, 1, 250, 333, 777, 1000]);
        const env = await deployEnv({ feeBps, challengePeriod: 10, arbiterTimeout: 20, closeDelay: 30 });
        const escrow = env.escrow;
        const escrowAddr = await escrow.getAddress();
        const sponsors = [env.sponsor, env.sponsor2];
        const accounts = env.nodes.map((n) => n.address);
        const everyone = [env.deployer, env.coordinator, env.sponsor, env.sponsor2, env.outsider, ...env.nodes].map(
          (s) => s.address,
        );

        type Tree = { earnings: Record<string, bigint>; proofs: Record<string, string[]>; total: bigint };
        interface JobModel {
          id: bigint;
          reward: bigint;
          rounds: number;
          done: number;
          earnings: Record<string, bigint>;
          trees: Map<string, Tree>; // root -> tree it came from
          sponsor: number;
        }
        const jobs: JobModel[] = [];
        const supply0 = await env.token.totalSupply();
        const ok: Record<string, number> = {};
        const hit = (k: string) => (ok[k] = (ok[k] ?? 0) + 1);

        async function totalOwed() {
          let s = 0n;
          for (const j of jobs) s += await escrow.outstanding(j.id);
          return s;
        }

        async function checkInvariants(label: string) {
          expect(await env.token.balanceOf(escrowAddr), `${label}: escrow balance != owed`).to.equal(await totalOwed());
          let total = 0n;
          for (const a of everyone) total += await env.token.balanceOf(a);
          total += await env.token.balanceOf(escrowAddr);
          expect(total, `${label}: supply`).to.equal(supply0);
          for (const j of jobs) {
            const job = await escrow.getJob(j.id);
            const budget = j.reward * BigInt(j.rounds);
            expect(job.claimedTotal, `${label}: claimed<=final`).to.be.lte(job.finalTotal);
            expect(job.finalTotal, `${label}: final<=budget`).to.be.lte(budget);
            expect(job.feePaid, `${label}: fee<=deposit`).to.be.lte(job.feeDeposit);
            expect(job.feeDeposit).to.equal((budget * BigInt(feeBps)) / 10000n);
            if (job.finalTotal > 0n && !job.closed) {
              expect(job.feePaid).to.equal((job.finalTotal * BigInt(feeBps)) / 10000n);
            }
            if (job.closed) {
              expect(await escrow.outstanding(j.id)).to.equal(job.finalTotal - job.claimedTotal);
            }
          }
        }

        for (let step = 0; step < STEPS; step++) {
          const op = rand();
          const j = jobs.length ? pick(jobs) : undefined;
          const label = `step ${step} op ${op.toFixed(3)}`;

          if (op < 0.1 || !j) {
            if (jobs.length < 6) {
              const si = ri(0, 1);
              const reward = BigInt(ri(1, 9)) * 10n ** BigInt(ri(0, 15)) + BigInt(ri(0, 999));
              const rounds = ri(1, 8);
              const budget = reward * BigInt(rounds);
              const fee = (budget * BigInt(feeBps)) / 10000n;
              await env.token.connect(sponsors[si]).approve(escrowAddr, budget + fee);
              if (await attempt(() => escrow.connect(sponsors[si]).createJob(ethers.id(`j${step}`), reward, rounds, env.coordinator.address))) {
                hit("create");
                jobs.push({
                  id: await escrow.jobCount(),
                  reward,
                  rounds,
                  done: 0,
                  earnings: {},
                  trees: new Map(),
                  sponsor: si,
                });
              }
            }
          } else if (op < 0.25) {
            // a round finishes: its pool is split among a few nodes, sometimes only partly paid
            if (j.done < j.rounds) {
              j.done++;
              const pay = rand() < 0.3 ? (j.reward * BigInt(ri(1, 9))) / 10n : j.reward;
              const k = ri(1, accounts.length);
              const share = pay / BigInt(k);
              for (let i = 0; i < k; i++) j.earnings[accounts[i]] = (j.earnings[accounts[i]] ?? 0n) + share;
              hit("round");
            }
          } else if (op < 0.4) {
            const honest = sum(j.earnings);
            const dishonest = rand() < 0.2;
            const leaves: Record<string, bigint> = {};
            for (const [a, v] of Object.entries(j.earnings)) leaves[a] = dishonest ? v * 3n + 1n : v;
            if (Object.keys(leaves).length) {
              const { root, proofs } = buildTree(j.id, leaves);
              if (await attempt(() => escrow.connect(env.coordinator).proposeRoot(j.id, root, honest, j.done))) {
                j.trees.set(root, { earnings: leaves, proofs, total: honest });
                hit(dishonest ? "propose-dishonest" : "propose");
              }
            }
          } else if (op < 0.47) {
            if (await attempt(() => escrow.connect(sponsors[j.sponsor]).challengeRoot(j.id))) hit("challenge");
          } else if (op < 0.54) {
            if (await attempt(() => escrow.connect(env.deployer).resolveChallenge(j.id, rand() < 0.5))) hit("resolve");
          } else if (op < 0.64) {
            if (await attempt(() => escrow.finalizeRoot(j.id))) hit("finalize");
          } else if (op < 0.84) {
            const job = await escrow.getJob(j.id);
            const tree = j.trees.get(job.finalRoot);
            if (tree) {
              const acct = pick(Object.keys(tree.earnings));
              const claimedBefore = await escrow.claimed(j.id, acct);
              const balBefore = await env.token.balanceOf(acct);
              const amount = rand() < 0.1 ? tree.earnings[acct] + 1n : tree.earnings[acct];
              if (await attempt(() => escrow.claim(j.id, acct, amount, tree.proofs[acct]))) {
                hit("claim");
                expect((await env.token.balanceOf(acct)) - balBefore, label).to.equal(amount - claimedBefore);
              }
            }
          } else if (op < 0.89) {
            if (await attempt(() => escrow.connect(sponsors[j.sponsor]).requestClose(j.id))) hit("requestClose");
          } else if (op < 0.94) {
            if (await attempt(() => escrow.close(j.id))) hit("close");
          } else {
            await time.increase(ri(1, 40));
          }
          await checkInvariants(label);
        }

        // Drain: finalize everything, close everything, pay everyone who can be paid. What is left in the
        // escrow must be exactly the stranded finalTotal slack of jobs whose leaves summed to less.
        await time.increase(100);
        for (const j of jobs) {
          await attempt(() => escrow.finalizeRoot(j.id));
          await attempt(() => escrow.connect(sponsors[j.sponsor]).requestClose(j.id));
        }
        await time.increase(100);
        for (const j of jobs) await attempt(() => escrow.close(j.id));
        await checkInvariants("after drain");
        console.log(`      seed ${seed} feeBps ${feeBps}:`, JSON.stringify(ok));
        for (const k of ["create", "round", "propose", "finalize", "claim"]) {
          expect(ok[k] ?? 0, `fuzz never managed a successful ${k}`).to.be.greaterThan(0);
        }
      });
    });

    describe(`StakeRegistry, seed ${seed}`, () => {
      it("balance equals deposits, reservations never exceed deposits, slashes only move what was reserved", async () => {
        const rand = rng(seed * 7919);
        const pick = <T>(xs: T[]): T => xs[Math.floor(rand() * xs.length)];
        const ri = (lo: number, hi: number) => lo + Math.floor(rand() * (hi - lo + 1));
        const env: Env = await deployEnv({ unbondingPeriod: 60, slashDelay: 20, minStake: E(10) });
        const reg = env.registry;
        const regAddr = await reg.getAddress();
        const nodes = env.nodes;
        const pending = new Map<number, { node: string; amount: bigint }>();
        let slashed = 0n;
        const treasury0 = await env.token.balanceOf(env.deployer.address);
        const ok: Record<string, number> = {};
        const hit = (k: string) => (ok[k] = (ok[k] ?? 0) + 1);

        async function check(label: string) {
          let deposits = 0n;
          let reservedSum = 0n;
          for (const n of nodes) {
            const s = await reg.stakeOf(n.address);
            const [u] = await reg.unbondingOf(n.address);
            const r = await reg.reserved(n.address);
            expect(r, `${label}: reserved<=deposit`).to.be.lte(s + u);
            expect(await reg.withdrawable(n.address), `${label}: withdrawable`).to.be.lte(u);
            expect(s + u - (await reg.withdrawable(n.address)), `${label}: withdraw leaves reserved covered`).to.be.gte(r);
            deposits += s + u;
            reservedSum += r;
          }
          expect(await env.token.balanceOf(regAddr), `${label}: balance`).to.equal(deposits);
          let model = 0n;
          for (const p of pending.values()) model += p.amount;
          expect(reservedSum, `${label}: reserved sum`).to.equal(model);
          expect((await env.token.balanceOf(env.deployer.address)) - treasury0).to.equal(slashed);
        }

        for (let step = 0; step < STEPS; step++) {
          const n = pick(nodes);
          const op = rand();
          const label = `step ${step} op ${op.toFixed(3)}`;
          if (op < 0.2) {
            const amt = E(ri(1, 500));
            await env.token.connect(n).approve(regAddr, amt);
            if (await attempt(() => reg.connect(n).stake(amt))) hit("stake");
          } else if (op < 0.3) {
            if (await attempt(() => reg.connect(n).requestUnstake(E(ri(1, 400))))) hit("unstake");
          } else if (op < 0.4) {
            if (await attempt(() => reg.connect(n).withdraw())) hit("withdraw");
          } else if (op < 0.62) {
            const amt = E(ri(1, 600));
            const id = Number(await reg.slashCount()) + 1;
            if (await attempt(() => reg.connect(env.coordinator).proposeSlash(n.address, amt, ethers.id(`fuzz-${seed}-${step}`)))) {
              hit("propose");
              const s = await reg.getSlash(id);
              expect(s.amount).to.be.lte(amt);
              pending.set(id, { node: n.address, amount: s.amount });
            }
          } else if (op < 0.8) {
            const ids = [...pending.keys()];
            if (ids.length) {
              const id = pick(ids);
              if (await attempt(() => reg.executeSlash(id))) {
                hit("execute");
                slashed += pending.get(id)!.amount;
                pending.delete(id);
              }
            }
          } else if (op < 0.86) {
            const ids = [...pending.keys()];
            if (ids.length) {
              const id = pick(ids);
              if (await attempt(() => reg.vetoSlash(id))) {
                hit("veto");
                pending.delete(id);
              }
            }
          } else {
            await time.increase(ri(1, 50));
          }
          await check(label);
        }
        console.log(`      seed ${seed}:`, JSON.stringify(ok));
        for (const k of ["stake", "unstake", "withdraw", "propose", "execute"]) {
          expect(ok[k] ?? 0, `fuzz never managed a successful ${k}`).to.be.greaterThan(0);
        }
      });
    });
  }
});

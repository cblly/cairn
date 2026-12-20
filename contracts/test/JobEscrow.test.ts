import { expect } from "chai";
import { ethers } from "hardhat";
import { loadFixture, time } from "@nomicfoundation/hardhat-network-helpers";
import { buildTree, deployEnv, E, Env, newJob, proposeAndFinalize, SPEC, ZERO32 } from "./helpers";

const fixture = () => deployEnv();

describe("JobEscrow", () => {
  let env: Env;
  let escrowAddr: string;
  const bal = (a: string) => env.token.balanceOf(a);

  beforeEach(async () => {
    env = await loadFixture(fixture);
    escrowAddr = await env.escrow.getAddress();
  });

  const A = () => env.nodes[0].address;
  const B = () => env.nodes[1].address;
  const C = () => env.nodes[2].address;

  describe("constructor", () => {
    it("caps feeBps at 1000", async () => {
      const f = await ethers.getContractFactory("JobEscrow");
      const t = await env.token.getAddress();
      const d = env.deployer.address;
      await f.deploy(t, 1000, d, 10, 10, 20, d);
      await expect(f.deploy(t, 1001, d, 10, 10, 20, d)).to.be.revertedWithCustomError(f, "FeeTooHigh");
      await expect(f.deploy(t, 65535, d, 10, 10, 20, d)).to.be.revertedWithCustomError(f, "FeeTooHigh");
    });
    it("requires closeDelay > challengePeriod and non-zero periods", async () => {
      const f = await ethers.getContractFactory("JobEscrow");
      const t = await env.token.getAddress();
      const d = env.deployer.address;
      await expect(f.deploy(t, 0, d, 10, 10, 10, d)).to.be.revertedWithCustomError(f, "InvalidPeriods");
      await expect(f.deploy(t, 0, d, 10, 10, 9, d)).to.be.revertedWithCustomError(f, "InvalidPeriods");
      await expect(f.deploy(t, 0, d, 10, 10, 19, d)).to.be.revertedWithCustomError(f, "InvalidPeriods");
      await f.deploy(t, 0, d, 10, 10, 20, d);
      await expect(f.deploy(t, 0, d, 0, 10, 20, d)).to.be.revertedWithCustomError(f, "InvalidPeriods");
      await expect(f.deploy(t, 0, d, 10, 0, 20, d)).to.be.revertedWithCustomError(f, "InvalidPeriods");
    });
    it("rejects zero addresses", async () => {
      const f = await ethers.getContractFactory("JobEscrow");
      const t = await env.token.getAddress();
      const d = env.deployer.address;
      const z = ethers.ZeroAddress;
      await expect(f.deploy(z, 0, d, 10, 10, 20, d)).to.be.revertedWithCustomError(f, "ZeroAddress");
      await expect(f.deploy(t, 0, z, 10, 10, 20, d)).to.be.revertedWithCustomError(f, "ZeroAddress");
      await expect(f.deploy(t, 0, d, 10, 10, 20, z)).to.be.revertedWithCustomError(f, "ZeroAddress");
    });
  });

  describe("createJob", () => {
    it("pulls budget plus fee, ids start at 1, stores the job", async () => {
      const before = await bal(env.sponsor.address);
      const id = await newJob(env, { reward: E(100), rounds: 10 });
      expect(id).to.equal(1n);
      expect(before - (await bal(env.sponsor.address))).to.equal(E(1000) + E(25));
      expect(await bal(escrowAddr)).to.equal(E(1025));
      const j = await env.escrow.getJob(1);
      expect(j.sponsor).to.equal(env.sponsor.address);
      expect(j.coordinator).to.equal(env.coordinator.address);
      expect(j.specHash).to.equal(SPEC);
      expect(j.rewardPerRound).to.equal(E(100));
      expect(j.rounds).to.equal(10n);
      expect(j.feeDeposit).to.equal(E(25));
      expect(j.closed).to.equal(false);
      expect(j.finalRoot).to.equal(ZERO32);
      expect(await newJob(env)).to.equal(2n);
    });

    it("emits JobCreated", async () => {
      await env.token.connect(env.sponsor).approve(escrowAddr, E(2050));
      await expect(env.escrow.connect(env.sponsor).createJob(SPEC, E(100), 20, env.coordinator.address))
        .to.emit(env.escrow, "JobCreated")
        .withArgs(1, env.sponsor.address, env.coordinator.address, SPEC, E(100), 20, E(50));
    });

    it("rejects bad parameters and missing allowance", async () => {
      await env.token.connect(env.sponsor).approve(escrowAddr, E(10_000));
      const e = env.escrow.connect(env.sponsor);
      await expect(e.createJob(SPEC, 0, 5, env.coordinator.address)).to.be.revertedWithCustomError(env.escrow, "ZeroAmount");
      await expect(e.createJob(SPEC, 5, 0, env.coordinator.address)).to.be.revertedWithCustomError(env.escrow, "ZeroAmount");
      await expect(e.createJob(SPEC, 5, 5, ethers.ZeroAddress)).to.be.revertedWithCustomError(env.escrow, "ZeroAddress");
      await expect(e.createJob(SPEC, ethers.MaxUint256, 2, env.coordinator.address)).to.be.reverted; // overflow
      await expect(env.escrow.connect(env.outsider).createJob(SPEC, E(1), 1, env.coordinator.address)).to.be.reverted;
    });

    it("rounds the fee down", async () => {
      const f = await ethers.getContractFactory("JobEscrow");
      const esc = await f.deploy(await env.token.getAddress(), 333, env.deployer.address, 10, 10, 20, env.deployer.address);
      await env.token.connect(env.sponsor).approve(await esc.getAddress(), 1_000_000);
      await esc.connect(env.sponsor).createJob(SPEC, 7, 3, env.coordinator.address); // 21 * 333 / 10000 = 0
      expect((await esc.getJob(1)).feeDeposit).to.equal(0n);
      await esc.connect(env.sponsor).createJob(SPEC, 1_001, 3, env.coordinator.address); // 3003 * 333 / 10000 = 99
      expect((await esc.getJob(2)).feeDeposit).to.equal(99n);
    });

    it("unknown jobs revert", async () => {
      await expect(env.escrow.getJob(0)).to.be.revertedWithCustomError(env.escrow, "UnknownJob");
      await expect(env.escrow.getJob(5)).to.be.revertedWithCustomError(env.escrow, "UnknownJob");
      await expect(env.escrow.getPendingRoot(5)).to.be.revertedWithCustomError(env.escrow, "UnknownJob");
      await expect(env.escrow.connect(env.sponsor).requestClose(5)).to.be.revertedWithCustomError(env.escrow, "UnknownJob");
      await expect(env.escrow.finalizeRoot(5)).to.be.revertedWithCustomError(env.escrow, "UnknownJob");
    });
  });

  describe("proposeRoot", () => {
    beforeEach(async () => {
      await newJob(env, { reward: E(100), rounds: 10 });
    });
    const root = ethers.id("root");

    it("is coordinator-only", async () => {
      for (const s of [env.sponsor, env.outsider, env.deployer]) {
        await expect(env.escrow.connect(s).proposeRoot(1, root, E(100), 1)).to.be.revertedWithCustomError(
          env.escrow,
          "NotCoordinator",
        );
      }
    });

    it("validates totals and rounds", async () => {
      const c = env.escrow.connect(env.coordinator);
      await expect(c.proposeRoot(1, ZERO32, E(100), 1)).to.be.revertedWithCustomError(env.escrow, "TotalNotIncreasing");
      await expect(c.proposeRoot(1, root, 0, 1)).to.be.revertedWithCustomError(env.escrow, "TotalNotIncreasing");
      await expect(c.proposeRoot(1, root, E(100) + 1n, 1)).to.be.revertedWithCustomError(env.escrow, "TotalExceedsRounds");
      await expect(c.proposeRoot(1, root, E(100), 11)).to.be.revertedWithCustomError(env.escrow, "RoundsOutOfRange");
      await expect(c.proposeRoot(1, root, E(2000), 11)).to.be.revertedWithCustomError(env.escrow, "RoundsOutOfRange");
      await expect(c.proposeRoot(9, root, E(100), 1)).to.be.revertedWithCustomError(env.escrow, "UnknownJob");
    });

    it("allows one pending root at a time and reports it", async () => {
      const c = env.escrow.connect(env.coordinator);
      await expect(c.proposeRoot(1, root, E(100), 1)).to.emit(env.escrow, "RootProposed");
      await expect(c.proposeRoot(1, root, E(200), 2)).to.be.revertedWithCustomError(env.escrow, "RootAlreadyPending");
      const p = await env.escrow.getPendingRoot(1);
      expect(p.exists).to.equal(true);
      expect(p.root).to.equal(root);
      expect(p.cumulativeTotal).to.equal(E(100));
      expect(p.roundsCompleted).to.equal(1n);
      expect(p.challenged).to.equal(false);
      expect(p.finalizableAt).to.equal(p.proposedAt + BigInt(env.p.challengePeriod));
    });

    it("totals and rounds can never go down or stand still", async () => {
      await proposeAndFinalize(env, 1n, { [A()]: E(300) }, 3);
      const c = env.escrow.connect(env.coordinator);
      await expect(c.proposeRoot(1, root, E(300), 3)).to.be.revertedWithCustomError(env.escrow, "TotalNotIncreasing");
      await expect(c.proposeRoot(1, root, E(200), 3)).to.be.revertedWithCustomError(env.escrow, "TotalNotIncreasing");
      await expect(c.proposeRoot(1, root, E(350), 2)).to.be.revertedWithCustomError(env.escrow, "RoundsOutOfRange");
      await c.proposeRoot(1, root, E(301), 4);
    });
  });

  describe("challenge flow", () => {
    let earnings: Record<string, bigint>;
    beforeEach(async () => {
      await newJob(env, { reward: E(100), rounds: 10 });
      earnings = { [A()]: E(60), [B()]: E(40) };
      const { root } = buildTree(1n, earnings);
      await env.escrow.connect(env.coordinator).proposeRoot(1, root, E(100), 1);
    });

    it("cannot finalize before the challenge period ends", async () => {
      await expect(env.escrow.finalizeRoot(1)).to.be.revertedWithCustomError(env.escrow, "NotFinalizable");
      await time.increase(env.p.challengePeriod - 20);
      await expect(env.escrow.finalizeRoot(1)).to.be.revertedWithCustomError(env.escrow, "NotFinalizable");
      await time.increase(20);
      await env.escrow.connect(env.outsider).finalizeRoot(1); // anyone
    });

    it("only the sponsor may challenge, and only once", async () => {
      await expect(env.escrow.connect(env.outsider).challengeRoot(1)).to.be.revertedWithCustomError(env.escrow, "NotSponsor");
      await expect(env.escrow.connect(env.coordinator).challengeRoot(1)).to.be.revertedWithCustomError(
        env.escrow,
        "NotSponsor",
      );
      await env.escrow.connect(env.sponsor).challengeRoot(1);
      await expect(env.escrow.connect(env.sponsor).challengeRoot(1)).to.be.revertedWithCustomError(
        env.escrow,
        "AlreadyChallenged",
      );
    });

    it("rejects a challenge after the window", async () => {
      await time.increase(env.p.challengePeriod);
      await expect(env.escrow.connect(env.sponsor).challengeRoot(1)).to.be.revertedWithCustomError(
        env.escrow,
        "ChallengeWindowOver",
      );
    });

    it("no challenge or finalize without a pending root", async () => {
      await time.increase(env.p.challengePeriod);
      await env.escrow.finalizeRoot(1);
      await expect(env.escrow.connect(env.sponsor).challengeRoot(1)).to.be.revertedWithCustomError(
        env.escrow,
        "NoPendingRoot",
      );
      await expect(env.escrow.finalizeRoot(1)).to.be.revertedWithCustomError(env.escrow, "NoPendingRoot");
    });

    it("a challenged root cannot be finalized until the arbiter rules or the timeout passes", async () => {
      await env.escrow.connect(env.sponsor).challengeRoot(1);
      await time.increase(env.p.challengePeriod + 1);
      await expect(env.escrow.finalizeRoot(1)).to.be.revertedWithCustomError(env.escrow, "NotFinalizable");
      await time.increase(env.p.arbiterTimeout);
      await env.escrow.finalizeRoot(1);
      expect((await env.escrow.getJob(1)).finalTotal).to.equal(E(100));
    });

    it("arbiter accepting makes it finalizable immediately", async () => {
      await env.escrow.connect(env.sponsor).challengeRoot(1);
      await expect(env.escrow.resolveChallenge(1, true)).to.emit(env.escrow, "ChallengeResolved");
      expect((await env.escrow.getPendingRoot(1)).challenged).to.equal(false);
      await env.escrow.finalizeRoot(1);
      expect((await env.escrow.getJob(1)).finalTotal).to.equal(E(100));
    });

    it("arbiter rejecting discards the root and lets the coordinator try again", async () => {
      await env.escrow.connect(env.sponsor).challengeRoot(1);
      await env.escrow.resolveChallenge(1, false);
      expect((await env.escrow.getPendingRoot(1)).exists).to.equal(false);
      await expect(env.escrow.finalizeRoot(1)).to.be.revertedWithCustomError(env.escrow, "NoPendingRoot");
      const { root } = buildTree(1n, { [A()]: E(50), [B()]: E(50) });
      await env.escrow.connect(env.coordinator).proposeRoot(1, root, E(100), 1);
    });

    it("only the arbiter resolves, only challenged roots", async () => {
      await expect(env.escrow.resolveChallenge(1, true)).to.be.revertedWithCustomError(env.escrow, "NotChallenged");
      await env.escrow.connect(env.sponsor).challengeRoot(1);
      await expect(env.escrow.connect(env.sponsor).resolveChallenge(1, false)).to.be.revertedWithCustomError(
        env.escrow,
        "AccessControlUnauthorizedAccount",
      );
      await expect(env.escrow.connect(env.coordinator).resolveChallenge(1, true)).to.be.revertedWithCustomError(
        env.escrow,
        "AccessControlUnauthorizedAccount",
      );
    });

    it("a sponsor cannot stall pay forever by challenging", async () => {
      await env.escrow.connect(env.sponsor).challengeRoot(1);
      await time.increase(env.p.arbiterTimeout);
      await env.escrow.finalizeRoot(1);
      const { proofs } = buildTree(1n, earnings);
      await env.escrow.claim(1, A(), E(60), proofs[A()]);
      expect(await bal(A())).to.equal(E(1_000_060));
    });
  });

  describe("fees", () => {
    it("charges the fee on newly finalized amounts and never more than the deposit", async () => {
      const f = await ethers.getContractFactory("JobEscrow");
      const esc = await f.deploy(await env.token.getAddress(), 333, env.deployer.address, 10, 10, 20, env.deployer.address);
      const reward = 1_000_000_007n; // chosen to make rounding bite
      const rounds = 7;
      await env.token.connect(env.sponsor).approve(await esc.getAddress(), E(1_000_000));
      await esc.connect(env.sponsor).createJob(SPEC, reward, rounds, env.coordinator.address);
      const job = await esc.getJob(1);
      let paidFee = 0n;
      const t0 = await env.token.balanceOf(env.deployer.address);
      let total = 0n;
      for (let r = 1; r <= rounds; r++) {
        total += reward;
        const { root } = buildTree(1n, { [A()]: total });
        await esc.connect(env.coordinator).proposeRoot(1, root, total, r);
        await time.increase(10);
        await esc.finalizeRoot(1);
        paidFee = (await env.token.balanceOf(env.deployer.address)) - t0;
        expect(paidFee).to.equal((total * 333n) / 10000n);
        expect(paidFee).to.be.lte(job.feeDeposit);
      }
      expect(paidFee).to.equal(job.feeDeposit);
    });

    it("fee on each finalization matches the event", async () => {
      await newJob(env, { reward: E(100), rounds: 10 });
      const { root } = buildTree(1n, { [A()]: E(400) });
      await env.escrow.connect(env.coordinator).proposeRoot(1, root, E(400), 4);
      await time.increase(env.p.challengePeriod);
      await expect(env.escrow.finalizeRoot(1))
        .to.emit(env.escrow, "RootFinalized")
        .withArgs(1, root, E(400), 4, E(10));
    });
  });

  describe("claim", () => {
    let proofs: Record<string, string[]>;
    beforeEach(async () => {
      await newJob(env, { reward: E(100), rounds: 10 });
      ({ proofs } = await proposeAndFinalize(env, 1n, { [A()]: E(60), [B()]: E(40) }, 1));
    });

    it("pays, once", async () => {
      await expect(env.escrow.connect(env.outsider).claim(1, A(), E(60), proofs[A()]))
        .to.emit(env.escrow, "Claimed")
        .withArgs(1, A(), E(60), E(60));
      expect(await env.escrow.claimed(1, A())).to.equal(E(60));
      await expect(env.escrow.claim(1, A(), E(60), proofs[A()])).to.be.revertedWithCustomError(env.escrow, "NothingToClaim");
    });

    it("rejects wrong amount, wrong account, bad proof", async () => {
      await expect(env.escrow.claim(1, A(), E(61), proofs[A()])).to.be.revertedWithCustomError(env.escrow, "InvalidProof");
      await expect(env.escrow.claim(1, C(), E(60), proofs[A()])).to.be.revertedWithCustomError(env.escrow, "InvalidProof");
      await expect(env.escrow.claim(1, A(), E(60), proofs[B()])).to.be.revertedWithCustomError(env.escrow, "InvalidProof");
      await expect(env.escrow.claim(1, A(), E(60), [])).to.be.revertedWithCustomError(env.escrow, "InvalidProof");
      await expect(env.escrow.claim(1, A(), E(60), [ethers.id("x")])).to.be.revertedWithCustomError(
        env.escrow,
        "InvalidProof",
      );
    });

    it("pays only the difference as cumulative amounts grow", async () => {
      await env.escrow.claim(1, A(), E(60), proofs[A()]);
      const next = await proposeAndFinalize(env, 1n, { [A()]: E(150), [B()]: E(50) }, 2);
      // the old leaf was only valid under the old root
      await expect(env.escrow.claim(1, A(), E(60), proofs[A()])).to.be.revertedWithCustomError(env.escrow, "InvalidProof");
      const before = await bal(A());
      await env.escrow.claim(1, A(), E(150), next.proofs[A()]);
      expect((await bal(A())) - before).to.equal(E(90));
      await env.escrow.claim(1, B(), E(50), next.proofs[B()]);
      expect(await env.escrow.claimed(1, B())).to.equal(E(50));
    });

    it("fails before any root is final", async () => {
      await newJob(env);
      await expect(env.escrow.claim(2, A(), 1, [])).to.be.revertedWithCustomError(env.escrow, "NoFinalRoot");
    });

    it("a proof for one job never works on another job", async () => {
      await newJob(env, { reward: E(100), rounds: 10 }); // job 2
      await proposeAndFinalize(env, 2n, { [C()]: E(100) }, 1);
      await expect(env.escrow.claim(2, A(), E(60), proofs[A()])).to.be.revertedWithCustomError(env.escrow, "InvalidProof");
    });

    it("a root whose leaves exceed the finalized total cannot overdraw the job", async () => {
      await newJob(env, { reward: E(100), rounds: 10 }); // job 2: a coordinator lies about leaves
      const lie = { [A()]: E(90), [B()]: E(90) }; // leaves sum to 180, total declared 100
      const { root, proofs: pr } = buildTree(2n, lie);
      await env.escrow.connect(env.coordinator).proposeRoot(2, root, E(100), 1);
      await time.increase(env.p.challengePeriod);
      await env.escrow.finalizeRoot(2);
      await env.escrow.claim(2, A(), E(90), pr[A()]);
      await expect(env.escrow.claim(2, B(), E(90), pr[B()])).to.be.revertedWithCustomError(env.escrow, "ExceedsFinalTotal");
      // job 1 is untouched: 1000 budget + 25 fee deposit - 2.5 fee on its 100 finalized
      expect(await env.escrow.outstanding(1)).to.equal(E(1000) + E(25) - E(2.5));
      expect(await bal(escrowAddr)).to.equal((await env.escrow.outstanding(1)) + (await env.escrow.outstanding(2)));
    });

    it("works with a six-decimal stablecoin as the payment token", async () => {
      const usd = await (await ethers.getContractFactory("MockERC20")).deploy("USD", "USD", 6);
      const esc = await (await ethers.getContractFactory("JobEscrow")).deploy(
        await usd.getAddress(),
        100,
        env.deployer.address,
        10,
        10,
        20,
        env.deployer.address,
      );
      await usd.mint(env.sponsor.address, 10_000_000n);
      await usd.connect(env.sponsor).approve(await esc.getAddress(), 10_000_000n);
      await esc.connect(env.sponsor).createJob(SPEC, 1_000_003n, 4, env.coordinator.address);
      const { root, proofs: pr } = buildTree(1n, { [A()]: 2_000_006n });
      await esc.connect(env.coordinator).proposeRoot(1, root, 2_000_006n, 2);
      await time.increase(10);
      await esc.finalizeRoot(1);
      await esc.claim(1, A(), 2_000_006n, pr[A()]);
      expect(await usd.balanceOf(A())).to.equal(2_000_006n);
      expect(await usd.balanceOf(env.deployer.address)).to.equal(20_000n); // 1% of 2_000_006, rounded down
    });
  });

  describe("closing", () => {
    beforeEach(async () => {
      await newJob(env, { reward: E(100), rounds: 10 });
    });

    it("is sponsor-only, once, and gated by the delay", async () => {
      await expect(env.escrow.connect(env.outsider).requestClose(1)).to.be.revertedWithCustomError(env.escrow, "NotSponsor");
      await expect(env.escrow.close(1)).to.be.revertedWithCustomError(env.escrow, "CloseNotRequested");
      await env.escrow.connect(env.sponsor).requestClose(1);
      await expect(env.escrow.connect(env.sponsor).requestClose(1)).to.be.revertedWithCustomError(
        env.escrow,
        "CloseAlreadyRequested",
      );
      await expect(env.escrow.close(1)).to.be.revertedWithCustomError(env.escrow, "CloseNotReady");
      await time.increase(env.p.closeDelay);
      await env.escrow.connect(env.outsider).close(1); // anyone may trigger; money goes to the sponsor
      await expect(env.escrow.close(1)).to.be.revertedWithCustomError(env.escrow, "JobIsClosed");
      await expect(env.escrow.connect(env.sponsor).requestClose(1)).to.be.revertedWithCustomError(env.escrow, "JobIsClosed");
    });

    it("refunds budget and the whole fee when nothing was finalized", async () => {
      const before = await bal(env.sponsor.address);
      await env.escrow.connect(env.sponsor).requestClose(1);
      await time.increase(env.p.closeDelay);
      await expect(env.escrow.close(1))
        .to.emit(env.escrow, "JobClosed")
        .withArgs(1, env.sponsor.address, E(1000), E(25));
      expect((await bal(env.sponsor.address)) - before).to.equal(E(1025));
      expect(await bal(escrowAddr)).to.equal(0n);
    });

    it("refunds only what was never finalized, with its fee, and leaves earned rewards claimable", async () => {
      const { proofs } = await proposeAndFinalize(env, 1n, { [A()]: E(150), [B()]: E(50) }, 2);
      const sponsorBefore = await bal(env.sponsor.address);
      await env.escrow.connect(env.sponsor).requestClose(1);
      await time.increase(env.p.closeDelay);
      await env.escrow.close(1);
      // refund: 800 unfinalized + (25 - 5) fee that was never charged
      expect((await bal(env.sponsor.address)) - sponsorBefore).to.equal(E(800) + E(20));
      expect(await bal(escrowAddr)).to.equal(E(200)); // exactly the finalized rewards
      await env.escrow.claim(1, A(), E(150), proofs[A()]); // claims after close still pay
      await env.escrow.claim(1, B(), E(50), proofs[B()]);
      expect(await bal(escrowAddr)).to.equal(0n);
      expect(await env.escrow.outstanding(1)).to.equal(0n);
    });

    it("dust: fees plus refund plus payouts equal the deposit exactly", async () => {
      const f = await ethers.getContractFactory("JobEscrow");
      const esc = await f.deploy(await env.token.getAddress(), 777, env.deployer.address, 10, 10, 20, env.deployer.address);
      const reward = 123_456_789_123n;
      await env.token.connect(env.sponsor).approve(await esc.getAddress(), E(1_000));
      const sBefore = await env.token.balanceOf(env.sponsor.address);
      const tBefore = await env.token.balanceOf(env.deployer.address);
      await esc.connect(env.sponsor).createJob(SPEC, reward, 9, env.coordinator.address);
      const { root, proofs } = buildTree(1n, { [A()]: reward * 4n });
      await esc.connect(env.coordinator).proposeRoot(1, root, reward * 4n, 4);
      await time.increase(10);
      await esc.finalizeRoot(1);
      await esc.connect(env.sponsor).requestClose(1);
      await time.increase(20);
      await esc.close(1);
      await esc.claim(1, A(), reward * 4n, proofs[A()]);
      const sponsorNet = sBefore - (await env.token.balanceOf(env.sponsor.address));
      const treasuryGain = (await env.token.balanceOf(env.deployer.address)) - tBefore;
      const nodeGain = (await env.token.balanceOf(A())) - E(1_000_000);
      expect(sponsorNet).to.equal(treasuryGain + nodeGain); // nothing created, nothing lost
      expect(treasuryGain).to.equal((reward * 4n * 777n) / 10000n);
      expect(await env.token.balanceOf(await esc.getAddress())).to.equal(0n);
    });

    it("cannot close while a root is pending", async () => {
      const { root } = buildTree(1n, { [A()]: E(100) });
      await env.escrow.connect(env.coordinator).proposeRoot(1, root, E(100), 1);
      await env.escrow.connect(env.sponsor).requestClose(1);
      await time.increase(env.p.closeDelay + 1); // finalizable by now, but not yet finalized
      await expect(env.escrow.close(1)).to.be.revertedWithCustomError(env.escrow, "RootStillPending");
      await env.escrow.finalizeRoot(1);
      await time.increase(env.p.closeDelay); // finalizing restarted the clock
      await env.escrow.close(1);
    });

    it("a challenged root blocks close until resolved", async () => {
      const { root } = buildTree(1n, { [A()]: E(100) });
      await env.escrow.connect(env.coordinator).proposeRoot(1, root, E(100), 1);
      await env.escrow.connect(env.sponsor).challengeRoot(1);
      await env.escrow.connect(env.sponsor).requestClose(1);
      await time.increase(env.p.closeDelay);
      await expect(env.escrow.close(1)).to.be.revertedWithCustomError(env.escrow, "RootStillPending");
      await env.escrow.resolveChallenge(1, false);
      await time.increase(env.p.closeDelay); // a ruling restarts the clock
      await env.escrow.close(1);
      expect(await bal(escrowAddr)).to.equal(0n);
    });

    it("a coordinator cannot keep proposing roots to block close forever", async () => {
      await env.escrow.connect(env.sponsor).requestClose(1);
      await time.increase(env.p.closeDelay - env.p.challengePeriod + 1);
      const { root } = buildTree(1n, { [A()]: E(100) });
      await expect(env.escrow.connect(env.coordinator).proposeRoot(1, root, E(100), 1)).to.be.revertedWithCustomError(
        env.escrow,
        "ProposalWindowClosed",
      );
      await time.increase(env.p.challengePeriod);
      await env.escrow.close(1);
    });

    it("a root proposed inside the post-request window can still be finalized before close", async () => {
      await env.escrow.connect(env.sponsor).requestClose(1);
      await time.increase(env.p.closeDelay - env.p.challengePeriod - 5);
      const { root, proofs } = buildTree(1n, { [A()]: E(100) });
      await env.escrow.connect(env.coordinator).proposeRoot(1, root, E(100), 1);
      await time.increase(env.p.challengePeriod);
      await env.escrow.finalizeRoot(1);
      await time.increase(20);
      await env.escrow.close(1);
      await env.escrow.claim(1, A(), E(100), proofs[A()]);
      expect(await bal(A())).to.equal(E(1_000_100));
    });

    // Regression: a sponsor used to be able to run out the close clock while a root was pending or
    // challenged, so that later earnings could never be proposed and were refunded to the sponsor.
    describe("close clock restarts for roots that were pending at the close request", () => {
      it("pending root finalized after closeDelay: the coordinator can still propose later earnings", async () => {
        const r1 = buildTree(1n, { [A()]: E(100) });
        await env.escrow.connect(env.coordinator).proposeRoot(1, r1.root, E(100), 1);
        await env.escrow.connect(env.sponsor).requestClose(1);
        await time.increase(env.p.closeDelay + 50);
        await env.escrow.finalizeRoot(1);
        await expect(env.escrow.close(1)).to.be.revertedWithCustomError(env.escrow, "CloseNotReady");
        const r2 = buildTree(1n, { [A()]: E(250) });
        await env.escrow.connect(env.coordinator).proposeRoot(1, r2.root, E(250), 3);
        await time.increase(env.p.challengePeriod);
        await expect(env.escrow.finalizeRoot(1)).to.not.emit(env.escrow, "CloseClockRestarted");
        await time.increase(env.p.closeDelay);
        await env.escrow.close(1);
        await env.escrow.claim(1, A(), E(250), r2.proofs[A()]);
        expect(await bal(A())).to.equal(E(1_000_250));
      });

      it("challenged then accepted root counts as challenged even though the flag was cleared", async () => {
        const r1 = buildTree(1n, { [A()]: E(100) });
        await env.escrow.connect(env.coordinator).proposeRoot(1, r1.root, E(100), 1);
        await env.escrow.connect(env.sponsor).challengeRoot(1);
        await env.escrow.resolveChallenge(1, true);
        await env.escrow.connect(env.sponsor).requestClose(1); // root proposed BEFORE; also ever challenged
        await time.increase(env.p.closeDelay + 50);
        await expect(env.escrow.finalizeRoot(1)).to.emit(env.escrow, "CloseClockRestarted");
        const r2 = buildTree(1n, { [A()]: E(200) });
        await env.escrow.connect(env.coordinator).proposeRoot(1, r2.root, E(200), 2);
      });

      it("a root challenged after the close request restarts the clock when finalized by timeout", async () => {
        await env.escrow.connect(env.sponsor).requestClose(1);
        await time.increase(10);
        const r1 = buildTree(1n, { [A()]: E(100) });
        await env.escrow.connect(env.coordinator).proposeRoot(1, r1.root, E(100), 1); // proposed after request
        await env.escrow.connect(env.sponsor).challengeRoot(1);
        await time.increase(env.p.arbiterTimeout + 5);
        await expect(env.escrow.finalizeRoot(1)).to.emit(env.escrow, "CloseClockRestarted");
        await expect(env.escrow.close(1)).to.be.revertedWithCustomError(env.escrow, "CloseNotReady");
      });

      it("a rejected root restarts the clock", async () => {
        await env.escrow.connect(env.coordinator).proposeRoot(1, ethers.id("r"), E(100), 1);
        await env.escrow.connect(env.sponsor).challengeRoot(1);
        await env.escrow.connect(env.sponsor).requestClose(1);
        await time.increase(env.p.closeDelay + 50);
        await expect(env.escrow.resolveChallenge(1, false)).to.emit(env.escrow, "CloseClockRestarted");
        await expect(env.escrow.close(1)).to.be.revertedWithCustomError(env.escrow, "CloseNotReady");
        await env.escrow.connect(env.coordinator).proposeRoot(1, ethers.id("r2"), E(100), 1);
      });

      it("roots proposed after the request and never challenged do NOT restart it", async () => {
        await env.escrow.connect(env.sponsor).requestClose(1);
        await time.increase(10);
        const r = buildTree(1n, { [A()]: E(100) });
        await env.escrow.connect(env.coordinator).proposeRoot(1, r.root, E(100), 1);
        await time.increase(env.p.challengePeriod);
        await expect(env.escrow.finalizeRoot(1)).to.not.emit(env.escrow, "CloseClockRestarted");
        await time.increase(env.p.closeDelay);
        await env.escrow.close(1);
      });

      it("finalizing and re-proposing in one block cannot restart the clock again and again", async () => {
        const coord = env.escrow.connect(env.coordinator);
        await coord.proposeRoot(1, ethers.id("a"), 1n, 1);
        await env.escrow.connect(env.sponsor).requestClose(1);
        await time.increase(env.p.challengePeriod);
        await ethers.provider.send("evm_setAutomine", [false]);
        let same: boolean;
        try {
          const f = await coord.finalizeRoot(1, { gasLimit: 500_000 });
          const p = await coord.proposeRoot(1, ethers.id("b"), 2n, 1, { gasLimit: 500_000 });
          await ethers.provider.send("evm_mine", []);
          same = (await f.wait())!.blockNumber === (await p.wait())!.blockNumber;
        } finally {
          await ethers.provider.send("evm_setAutomine", [true]);
        }
        expect(same).to.equal(true);
        await time.increase(env.p.challengePeriod);
        await expect(env.escrow.finalizeRoot(1)).to.not.emit(env.escrow, "CloseClockRestarted");
      });
    });

    it("nothing can be proposed on a closed job", async () => {
      await env.escrow.connect(env.sponsor).requestClose(1);
      await time.increase(env.p.closeDelay);
      await env.escrow.close(1);
      const { root } = buildTree(1n, { [A()]: E(1) });
      await expect(env.escrow.connect(env.coordinator).proposeRoot(1, root, E(1), 1)).to.be.revertedWithCustomError(
        env.escrow,
        "JobIsClosed",
      );
    });

    it("closing one job leaves other jobs' funds alone", async () => {
      const j2 = await newJob(env, { reward: E(10), rounds: 5, sponsor: env.sponsor2 });
      await env.escrow.connect(env.sponsor).requestClose(1);
      await time.increase(env.p.closeDelay);
      await env.escrow.close(1);
      expect(await bal(escrowAddr)).to.equal(E(50) + E(1.25));
      expect(await env.escrow.outstanding(j2)).to.equal(E(51.25));
    });
  });

  describe("attacks", () => {
    it("a coordinator inflating leaves on one job cannot reach another job's funds", async () => {
      const j1 = await newJob(env, { reward: E(10), rounds: 1 });
      const j2 = await newJob(env, { reward: E(1000), rounds: 1, sponsor: env.sponsor2 });
      const lie = { [env.outsider.address]: E(5000) };
      const { root, proofs } = buildTree(j1, lie);
      await env.escrow.connect(env.coordinator).proposeRoot(j1, root, E(10), 1);
      await time.increase(env.p.challengePeriod);
      await env.escrow.finalizeRoot(j1);
      await expect(
        env.escrow.claim(j1, env.outsider.address, E(5000), proofs[env.outsider.address]),
      ).to.be.revertedWithCustomError(env.escrow, "ExceedsFinalTotal");
      expect(await env.escrow.outstanding(j2)).to.equal(E(1000) + E(25));
      expect(await bal(escrowAddr)).to.equal((await env.escrow.outstanding(j1)) + (await env.escrow.outstanding(j2)));
    });

    it("a claimant re-entering claim() through a token hook is stopped", async () => {
      const re = await (await ethers.getContractFactory("ReentrantToken")).deploy();
      const esc = await (await ethers.getContractFactory("JobEscrow")).deploy(
        await re.getAddress(),
        0,
        env.deployer.address,
        10,
        10,
        20,
        env.deployer.address,
      );
      await re.mint(env.sponsor.address, E(1000));
      await re.connect(env.sponsor).approve(await esc.getAddress(), E(1000));
      await esc.connect(env.sponsor).createJob(SPEC, E(100), 10, env.coordinator.address);
      const { root, proofs } = buildTree(1n, { [A()]: E(100) });
      await esc.connect(env.coordinator).proposeRoot(1, root, E(100), 1);
      await time.increase(10);
      await esc.finalizeRoot(1);
      const payload = esc.interface.encodeFunctionData("claim", [1, A(), E(100), proofs[A()]]);
      await re.arm(await esc.getAddress(), payload, A());
      await esc.claim(1, A(), E(100), proofs[A()]);
      expect(await re.hookFired()).to.equal(true);
      expect(await re.lastCallSucceeded()).to.equal(false);
      expect(await re.balanceOf(A())).to.equal(E(100));
    });

    it("a sponsor re-entering close() through the refund hook is stopped", async () => {
      const re = await (await ethers.getContractFactory("ReentrantToken")).deploy();
      const esc = await (await ethers.getContractFactory("JobEscrow")).deploy(
        await re.getAddress(),
        0,
        env.deployer.address,
        10,
        10,
        20,
        env.deployer.address,
      );
      await re.mint(env.sponsor.address, E(1000));
      await re.connect(env.sponsor).approve(await esc.getAddress(), E(1000));
      await esc.connect(env.sponsor).createJob(SPEC, E(100), 10, env.coordinator.address);
      await esc.connect(env.sponsor).requestClose(1);
      await time.increase(20);
      await re.arm(await esc.getAddress(), esc.interface.encodeFunctionData("close", [1]), env.sponsor.address);
      await esc.close(1);
      expect(await re.hookFired()).to.equal(true);
      expect(await re.lastCallSucceeded()).to.equal(false);
      expect(await re.balanceOf(await esc.getAddress())).to.equal(0n);
    });

    it("refuses a fee-on-transfer token (would break solvency)", async () => {
      const fee = await (await ethers.getContractFactory("FeeOnTransferToken")).deploy();
      const esc = await (await ethers.getContractFactory("JobEscrow")).deploy(
        await fee.getAddress(),
        0,
        env.deployer.address,
        10,
        10,
        20,
        env.deployer.address,
      );
      await fee.mint(env.sponsor.address, E(1000));
      await fee.connect(env.sponsor).approve(await esc.getAddress(), E(1000));
      await expect(esc.connect(env.sponsor).createJob(SPEC, E(10), 5, env.coordinator.address)).to.be.revertedWithCustomError(
        esc,
        "UnexpectedTransferAmount",
      );
    });

    it("strangers cannot grant roles", async () => {
      await expect(
        env.escrow.connect(env.outsider).grantRole(await env.escrow.ARBITER_ROLE(), env.outsider.address),
      ).to.be.revertedWithCustomError(env.escrow, "AccessControlUnauthorizedAccount");
      await expect(
        env.registry.connect(env.outsider).grantRole(await env.registry.SLASHER_ROLE(), env.outsider.address),
      ).to.be.revertedWithCustomError(env.registry, "AccessControlUnauthorizedAccount");
    });

    it("tokens sent straight to the escrow are not attributable to any job and are not refunded", async () => {
      const id = await newJob(env);
      await env.token.connect(env.outsider).transfer(escrowAddr, E(5));
      const out = await env.escrow.outstanding(id);
      expect(await bal(escrowAddr)).to.equal(out + E(5));
      const before = await bal(env.sponsor.address);
      await env.escrow.connect(env.sponsor).requestClose(id);
      await time.increase(env.p.closeDelay);
      await env.escrow.close(id);
      expect((await bal(env.sponsor.address)) - before).to.equal(out);
    });

    it("the sponsor cannot close to claw back finalized rewards", async () => {
      const id = await newJob(env, { reward: E(100), rounds: 2 });
      const { proofs } = await proposeAndFinalize(env, id, { [A()]: E(200) }, 2);
      await env.escrow.connect(env.sponsor).requestClose(id);
      await time.increase(env.p.closeDelay);
      await env.escrow.close(id);
      await env.escrow.claim(id, A(), E(200), proofs[A()]);
      expect(await bal(A())).to.equal(E(1_000_200));
    });

    it("leaves summing to less than the total strand the difference and never pay it to others", async () => {
      const id = await newJob(env, { reward: E(100), rounds: 1 });
      const { root, proofs } = buildTree(id, { [A()]: E(30) });
      await env.escrow.connect(env.coordinator).proposeRoot(id, root, E(100), 1);
      await time.increase(env.p.challengePeriod);
      await env.escrow.finalizeRoot(id);
      await env.escrow.claim(id, A(), E(30), proofs[A()]);
      expect(await env.escrow.outstanding(id)).to.equal(E(70)); // stuck: documented limitation
    });
  });
});

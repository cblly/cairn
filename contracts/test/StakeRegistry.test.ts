import { expect } from "chai";
import { ethers } from "hardhat";
import { loadFixture, time } from "@nomicfoundation/hardhat-network-helpers";
import { deployEnv, E, EVIDENCE, Env } from "./helpers";

const ev = (n: number) => ethers.id(`evidence-${n}`);

describe("StakeRegistry", () => {
  const fx = () => deployEnv();
  let env: Env;
  let regAddr: string;

  async function stake(node: number, amount: bigint) {
    await env.token.connect(env.nodes[node]).approve(regAddr, amount);
    await env.registry.connect(env.nodes[node]).stake(amount);
  }

  beforeEach(async () => {
    env = await loadFixture(fx);
    regAddr = await env.registry.getAddress();
  });

  describe("constructor", () => {
    it("requires unbondingPeriod > slashDelay", async () => {
      const f = await ethers.getContractFactory("StakeRegistry");
      const t = await env.token.getAddress();
      const d = env.deployer.address;
      await expect(f.deploy(t, E(1), 100, 100, d, d)).to.be.revertedWithCustomError(f, "InvalidPeriods");
      await expect(f.deploy(t, E(1), 99, 100, d, d)).to.be.revertedWithCustomError(f, "InvalidPeriods");
      await f.deploy(t, E(1), 101, 100, d, d);
    });
    it("rejects zero addresses and zero min stake", async () => {
      const f = await ethers.getContractFactory("StakeRegistry");
      const t = await env.token.getAddress();
      const d = env.deployer.address;
      const z = ethers.ZeroAddress;
      await expect(f.deploy(z, E(1), 10, 1, d, d)).to.be.revertedWithCustomError(f, "ZeroAddress");
      await expect(f.deploy(t, E(1), 10, 1, z, d)).to.be.revertedWithCustomError(f, "ZeroAddress");
      await expect(f.deploy(t, E(1), 10, 1, d, z)).to.be.revertedWithCustomError(f, "ZeroAddress");
      await expect(f.deploy(t, 0, 10, 1, d, d)).to.be.revertedWithCustomError(f, "ZeroAmount");
    });
    it("exposes parameters", async () => {
      expect(await env.registry.minStake()).to.equal(env.p.minStake);
      expect(await env.registry.unbondingPeriod()).to.equal(env.p.unbondingPeriod);
      expect(await env.registry.slashDelay()).to.equal(env.p.slashDelay);
    });
  });

  describe("staking", () => {
    it("stakes and becomes active at minStake", async () => {
      const n = env.nodes[0];
      await stake(0, E(999));
      expect(await env.registry.isActive(n.address)).to.equal(false);
      await expect(env.registry.connect(n).stake(0)).to.be.revertedWithCustomError(env.registry, "ZeroAmount");
      await stake(0, E(1));
      expect(await env.registry.stakeOf(n.address)).to.equal(E(1000));
      expect(await env.registry.isActive(n.address)).to.equal(true);
    });

    it("emits events", async () => {
      await env.token.connect(env.nodes[0]).approve(regAddr, E(1500));
      await expect(env.registry.connect(env.nodes[0]).stake(E(1500)))
        .to.emit(env.registry, "Staked").withArgs(env.nodes[0].address, E(1500), E(1500));
    });

    it("fails without allowance", async () => {
      await expect(env.registry.connect(env.nodes[0]).stake(E(1))).to.be.reverted;
    });

    it("unstake -> wait -> withdraw", async () => {
      const n = env.nodes[0];
      await stake(0, E(2000));
      await expect(env.registry.connect(n).requestUnstake(E(2001)))
        .to.be.revertedWithCustomError(env.registry, "InsufficientStake");
      await expect(env.registry.connect(n).requestUnstake(0)).to.be.revertedWithCustomError(env.registry, "ZeroAmount");
      await env.registry.connect(n).requestUnstake(E(1500));
      expect(await env.registry.stakeOf(n.address)).to.equal(E(500));
      expect(await env.registry.isActive(n.address)).to.equal(false);
      await expect(env.registry.connect(n).withdraw())
        .to.be.revertedWithCustomError(env.registry, "StillUnbonding");
      await time.increase(env.p.unbondingPeriod);
      const before = await env.token.balanceOf(n.address);
      await expect(env.registry.connect(n).withdraw()).to.emit(env.registry, "Withdrawn").withArgs(n.address, E(1500), 0);
      expect((await env.token.balanceOf(n.address)) - before).to.equal(E(1500));
      await expect(env.registry.connect(n).withdraw()).to.be.revertedWithCustomError(env.registry, "NothingToWithdraw");
    });

    it("a second unstake request restarts the wait", async () => {
      const n = env.nodes[0];
      await stake(0, E(2000));
      await env.registry.connect(n).requestUnstake(E(500));
      await time.increase(env.p.unbondingPeriod - 10);
      await env.registry.connect(n).requestUnstake(E(500));
      await time.increase(20);
      await expect(env.registry.connect(n).withdraw()).to.be.revertedWithCustomError(env.registry, "StillUnbonding");
      await time.increase(env.p.unbondingPeriod);
      await env.registry.connect(n).withdraw();
      expect((await env.registry.unbondingOf(n.address))[0]).to.equal(0n);
    });

    it("withdraw with nothing queued reverts", async () => {
      await expect(env.registry.connect(env.nodes[1]).withdraw()).to.be.revertedWithCustomError(env.registry, "NothingToWithdraw");
    });
  });

  describe("slashing", () => {
    it("only SLASHER_ROLE can propose; only GUARDIAN_ROLE can veto", async () => {
      await stake(0, E(2000));
      await expect(env.registry.connect(env.outsider).proposeSlash(env.nodes[0].address, E(1), ev(1)))
        .to.be.revertedWithCustomError(env.registry, "AccessControlUnauthorizedAccount");
      await env.registry.connect(env.coordinator).proposeSlash(env.nodes[0].address, E(1), ev(2));
      await expect(env.registry.connect(env.coordinator).vetoSlash(1))
        .to.be.revertedWithCustomError(env.registry, "AccessControlUnauthorizedAccount");
    });

    it("executes after the delay, anyone may trigger, tokens go to treasury", async () => {
      const n = env.nodes[0];
      await stake(0, E(2000));
      await expect(env.registry.connect(env.coordinator).proposeSlash(n.address, E(300), ev(3)))
        .to.emit(env.registry, "SlashProposed");
      await expect(env.registry.connect(env.outsider).executeSlash(1))
        .to.be.revertedWithCustomError(env.registry, "SlashNotReady");
      await time.increase(env.p.slashDelay);
      const t0 = await env.token.balanceOf(env.deployer.address);
      await expect(env.registry.connect(env.outsider).executeSlash(1))
        .to.emit(env.registry, "SlashExecuted").withArgs(1, n.address, E(300), E(300), 0);
      expect((await env.token.balanceOf(env.deployer.address)) - t0).to.equal(E(300));
      expect(await env.registry.stakeOf(n.address)).to.equal(E(1700));
      expect(await env.registry.reserved(n.address)).to.equal(0n);
      await expect(env.registry.executeSlash(1)).to.be.revertedWithCustomError(env.registry, "SlashNotPending");
      await expect(env.registry.executeSlash(99)).to.be.revertedWithCustomError(env.registry, "UnknownSlash");
    });

    it("veto releases the reservation and blocks execution", async () => {
      const n = env.nodes[0];
      await stake(0, E(2000));
      await env.registry.connect(env.coordinator).proposeSlash(n.address, E(300), ev(4));
      expect(await env.registry.reserved(n.address)).to.equal(E(300));
      await expect(env.registry.vetoSlash(1)).to.emit(env.registry, "SlashVetoed").withArgs(1, n.address, E(300));
      expect(await env.registry.reserved(n.address)).to.equal(0n);
      await time.increase(env.p.slashDelay);
      await expect(env.registry.executeSlash(1)).to.be.revertedWithCustomError(env.registry, "SlashNotPending");
      await expect(env.registry.vetoSlash(1)).to.be.revertedWithCustomError(env.registry, "SlashNotPending");
      await expect(env.registry.vetoSlash(7)).to.be.revertedWithCustomError(env.registry, "UnknownSlash");
    });

    it("cannot veto an executed slash", async () => {
      await stake(0, E(2000));
      await env.registry.connect(env.coordinator).proposeSlash(env.nodes[0].address, E(300), ev(5));
      await time.increase(env.p.slashDelay);
      await env.registry.executeSlash(1);
      await expect(env.registry.vetoSlash(1)).to.be.revertedWithCustomError(env.registry, "SlashNotPending");
    });

    it("unbonding stake stays slashable and a pending slash blocks its withdrawal", async () => {
      const n = env.nodes[0];
      await stake(0, E(2000));
      await env.registry.connect(n).requestUnstake(E(2000)); // everything is unbonding
      await env.registry.connect(env.coordinator).proposeSlash(n.address, E(600), ev(6));
      await time.increase(env.p.unbondingPeriod); // far beyond the slash delay
      expect(await env.registry.withdrawable(n.address)).to.equal(E(1400));
      const before = await env.token.balanceOf(n.address);
      await env.registry.connect(n).withdraw();
      expect((await env.token.balanceOf(n.address)) - before).to.equal(E(1400));
      // the 600 at risk is still there and still slashable
      expect((await env.registry.unbondingOf(n.address))[0]).to.equal(E(600));
      await expect(env.registry.connect(n).withdraw()).to.be.revertedWithCustomError(env.registry, "NothingToWithdraw");
      const t0 = await env.token.balanceOf(env.deployer.address);
      await env.registry.executeSlash(1);
      expect((await env.token.balanceOf(env.deployer.address)) - t0).to.equal(E(600));
      expect((await env.registry.unbondingOf(n.address))[0]).to.equal(0n);
    });

    it("slash takes bonded stake first, then unbonding", async () => {
      const n = env.nodes[0];
      await stake(0, E(2000));
      await env.registry.connect(n).requestUnstake(E(1500)); // 500 bonded, 1500 unbonding
      await env.registry.connect(env.coordinator).proposeSlash(n.address, E(800), ev(7));
      await time.increase(env.p.slashDelay);
      await expect(env.registry.executeSlash(1)).to.emit(env.registry, "SlashExecuted")
        .withArgs(1, n.address, E(800), E(500), E(300));
      expect(await env.registry.stakeOf(n.address)).to.equal(0n);
      expect((await env.registry.unbondingOf(n.address))[0]).to.equal(E(1200));
    });

    it("multiple pending slashes never reserve more than the deposit", async () => {
      const n = env.nodes[0];
      await stake(0, E(1000));
      await env.registry.connect(env.coordinator).proposeSlash(n.address, E(700), ev(8));
      await env.registry.connect(env.coordinator).proposeSlash(n.address, E(700), ev(9)); // clamped to 300
      expect(await env.registry.reserved(n.address)).to.equal(E(1000));
      expect((await env.registry.getSlash(2)).amount).to.equal(E(300));
      await expect(env.registry.connect(env.coordinator).proposeSlash(n.address, E(1), ev(10)))
        .to.be.revertedWithCustomError(env.registry, "NothingToSlash");
      await time.increase(env.p.slashDelay);
      await env.registry.executeSlash(1);
      await env.registry.executeSlash(2);
      expect(await env.registry.stakeOf(n.address)).to.equal(0n);
      expect(await env.registry.reserved(n.address)).to.equal(0n);
      expect(await env.token.balanceOf(regAddr)).to.equal(0n);
    });

    it("vetoing one of several frees exactly that amount for the next proposal", async () => {
      const n = env.nodes[0];
      await stake(0, E(1000));
      await env.registry.connect(env.coordinator).proposeSlash(n.address, E(600), ev(11));
      await env.registry.connect(env.coordinator).proposeSlash(n.address, E(600), ev(12)); // 400
      await env.registry.vetoSlash(1);
      await env.registry.connect(env.coordinator).proposeSlash(n.address, E(900), ev(13)); // clamped to 600
      expect((await env.registry.getSlash(3)).amount).to.equal(E(600));
      expect(await env.registry.reserved(n.address)).to.equal(E(1000));
    });

    // Regression: a retried proposeSlash with the same evidence used to slash the node twice.
    it("evidence is single-use, also after a veto; zero evidence is refused", async () => {
      const n = env.nodes[0];
      await stake(0, E(2000));
      const reg = env.registry.connect(env.coordinator);
      await expect(reg.proposeSlash(n.address, E(100), ethers.ZeroHash)).to.be.revertedWithCustomError(env.registry, "ZeroEvidence");
      await reg.proposeSlash(n.address, E(100), EVIDENCE);
      await expect(reg.proposeSlash(n.address, E(100), EVIDENCE))
        .to.be.revertedWithCustomError(env.registry, "DuplicateEvidence").withArgs(1);
      expect(await env.registry.slashIdOfEvidence(EVIDENCE)).to.equal(1n);
      expect(await env.registry.reserved(n.address)).to.equal(E(100));
      await env.registry.vetoSlash(1);
      await expect(reg.proposeSlash(n.address, E(100), EVIDENCE)).to.be.revertedWithCustomError(env.registry, "DuplicateEvidence");
      // even for a different node
      await expect(reg.proposeSlash(env.nodes[1].address, E(100), EVIDENCE)).to.be.revertedWithCustomError(env.registry, "DuplicateEvidence");
      expect(await env.registry.slashCount()).to.equal(1n);
    });

    it("slashing a node with nothing staked reverts", async () => {
      await expect(env.registry.connect(env.coordinator).proposeSlash(env.nodes[3].address, E(1), ev(14)))
        .to.be.revertedWithCustomError(env.registry, "NothingToSlash");
      await expect(env.registry.connect(env.coordinator).proposeSlash(env.nodes[3].address, 0, ev(15)))
        .to.be.revertedWithCustomError(env.registry, "ZeroAmount");
    });

    // Regression: a node whose whole deposit was reserved stayed active, so more cheating was free.
    it("isActive requires stake to cover minStake on top of pending slashes", async () => {
      const n = env.nodes[0];
      await stake(0, E(1500));
      expect(await env.registry.isActive(n.address)).to.equal(true);
      await env.registry.connect(env.coordinator).proposeSlash(n.address, E(600), ev(16));
      expect(await env.registry.isActive(n.address)).to.equal(false); // 1500 < 1000 + 600
      await env.registry.vetoSlash(1);
      expect(await env.registry.isActive(n.address)).to.equal(true);
      await env.registry.connect(env.coordinator).proposeSlash(n.address, E(1500), ev(17));
      expect(await env.registry.isActive(n.address)).to.equal(false);
      await stake(0, E(999));
      expect(await env.registry.isActive(n.address)).to.equal(false); // 2499 < 1000 + 1500
      await stake(0, E(1));
      expect(await env.registry.isActive(n.address)).to.equal(true);
    });

    it("a slashed node below minStake is inactive", async () => {
      await stake(0, E(1200));
      await env.registry.connect(env.coordinator).proposeSlash(env.nodes[0].address, E(300), ev(18));
      await time.increase(env.p.slashDelay);
      await env.registry.executeSlash(1);
      expect(await env.registry.isActive(env.nodes[0].address)).to.equal(false);
    });

    it("a node cannot dodge a slash by unstaking everything and withdrawing early", async () => {
      const n = env.nodes[0];
      await stake(0, E(1000));
      await env.registry.connect(env.coordinator).proposeSlash(n.address, E(1000), ev(19));
      await env.registry.connect(n).requestUnstake(E(1000));
      await time.increase(env.p.unbondingPeriod);
      await expect(env.registry.connect(n).withdraw()).to.be.revertedWithCustomError(env.registry, "NothingToWithdraw");
      await env.registry.executeSlash(1);
      expect(await env.token.balanceOf(regAddr)).to.equal(0n);
    });

    it("topping up after a slash proposal does not let the node withdraw the reserved part", async () => {
      const n = env.nodes[0];
      await stake(0, E(1000));
      await env.registry.connect(env.coordinator).proposeSlash(n.address, E(1000), ev(20));
      await stake(0, E(500)); // total 1500, reserved 1000
      await env.registry.connect(n).requestUnstake(E(1500));
      await time.increase(env.p.unbondingPeriod);
      expect(await env.registry.withdrawable(n.address)).to.equal(E(500));
      await env.registry.connect(n).withdraw();
      expect((await env.registry.unbondingOf(n.address))[0]).to.equal(E(1000));
    });
  });

  describe("hostile tokens", () => {
    it("refuses a fee-on-transfer token", async () => {
      const fee = await (await ethers.getContractFactory("FeeOnTransferToken")).deploy();
      const reg = await (await ethers.getContractFactory("StakeRegistry"))
        .deploy(await fee.getAddress(), E(1), 100, 10, env.deployer.address, env.deployer.address);
      await fee.mint(env.nodes[0].address, E(100));
      await fee.connect(env.nodes[0]).approve(await reg.getAddress(), E(100));
      await expect(reg.connect(env.nodes[0]).stake(E(100))).to.be.revertedWithCustomError(reg, "UnexpectedTransferAmount");
    });

    it("re-entering withdraw from a token hook cannot pay twice", async () => {
      const re = await (await ethers.getContractFactory("ReentrantToken")).deploy();
      const reg = await (await ethers.getContractFactory("StakeRegistry"))
        .deploy(await re.getAddress(), E(1), 100, 10, env.deployer.address, env.deployer.address);
      const n = env.nodes[0];
      await re.mint(n.address, E(100));
      await re.connect(n).approve(await reg.getAddress(), E(100));
      await reg.connect(n).stake(E(100));
      await reg.connect(n).requestUnstake(E(100));
      await time.increase(100);
      await re.arm(await reg.getAddress(), reg.interface.encodeFunctionData("withdraw"), n.address);
      await reg.connect(n).withdraw();
      expect(await re.hookFired()).to.equal(true);
      expect(await re.lastCallSucceeded()).to.equal(false);
      expect(await re.balanceOf(n.address)).to.equal(E(100));
      expect(await re.balanceOf(await reg.getAddress())).to.equal(0n);
    });
  });
});

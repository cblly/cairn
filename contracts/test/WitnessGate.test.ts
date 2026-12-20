import { expect } from "chai";
import { ethers } from "hardhat";
import { time } from "@nomicfoundation/hardhat-network-helpers";
import { deployEnv, E, Env, SPEC } from "./helpers";
import type { HardhatEthersSigner } from "@nomicfoundation/hardhat-ethers/signers";

const ROOT = ethers.id("root");
const EV = ethers.id("ev");
const FALLBACK = 500;

describe("WitnessGate", () => {
  let env: Env;
  let gate: any;
  let w: HardhatEthersSigner[];
  let owner: HardhatEthersSigner;

  const sign = async (digest: string, who: HardhatEthersSigner[]) => {
    const sorted = [...who].sort((a, b) => (BigInt(a.address) < BigInt(b.address) ? -1 : 1));
    return Promise.all(sorted.map((s) => s.signMessage(ethers.getBytes(digest))));
  };
  const rootSigs = async (who: HardhatEthersSigner[], total = E(100), root = ROOT, rounds = 1) =>
    sign(await gate.rootDigest(1, root, total, rounds), who);

  beforeEach(async () => {
    env = await deployEnv();
    const s = await ethers.getSigners();
    w = s.slice(12, 15);
    owner = s[16];
    const f = await ethers.getContractFactory("WitnessGate");
    gate = await f.deploy(
      await env.escrow.getAddress(), await env.registry.getAddress(), env.coordinator.address,
      w.map((x) => x.address), 2, owner.address, FALLBACK,
    );
    await env.registry.grantRole(await env.registry.SLASHER_ROLE(), await gate.getAddress());
    await env.registry.revokeRole(await env.registry.SLASHER_ROLE(), env.coordinator.address);
    await env.token.connect(env.sponsor).approve(await env.escrow.getAddress(), E(100_000));
    await env.escrow.connect(env.sponsor).createJob(SPEC, E(100), 10, await gate.getAddress());
    await env.token.connect(env.nodes[0]).approve(await env.registry.getAddress(), E(1000));
    await env.registry.connect(env.nodes[0]).stake(E(1000));
  });

  it("the operator alone can neither propose a root nor slash", async () => {
    await expect(env.escrow.connect(env.coordinator).proposeRoot(1, ROOT, E(1), 1))
      .to.be.revertedWithCustomError(env.escrow, "NotCoordinator");
    await expect(env.registry.connect(env.coordinator).proposeSlash(env.nodes[0].address, 1, EV))
      .to.be.revertedWithCustomError(env.registry, "AccessControlUnauthorizedAccount");
    await expect(gate.connect(env.coordinator).proposeRoot(1, ROOT, E(100), 1, []))
      .to.be.revertedWithCustomError(gate, "NotEnoughSignatures");
    await expect(gate.connect(env.coordinator).proposeRoot(1, ROOT, E(100), 1, await rootSigs([w[0]])))
      .to.be.revertedWithCustomError(gate, "NotEnoughSignatures");
  });

  it("two of three witnesses plus the operator can; witnesses without the operator cannot", async () => {
    const sigs = await rootSigs([w[0], w[2]]);
    await expect(gate.connect(w[0]).proposeRoot(1, ROOT, E(100), 1, sigs)).to.be.revertedWithCustomError(gate, "NotOperator");
    await expect(gate.connect(env.coordinator).proposeRoot(1, ROOT, E(100), 1, sigs)).to.emit(env.escrow, "RootProposed");
    const n = env.nodes[0].address;
    const s = await sign(await gate.slashDigest(n, E(1000), EV), w);
    await expect(gate.connect(env.coordinator).proposeSlash(n, E(1000), EV, s)).to.emit(env.registry, "SlashProposed");
  });

  it("rejects duplicates, outsiders, wrong order and signatures for other values", async () => {
    const g = gate.connect(env.coordinator);
    const [a, b] = await rootSigs([w[0], w[1]]);
    await expect(g.proposeRoot(1, ROOT, E(100), 1, [a, a])).to.be.revertedWithCustomError(gate, "SignersNotAscending");
    await expect(g.proposeRoot(1, ROOT, E(100), 1, [b, a])).to.be.revertedWithCustomError(gate, "SignersNotAscending");
    await expect(g.proposeRoot(1, ROOT, E(100), 1, await rootSigs([w[0], env.outsider])))
      .to.be.revertedWithCustomError(gate, "NotWitness");
    await expect(g.proposeRoot(1, ROOT, E(99), 1, [a, b])).to.be.reverted; // signed a different total
    await expect(g.proposeRoot(1, ethers.id("other"), E(100), 1, [a, b])).to.be.reverted;
  });

  it("signatures for another gate do not work here", async () => {
    const f = await ethers.getContractFactory("WitnessGate");
    const other: any = await f.deploy(
      await env.escrow.getAddress(), await env.registry.getAddress(), env.coordinator.address,
      w.map((x) => x.address), 2, owner.address, FALLBACK,
    );
    const sigs = await sign(await other.rootDigest(1, ROOT, E(100), 1), [w[0], w[1]]);
    await expect(gate.connect(env.coordinator).proposeRoot(1, ROOT, E(100), 1, sigs)).to.be.reverted;
  });

  it("a root the arbiter rejected cannot be replayed, but a failed call can be retried", async () => {
    const g = gate.connect(env.coordinator);
    const sigs = await rootSigs([w[0], w[1]]);
    await g.proposeRoot(1, ROOT, E(100), 1, sigs);
    const next = await rootSigs([w[0], w[1]], E(150), ethers.id("r2"), 2);
    await expect(g.proposeRoot(1, ethers.id("r2"), E(150), 2, next)).to.be.revertedWithCustomError(env.escrow, "RootAlreadyPending");
    await env.escrow.connect(env.sponsor).challengeRoot(1);
    await env.escrow.resolveChallenge(1, false);
    await expect(g.proposeRoot(1, ROOT, E(100), 1, sigs)).to.be.revertedWithCustomError(gate, "AlreadyUsed");
    await g.proposeRoot(1, ethers.id("r2"), E(150), 2, next);
    await time.increase(env.p.challengePeriod);
    await env.escrow.finalizeRoot(1);
  });

  it("only the owner changes the set; unsafe sets are refused; removed witnesses stop counting", async () => {
    const o = gate.connect(owner);
    const addr = (x: HardhatEthersSigner[]) => x.map((y) => y.address);
    await expect(gate.connect(env.coordinator).setWitnesses(addr(w), 2)).to.be.revertedWithCustomError(gate, "OwnableUnauthorizedAccount");
    await expect(gate.connect(env.coordinator).setOperator(w[0].address)).to.be.revertedWithCustomError(gate, "OwnableUnauthorizedAccount");
    const bad: [string[], number][] = [
      [addr(w), 1], [addr(w), 4], [addr([w[0], w[0], w[1]]), 2], [addr([w[0], env.coordinator]), 2],
      [addr([...w, env.outsider]), 2], [[ethers.ZeroAddress, w[0].address], 2], [[], 0],
    ];
    for (const [set, t] of bad) await expect(o.setWitnesses(set, t)).to.be.revertedWithCustomError(gate, "InvalidWitnessSet");
    await expect(o.setOperator(w[0].address)).to.be.revertedWithCustomError(gate, "InvalidWitnessSet");
    const old = await rootSigs([w[0], w[1]]);
    await o.setWitnesses(addr([w[1], w[2], env.outsider]), 2);
    expect(await gate.isWitness(w[0].address)).to.equal(false);
    await expect(gate.connect(env.coordinator).proposeRoot(1, ROOT, E(100), 1, old)).to.be.revertedWithCustomError(gate, "NotWitness");
  });

  describe("fallback when witnesses are offline", () => {
    const q = () => gate.connect(env.coordinator).queueRoot(1, ROOT, E(100), 1);

    it("releases an unsigned root only after the delay, then the challenge period still applies", async () => {
      const g = gate.connect(env.coordinator);
      await expect(g.releaseRoot(1)).to.be.revertedWithCustomError(gate, "NothingQueued");
      await expect(gate.connect(env.outsider).queueRoot(1, ROOT, E(100), 1)).to.be.revertedWithCustomError(gate, "NotOperator");
      await q();
      await expect(g.releaseRoot(1)).to.be.revertedWithCustomError(gate, "NotReleasable");
      await time.increase(FALLBACK);
      await expect(gate.connect(env.outsider).releaseRoot(1)).to.be.revertedWithCustomError(gate, "NotOperator");
      await expect(g.releaseRoot(1)).to.emit(env.escrow, "RootProposed");
      await expect(env.escrow.finalizeRoot(1)).to.be.revertedWithCustomError(env.escrow, "NotFinalizable");
      await expect(g.releaseRoot(1)).to.be.revertedWithCustomError(gate, "NothingQueued");
      await expect(q()).to.be.revertedWithCustomError(gate, "AlreadyUsed");
    });

    it("one witness stops it for good, and only a witness can", async () => {
      await q();
      await expect(gate.connect(env.outsider).objectRoot(1, ROOT)).to.be.revertedWithCustomError(gate, "NotWitness");
      await expect(gate.connect(env.coordinator).objectRoot(1, ROOT)).to.be.revertedWithCustomError(gate, "NotWitness");
      await expect(gate.connect(w[1]).objectRoot(1, EV)).to.be.revertedWithCustomError(gate, "NothingQueued");
      await gate.connect(w[1]).objectRoot(1, ROOT);
      expect((await gate.queuedRoot(1)).objected).to.equal(true);
      await time.increase(FALLBACK);
      await expect(gate.connect(env.coordinator).releaseRoot(1)).to.be.revertedWithCustomError(gate, "RootHasObjection");
      await expect(q()).to.be.revertedWithCustomError(gate, "RootHasObjection"); // no second try
      await gate.connect(env.coordinator).proposeRoot(1, ROOT, E(100), 1, await rootSigs([w[0], w[2]])); // signatures still work
    });

    it("replacing the queued root starts the wait again", async () => {
      await q();
      await time.increase(FALLBACK - 10);
      await gate.connect(env.coordinator).queueRoot(1, ethers.id("x"), E(100), 1);
      await time.increase(20);
      await expect(gate.connect(env.coordinator).releaseRoot(1)).to.be.revertedWithCustomError(gate, "NotReleasable");
    });

    it("signatures arriving meanwhile settle it, and the queued copy cannot be used as well", async () => {
      await q();
      await gate.connect(env.coordinator).proposeRoot(1, ROOT, E(100), 1, await rootSigs([w[0], w[1]]));
      await time.increase(FALLBACK);
      await expect(gate.connect(env.coordinator).releaseRoot(1)).to.be.revertedWithCustomError(gate, "AlreadyUsed");
    });

    it("can be switched off", async () => {
      const f = await ethers.getContractFactory("WitnessGate");
      const strict: any = await f.deploy(
        await env.escrow.getAddress(), await env.registry.getAddress(), env.coordinator.address,
        w.map((x) => x.address), 2, owner.address, 0,
      );
      await expect(strict.connect(env.coordinator).queueRoot(1, ROOT, 1, 1)).to.be.revertedWithCustomError(strict, "FallbackDisabled");
    });

    it("records complaints from anyone, within a size limit", async () => {
      await expect(gate.connect(env.nodes[0]).complain(1, "0x1234")).to.emit(gate, "Complaint");
      await expect(gate.connect(env.nodes[0]).complain(1, "0x")).to.be.revertedWithCustomError(gate, "InvalidComplaint");
      await expect(gate.connect(env.nodes[0]).complain(1, "0x" + "00".repeat(8193))).to.be.revertedWithCustomError(gate, "InvalidComplaint");
    });
  });
});

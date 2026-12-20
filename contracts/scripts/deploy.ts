import { ethers, network } from "hardhat";
import * as fs from "fs";
import * as path from "path";

/**
 * Local deployment. Accounts: 0 deployer/treasury, 1 coordinator (operator of the witness gate),
 * 2 sponsor, 3+ nodes, and the last five: three witnesses, the guardian (vetoes slashes) and the
 * arbiter (rules on challenged payouts). Admin rights sit behind a timelock.
 *
 * Environment (all optional):
 *   CAIRN_FEE_BPS            protocol fee in basis points, max 1000        (default 200)
 *   CAIRN_MIN_STAKE          minimum node stake, whole tokens              (default 1000)
 *   CAIRN_CHALLENGE_PERIOD   seconds a payout root can be challenged       (default 5)
 *   CAIRN_ARBITER_TIMEOUT    seconds until a challenged root may finalize  (default 10)
 *   CAIRN_CLOSE_DELAY        seconds between requestClose and close        (default 60; covers fallback and challenge)
 *   CAIRN_UNBONDING_PERIOD   seconds before unstaked tokens can leave      (default 20; > slash delay)
 *   CAIRN_SLASH_DELAY        seconds between slash proposal and execution  (default 5)
 *   CAIRN_SEED_SPONSOR       tokens given to the sponsor account           (default 10000000)
 *   CAIRN_SEED_NODE          tokens given to each node account             (default 100000)
 *   CAIRN_SEED_COORDINATOR   tokens given to the coordinator account       (default 0)
 *   CAIRN_NODE_ACCOUNTS      how many node accounts to seed                (default: all the rest, max 17)
 *   CAIRN_RPC_URL            URL of the localhost network (see hardhat.config.ts)
 *   CAIRN_DEPLOYMENT_OUT     output file                                   (default ../deployments/local.json)
 *   CAIRN_WITNESS_THRESHOLD  witness signatures needed; 0 = no gate, everything on account 0, local only (default 2)
 *   CAIRN_WITNESSES          comma-separated addresses                     (default: local accounts)
 *   CAIRN_GUARDIAN, CAIRN_ARBITER, CAIRN_ADMIN                             (default: local accounts; admin = 0)
 *   CAIRN_TIMELOCK           seconds before an admin action takes effect   (default 60; at least 86400 elsewhere)
 *   CAIRN_FALLBACK_DELAY     seconds an unsigned payout waits for objections; 0 = off (default 30; at least 259200 elsewhere)
 *   ALLOW_NON_LOCAL=1        permit a chain id other than 31337
 */
function num(name: string, dflt: number): number {
  const raw = process.env[name];
  if (raw === undefined || raw === "") return dflt;
  const n = Number(raw);
  if (!Number.isInteger(n) || n < 0) throw new Error(`${name} must be a non-negative integer, got "${raw}"`);
  return n;
}

async function main() {
  const chainId = Number((await ethers.provider.getNetwork()).chainId);
  if (chainId !== 31337 && process.env.ALLOW_NON_LOCAL !== "1") {
    throw new Error(
      `Refusing to deploy to chain id ${chainId}: this script is for a local Hardhat chain (31337). ` +
        `Set ALLOW_NON_LOCAL=1 if you really mean it.`,
    );
  }

  const feeBps = num("CAIRN_FEE_BPS", 200);
  const minStake = ethers.parseEther(String(num("CAIRN_MIN_STAKE", 1000)));
  const challengePeriod = num("CAIRN_CHALLENGE_PERIOD", 5);
  const arbiterTimeout = num("CAIRN_ARBITER_TIMEOUT", 10);
  const closeDelay = num("CAIRN_CLOSE_DELAY", 60);
  const unbondingPeriod = num("CAIRN_UNBONDING_PERIOD", 20);
  const slashDelay = num("CAIRN_SLASH_DELAY", 5);

  const threshold = num("CAIRN_WITNESS_THRESHOLD", 2);
  const local = chainId === 31337;
  const timelockDelay = num("CAIRN_TIMELOCK", local ? 60 : 172_800);
  const fallbackDelay = num("CAIRN_FALLBACK_DELAY", local ? 30 : 259_200);
  if (threshold > 0 && fallbackDelay > 0 && closeDelay < fallbackDelay + 2 * challengePeriod) {
    // otherwise a sponsor could close and take back earned pay while a fallback payout still waits
    throw new Error("CAIRN_CLOSE_DELAY must be at least CAIRN_FALLBACK_DELAY + 2 * CAIRN_CHALLENGE_PERIOD");
  }
  if (!local) {
    if (fallbackDelay > 0 && fallbackDelay < 259_200) throw new Error("CAIRN_FALLBACK_DELAY must be 0 or at least 259200 outside a local chain");
    const names = ["CAIRN_WITNESSES", "CAIRN_GUARDIAN", "CAIRN_ARBITER", "CAIRN_ADMIN"];
    const missing = names.filter((n) => !process.env[n]);
    if (missing.length) throw new Error(`Outside a local chain you must name who holds each power: ${missing.join(", ")}`);
    if (threshold < 2) throw new Error("CAIRN_WITNESS_THRESHOLD must be at least 2 outside a local chain");
    if (timelockDelay < 86_400) throw new Error("CAIRN_TIMELOCK must be at least 86400 outside a local chain");
  }

  const signers = await ethers.getSigners();
  if (signers.length < 4) throw new Error("need at least 4 accounts (deployer, coordinator, sponsor, one node)");
  if (threshold > 0 && signers.length < 9 && !process.env.CAIRN_WITNESSES) throw new Error("need at least 9 accounts");
  const [deployer, coordinator, sponsor, ...others] = signers;
  const roles = threshold > 0 ? others.splice(-5) : [];
  const rest = others;
  const witnesses = (process.env.CAIRN_WITNESSES ?? roles.slice(0, 3).map((s) => s.address).join(","))
    .split(",").map((s) => s.trim()).filter(Boolean);
  const guardian = process.env.CAIRN_GUARDIAN ?? roles[3]?.address ?? deployer.address;
  const arbiter = process.env.CAIRN_ARBITER ?? roles[4]?.address ?? deployer.address;
  const admin = process.env.CAIRN_ADMIN ?? deployer.address;
  if (threshold > 0) {
    const powers = [coordinator.address, guardian, arbiter, ...witnesses, ...(local ? [] : [admin])].map((a) => a.toLowerCase());
    if (new Set(powers).size !== powers.length) throw new Error("coordinator, witnesses, guardian, arbiter and admin must all be different");
  }
  const nodeCount = Math.min(num("CAIRN_NODE_ACCOUNTS", rest.length), rest.length);
  const nodes = rest.slice(0, nodeCount);

  const startBlock = await ethers.provider.getBlockNumber();
  const token = await (await ethers.getContractFactory("CairnToken")).deploy(deployer.address);
  await token.waitForDeployment();
  const tokenAddr = await token.getAddress();

  const registry = await (await ethers.getContractFactory("StakeRegistry")).deploy(
    tokenAddr, minStake, unbondingPeriod, slashDelay, deployer.address, deployer.address,
  );
  await registry.waitForDeployment();

  const escrow = await (await ethers.getContractFactory("JobEscrow")).deploy(
    tokenAddr, feeBps, deployer.address, challengePeriod, arbiterTimeout, closeDelay, deployer.address,
  );
  await escrow.waitForDeployment();

  let gateAddr: string | undefined;
  let timelockAddr: string | undefined;
  if (threshold === 0) {
    await (await registry.grantRole(await registry.SLASHER_ROLE(), coordinator.address)).wait();
  } else {
    // anyone may execute an action once its delay is over; only the admin may propose or cancel one
    const timelock = await (await ethers.getContractFactory("TimelockController")).deploy(
      timelockDelay, [admin], [ethers.ZeroAddress], ethers.ZeroAddress,
    );
    await timelock.waitForDeployment();
    timelockAddr = await timelock.getAddress();
    const gate = await (await ethers.getContractFactory("WitnessGate")).deploy(
      await escrow.getAddress(), await registry.getAddress(), coordinator.address, witnesses, threshold, timelockAddr, fallbackDelay,
    );
    await gate.waitForDeployment();
    gateAddr = await gate.getAddress();
    const ADMIN = await registry.DEFAULT_ADMIN_ROLE();
    await (await registry.grantRole(await registry.SLASHER_ROLE(), gateAddr)).wait();
    await (await registry.grantRole(await registry.GUARDIAN_ROLE(), guardian)).wait();
    await (await escrow.grantRole(await escrow.ARBITER_ROLE(), arbiter)).wait();
    await (await registry.grantRole(ADMIN, timelockAddr)).wait();
    await (await escrow.grantRole(ADMIN, timelockAddr)).wait();
    // the deployer keeps nothing
    await (await registry.renounceRole(await registry.GUARDIAN_ROLE(), deployer.address)).wait();
    await (await escrow.renounceRole(await escrow.ARBITER_ROLE(), deployer.address)).wait();
    await (await registry.renounceRole(ADMIN, deployer.address)).wait();
    await (await escrow.renounceRole(ADMIN, deployer.address)).wait();
  }

  const seed = async (to: string, whole: number) => {
    if (whole > 0) await (await token.transfer(to, ethers.parseEther(String(whole)))).wait();
  };
  await seed(sponsor.address, num("CAIRN_SEED_SPONSOR", 10_000_000));
  await seed(coordinator.address, num("CAIRN_SEED_COORDINATOR", 0));
  for (const n of nodes) await seed(n.address, num("CAIRN_SEED_NODE", 100_000));

  const out = {
    chainId,
    rpcUrl: (network.config as { url?: string }).url ?? "http://127.0.0.1:8545",
    token: tokenAddr.toLowerCase(),
    stakeRegistry: (await registry.getAddress()).toLowerCase(),
    jobEscrow: (await escrow.getAddress()).toLowerCase(),
    coordinator: coordinator.address.toLowerCase(),
    treasury: deployer.address.toLowerCase(),
    startBlock,
    ...(gateAddr && {
      witnessGate: gateAddr.toLowerCase(),
      timelock: timelockAddr!.toLowerCase(),
      witnesses: witnesses.map((w) => w.toLowerCase()),
      guardian: guardian.toLowerCase(),
      arbiter: arbiter.toLowerCase(),
    }),
  };
  const file = process.env.CAIRN_DEPLOYMENT_OUT
    ? path.resolve(process.env.CAIRN_DEPLOYMENT_OUT)
    : path.resolve(__dirname, "..", "..", "deployments", "local.json");
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, JSON.stringify(out, null, 2) + "\n");
  console.log(`deployed on chain ${chainId}; wrote ${file}`);
  console.log(JSON.stringify(out, null, 2));
}

main().catch((e) => {
  console.error(e instanceof Error ? e.message : e);
  process.exitCode = 1;
});

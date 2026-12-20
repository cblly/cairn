import { ethers } from "hardhat";
import { StandardMerkleTree } from "@openzeppelin/merkle-tree";
import type { HardhatEthersSigner } from "@nomicfoundation/hardhat-ethers/signers";

export const E = (n: number | string) => ethers.parseEther(String(n));
export const ZERO32 = ethers.ZeroHash;
export const SPEC = ethers.id("spec-v1");
export const EVIDENCE = ethers.id("evidence");

export const DEFAULTS = {
  feeBps: 250,
  challengePeriod: 100,
  arbiterTimeout: 200,
  closeDelay: 300,
  minStake: E(1000),
  unbondingPeriod: 1000,
  slashDelay: 100,
};

export type Params = Partial<typeof DEFAULTS> & { escrowToken?: string };

export interface Env {
  deployer: HardhatEthersSigner; // admin, treasury
  coordinator: HardhatEthersSigner;
  sponsor: HardhatEthersSigner;
  sponsor2: HardhatEthersSigner;
  nodes: HardhatEthersSigner[];
  outsider: HardhatEthersSigner;
  token: Awaited<ReturnType<typeof deployToken>>;
  registry: Awaited<ReturnType<typeof deployRegistry>>;
  escrow: Awaited<ReturnType<typeof deployEscrow>>;
  p: typeof DEFAULTS;
}

async function deployToken(treasury: string) {
  const f = await ethers.getContractFactory("CairnToken");
  const c = await f.deploy(treasury);
  await c.waitForDeployment();
  return c;
}

async function deployRegistry(token: string, p: typeof DEFAULTS, treasury: string, admin: string) {
  const f = await ethers.getContractFactory("StakeRegistry");
  const c = await f.deploy(token, p.minStake, p.unbondingPeriod, p.slashDelay, treasury, admin);
  await c.waitForDeployment();
  return c;
}

async function deployEscrow(token: string, p: typeof DEFAULTS, treasury: string, admin: string) {
  const f = await ethers.getContractFactory("JobEscrow");
  const c = await f.deploy(token, p.feeBps, treasury, p.challengePeriod, p.arbiterTimeout, p.closeDelay, admin);
  await c.waitForDeployment();
  return c;
}

/** Deploys everything. Accounts: 0 deployer/treasury/admin, 1 coordinator, 2 sponsor, 3 sponsor2, 4..9 nodes. */
export async function deployEnv(overrides: Params = {}): Promise<Env> {
  const signers = await ethers.getSigners();
  const [deployer, coordinator, sponsor, sponsor2, ...rest] = signers;
  const nodes = rest.slice(0, 6);
  const outsider = rest[6];
  const p = { ...DEFAULTS, ...overrides } as typeof DEFAULTS;
  const token = await deployToken(deployer.address);
  const registry = await deployRegistry(await token.getAddress(), p, deployer.address, deployer.address);
  const escrow = await deployEscrow(overrides.escrowToken ?? (await token.getAddress()), p, deployer.address, deployer.address);
  await registry.grantRole(await registry.SLASHER_ROLE(), coordinator.address);
  for (const who of [sponsor, sponsor2, ...nodes, outsider]) {
    await token.transfer(who.address, E(1_000_000));
  }
  return { deployer, coordinator, sponsor, sponsor2, nodes, outsider, token, registry, escrow, p };
}

export type Earnings = Record<string, bigint>;

export function buildTree(jobId: bigint | number, earnings: Earnings) {
  const values = Object.entries(earnings).map(([a, v]) => [BigInt(jobId), a, v] as [bigint, string, bigint]);
  const tree = StandardMerkleTree.of(values, ["uint256", "address", "uint256"]);
  const proofs: Record<string, string[]> = {};
  for (const [i, v] of tree.entries()) proofs[v[1] as string] = tree.getProof(i);
  return { root: tree.root, proofs, tree };
}

export function sum(e: Earnings): bigint {
  return Object.values(e).reduce((a, b) => a + b, 0n);
}

/** Creates a job funded by `sponsor`. Returns its id. */
export async function newJob(
  env: Env,
  opts: { reward?: bigint; rounds?: number; sponsor?: HardhatEthersSigner; coordinator?: string; token?: any; escrow?: any } = {},
) {
  const reward = opts.reward ?? E(100);
  const rounds = opts.rounds ?? 10;
  const sponsor = opts.sponsor ?? env.sponsor;
  const escrow = opts.escrow ?? env.escrow;
  const token = opts.token ?? env.token;
  const budget = reward * BigInt(rounds);
  const fee = (budget * BigInt(await escrow.feeBps())) / 10000n;
  await token.connect(sponsor).approve(await escrow.getAddress(), budget + fee);
  const tx = await escrow.connect(sponsor).createJob(SPEC, reward, rounds, opts.coordinator ?? env.coordinator.address);
  await tx.wait();
  return await escrow.jobCount();
}

export async function proposeAndFinalize(env: Env, jobId: bigint, earnings: Earnings, rounds: number) {
  const { root, proofs } = buildTree(jobId, earnings);
  await env.escrow.connect(env.coordinator).proposeRoot(jobId, root, sum(earnings), rounds);
  const { time } = await import("@nomicfoundation/hardhat-network-helpers");
  await time.increase(env.p.challengePeriod);
  await env.escrow.finalizeRoot(jobId);
  return { root, proofs };
}

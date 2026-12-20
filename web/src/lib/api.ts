import { config } from "./config";
import {
  address, arr, bool, hex32, int, nullable, num, oneOf, rec, str, wei,
} from "./parse";

// Types mirror src/cairn/protocol.py. Token amounts are bigint wei.

export type Address = `0x${string}`;
export const JOB_MODES = ["private", "compute"] as const;
export type JobMode = (typeof JOB_MODES)[number];
export const JOB_STATUSES = ["awaiting_data", "open", "completed", "cancelled"] as const;
export type JobStatus = (typeof JOB_STATUSES)[number];
export const ROUND_PHASES = ["compute", "reveal", "keys", "shares", "masked", "unmask", "done", "failed"] as const;
export type RoundPhase = (typeof ROUND_PHASES)[number];

export interface ModelSpec { arch: "logreg" | "mlp" | "cnn" | "transformer"; input_shape: number[]; num_classes: number; hidden: number[]; objective: "classify" | "lm"; lora_rank: number }
export interface DPConfig { noise_multiplier: number; clip_norm: number; delta: number }
export interface TrainConfig { learning_rate: number; local_steps: number; batch_size: number; sample_rate: number }
export interface JobSpec {
  name: string; description: string; mode: JobMode; model: ModelSpec; train: TrainConfig;
  dp: DPConfig | null; rounds: number; reward_per_round: bigint; min_nodes: number; max_nodes: number;
  group_size: number; audit_rate: number; accepts_donations: boolean; max_val_loss_increase: number; init_seed: number;
  validation_sha256: string; shard_sha256s: string[];
}
export interface JobView {
  id: number; sponsor: Address; spec: JobSpec; status: JobStatus; rounds_completed: number;
  model_version: number; paid_total: bigint; latest_val_loss: number | null;
  latest_val_accuracy: number | null; waiting_nodes: number; created_at: number;
}
export interface NodeView {
  address: Address; device: string; stake: bigint; reputation: number; rounds_accepted: number;
  rounds_rejected: number; rounds_dropped: number; earned_total: bigint; last_seen: number; donor: boolean;
}
export interface GroupResult {
  group_id: number; members: Address[]; accepted: boolean; reason: string; val_loss: number | null; audited: boolean; donated: boolean;
}
export interface RoundView {
  id: string; job_id: number; index: number; phase: RoundPhase; participants: number; deadline: number | null;
  groups: GroupResult[]; val_loss: number | null; val_accuracy: number | null; started_at: number; finished_at: number | null;
}
export interface PayoutClaim {
  job_id: number; account: Address; allocated: bigint; cumulative_amount: bigint; proof: `0x${string}`[]; claimed: bigint;
  held: bigint;
}
export interface InfoResponse {
  protocol_version: string; coordinator: Address; chain_id: number; token: Address | null;
  stake_registry: Address | null; job_escrow: Address | null; min_stake: bigint;
}
export interface StatsResponse {
  nodes_online: number; nodes_total: number; jobs_open: number; jobs_total: number;
  rounds_completed: number; rewards_allocated: bigint;
}

export function parseModel(v: unknown, p = "model"): ModelSpec {
  const o = rec(v, p);
  return {
    arch: oneOf(o.arch, `${p}.arch`, ["logreg", "mlp", "cnn", "transformer"] as const),
    input_shape: arr(o.input_shape, `${p}.input_shape`, int),
    num_classes: int(o.num_classes, `${p}.num_classes`),
    hidden: o.hidden === undefined ? [] : arr(o.hidden, `${p}.hidden`, int),
    objective: o.objective === undefined ? "classify" : oneOf(o.objective, `${p}.objective`, ["classify", "lm"] as const),
    lora_rank: o.lora_rank === undefined ? 0 : int(o.lora_rank, `${p}.lora_rank`),
  };
}

export function parseSpec(v: unknown, p = "spec"): JobSpec {
  const o = rec(v, p);
  const train = rec(o.train, `${p}.train`);
  return {
    name: str(o.name, `${p}.name`),
    description: o.description === undefined ? "" : str(o.description, `${p}.description`),
    mode: oneOf(o.mode, `${p}.mode`, JOB_MODES),
    model: parseModel(o.model, `${p}.model`),
    train: {
      learning_rate: num(train.learning_rate, `${p}.train.learning_rate`),
      local_steps: int(train.local_steps, `${p}.train.local_steps`),
      batch_size: int(train.batch_size, `${p}.train.batch_size`),
      sample_rate: train.sample_rate === undefined ? 0.05 : num(train.sample_rate, `${p}.train.sample_rate`),
    },
    dp: nullable(o.dp, `${p}.dp`, (x, pp) => {
      const d = rec(x, pp);
      return {
        noise_multiplier: num(d.noise_multiplier, `${pp}.noise_multiplier`),
        clip_norm: num(d.clip_norm, `${pp}.clip_norm`),
        delta: num(d.delta, `${pp}.delta`),
      };
    }),
    rounds: int(o.rounds, `${p}.rounds`),
    reward_per_round: wei(o.reward_per_round, `${p}.reward_per_round`),
    min_nodes: int(o.min_nodes, `${p}.min_nodes`),
    max_nodes: int(o.max_nodes, `${p}.max_nodes`),
    accepts_donations: o.accepts_donations === true,
    group_size: o.group_size === undefined ? 4 : int(o.group_size, `${p}.group_size`),
    audit_rate: o.audit_rate === undefined ? 0.2 : num(o.audit_rate, `${p}.audit_rate`),
    max_val_loss_increase: o.max_val_loss_increase === undefined ? 0.5 : num(o.max_val_loss_increase, `${p}.max_val_loss_increase`),
    init_seed: o.init_seed === undefined ? 0 : int(o.init_seed, `${p}.init_seed`),
    validation_sha256: str(o.validation_sha256, `${p}.validation_sha256`),
    shard_sha256s: o.shard_sha256s === undefined ? [] : arr(o.shard_sha256s, `${p}.shard_sha256s`, str),
  };
}

export function parseJob(v: unknown, p = "job"): JobView {
  const o = rec(v, p);
  return {
    id: int(o.id, `${p}.id`),
    sponsor: address(o.sponsor, `${p}.sponsor`),
    spec: parseSpec(o.spec, `${p}.spec`),
    status: oneOf(o.status, `${p}.status`, JOB_STATUSES),
    rounds_completed: int(o.rounds_completed, `${p}.rounds_completed`),
    model_version: int(o.model_version, `${p}.model_version`),
    paid_total: wei(o.paid_total, `${p}.paid_total`),
    latest_val_loss: nullable(o.latest_val_loss, `${p}.latest_val_loss`, num),
    latest_val_accuracy: nullable(o.latest_val_accuracy, `${p}.latest_val_accuracy`, num),
    waiting_nodes: int(o.waiting_nodes, `${p}.waiting_nodes`),
    created_at: num(o.created_at, `${p}.created_at`),
  };
}

export function parseNode(v: unknown, p = "node"): NodeView {
  const o = rec(v, p);
  return {
    address: address(o.address, `${p}.address`),
    device: str(o.device, `${p}.device`),
    stake: wei(o.stake, `${p}.stake`),
    reputation: num(o.reputation, `${p}.reputation`),
    rounds_accepted: int(o.rounds_accepted, `${p}.rounds_accepted`),
    rounds_rejected: int(o.rounds_rejected, `${p}.rounds_rejected`),
    rounds_dropped: int(o.rounds_dropped, `${p}.rounds_dropped`),
    earned_total: wei(o.earned_total, `${p}.earned_total`),
    last_seen: num(o.last_seen, `${p}.last_seen`),
    donor: o.donor === true,
  };
}

export function parseRound(v: unknown, p = "round"): RoundView {
  const o = rec(v, p);
  return {
    id: str(o.id, `${p}.id`),
    job_id: int(o.job_id, `${p}.job_id`),
    index: int(o.index, `${p}.index`),
    phase: oneOf(o.phase, `${p}.phase`, ROUND_PHASES),
    participants: int(o.participants, `${p}.participants`),
    deadline: nullable(o.deadline, `${p}.deadline`, num),
    groups: arr(o.groups, `${p}.groups`, (x, pp) => {
      const g = rec(x, pp);
      return {
        group_id: int(g.group_id, `${pp}.group_id`),
        members: arr(g.members, `${pp}.members`, address),
        accepted: bool(g.accepted, `${pp}.accepted`),
        reason: g.reason === undefined ? "" : str(g.reason, `${pp}.reason`),
        val_loss: nullable(g.val_loss, `${pp}.val_loss`, num),
        audited: g.audited === undefined ? false : bool(g.audited, `${pp}.audited`),
        donated: g.donated === true,
      };
    }),
    val_loss: nullable(o.val_loss, `${p}.val_loss`, num),
    val_accuracy: nullable(o.val_accuracy, `${p}.val_accuracy`, num),
    started_at: num(o.started_at, `${p}.started_at`),
    finished_at: nullable(o.finished_at, `${p}.finished_at`, num),
  };
}

export function parsePayout(v: unknown, p = "payout"): PayoutClaim {
  const o = rec(v, p);
  return {
    job_id: int(o.job_id, `${p}.job_id`),
    account: address(o.account, `${p}.account`),
    allocated: wei(o.allocated, `${p}.allocated`),
    cumulative_amount: wei(o.cumulative_amount, `${p}.cumulative_amount`),
    proof: arr(o.proof, `${p}.proof`, hex32),
    claimed: wei(o.claimed, `${p}.claimed`),
    held: o.held === undefined ? 0n : wei(o.held, `${p}.held`),
  };
}

export function parseInfo(v: unknown): InfoResponse {
  const o = rec(v, "info");
  return {
    protocol_version: str(o.protocol_version, "info.protocol_version"),
    coordinator: address(o.coordinator, "info.coordinator"),
    chain_id: int(o.chain_id, "info.chain_id"),
    token: nullable(o.token, "info.token", address),
    stake_registry: nullable(o.stake_registry, "info.stake_registry", address),
    job_escrow: nullable(o.job_escrow, "info.job_escrow", address),
    min_stake: wei(o.min_stake, "info.min_stake"),
  };
}

export function parseStats(v: unknown): StatsResponse {
  const o = rec(v, "stats");
  return {
    nodes_online: int(o.nodes_online, "stats.nodes_online"),
    nodes_total: int(o.nodes_total, "stats.nodes_total"),
    jobs_open: int(o.jobs_open, "stats.jobs_open"),
    jobs_total: int(o.jobs_total, "stats.jobs_total"),
    rounds_completed: int(o.rounds_completed, "stats.rounds_completed"),
    rewards_allocated: wei(o.rewards_allocated, "stats.rewards_allocated"),
  };
}

// ---------------------------------------------------------------- client

/** The coordinator could not be reached at all (network error, CORS, offline). */
export class OfflineError extends Error {
  constructor(public readonly base: string) {
    super(`Could not reach the coordinator at ${base}`);
    this.name = "OfflineError";
  }
}

/** The coordinator answered with an error status. */
export class HttpError extends Error {
  constructor(public readonly status: number, public readonly detail: string) {
    super(detail || `Coordinator returned HTTP ${status}`);
    this.name = "HttpError";
  }
}

async function getJson(path: string, signal?: AbortSignal): Promise<unknown> {
  const base = config.coordinatorUrl;
  let res: Response;
  try {
    res = await fetch(`${base}${path}`, { signal, headers: { accept: "application/json" }, credentials: "omit", referrerPolicy: "no-referrer" });
  } catch (e) {
    if (e instanceof DOMException && e.name === "AbortError") throw e;
    throw new OfflineError(base);
  }
  if (!res.ok) {
    let detail = "";
    try {
      const body: unknown = await res.json();
      if (typeof body === "object" && body !== null && "detail" in body && typeof body.detail === "string") detail = body.detail;
    } catch { /* body was not JSON */ }
    throw new HttpError(res.status, detail);
  }
  try {
    return await res.json();
  } catch {
    throw new HttpError(res.status, "The coordinator sent something that is not JSON");
  }
}

export const api = {
  info: (s?: AbortSignal) => getJson("/v1/info", s).then(parseInfo),
  stats: (s?: AbortSignal) => getJson("/v1/stats", s).then(parseStats),
  jobs: (s?: AbortSignal) => getJson("/v1/jobs", s).then((j) => arr(j, "jobs", parseJob)),
  job: (id: number, s?: AbortSignal) => getJson(`/v1/jobs/${id}`, s).then((j) => parseJob(j)),
  rounds: (id: number, s?: AbortSignal) => getJson(`/v1/jobs/${id}/rounds`, s).then((j) => arr(j, "rounds", parseRound)),
  node: (a: string, s?: AbortSignal) => getJson(`/v1/nodes/${a.toLowerCase()}`, s).then((j) => parseNode(j)),
  payouts: (a: string, s?: AbortSignal) => getJson(`/v1/payouts/${a.toLowerCase()}`, s).then((j) => arr(j, "payouts", parsePayout)),
};

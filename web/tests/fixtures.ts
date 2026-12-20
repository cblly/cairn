// Test-only sample payloads shaped like src/cairn/protocol.py. Not shown anywhere in the app.
export const ADDR = "0x00000000000000000000000000000000000beef1";
export const SPONSOR = "0x00000000000000000000000000000000000a11ce";

export const spec = {
  name: "Test job", description: "", mode: "private",
  model: { arch: "mlp", input_shape: [30], num_classes: 2, hidden: [64, 32] },
  train: { learning_rate: 0.05, local_steps: 40, batch_size: 32, sample_rate: 0.05 },
  dp: { noise_multiplier: 1.1, clip_norm: 1.0, delta: 1e-5 },
  rounds: 20, reward_per_round: "40000000000000000000", min_nodes: 6, max_nodes: 12, group_size: 4,
  audit_rate: 0.2, max_val_loss_increase: 0.5, init_seed: 0, validation_sha256: "a".repeat(64), shard_sha256s: [],
};

export const job = {
  id: 1, sponsor: SPONSOR, spec, status: "open", rounds_completed: 5, model_version: 5,
  paid_total: "200000000000000000000", latest_val_loss: 0.4, latest_val_accuracy: 0.83, waiting_nodes: 3, created_at: 1_700_000_000,
};

export const stats = { nodes_online: 2, nodes_total: 5, jobs_open: 1, jobs_total: 1, rounds_completed: 5, rewards_allocated: "200000000000000000000" };

export const info = {
  protocol_version: "1", coordinator: "0x00000000000000000000000000000000000000c0", chain_id: 31337,
  token: "0x0000000000000000000000000000000000000070", stake_registry: "0x0000000000000000000000000000000000000051",
  job_escrow: "0x00000000000000000000000000000000000000e5", min_stake: "100000000000000000000",
};

export const round = {
  id: "r1", job_id: 1, index: 0, phase: "done", participants: 8, deadline: null,
  groups: [
    { group_id: 0, members: [ADDR, ADDR, ADDR, ADDR], accepted: true, reason: "", val_loss: 0.5, audited: false },
    { group_id: 1, members: [ADDR, ADDR, ADDR, ADDR], accepted: false, reason: "validation loss rose too far", val_loss: 1.4, audited: false },
  ],
  val_loss: 0.5, val_accuracy: 0.7, started_at: 1_700_000_000, finished_at: 1_700_000_600,
};

export const node = {
  address: ADDR, device: "cpu", stake: "500000000000000000000", reputation: 0.9, rounds_accepted: 4, rounds_rejected: 1,
  rounds_dropped: 0, earned_total: "30000000000000000000", last_seen: 1_700_000_000,
};

export const payout = {
  job_id: 1, account: ADDR, allocated: "30000000000000000000", cumulative_amount: "20000000000000000000",
  proof: ["0x" + "11".repeat(32)], claimed: "5000000000000000000",
};

export function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });
}

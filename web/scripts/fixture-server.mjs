#!/usr/bin/env node
// DEV ONLY. Serves invented sample data shaped like src/cairn/protocol.py so the dashboard
// can be developed without a coordinator. None of these numbers are real; never deploy this.
//
//   node scripts/fixture-server.mjs [port]        (default 8000)
//   FIXTURE_MODE=empty    -> no jobs, no nodes
//   FIXTURE_MODE=error    -> every endpoint answers 500
import http from "node:http";

const PORT = Number(process.argv[2] ?? process.env.PORT ?? 8000);
const MODE = process.env.FIXTURE_MODE ?? "normal";
const now = () => Date.now() / 1000;
const E18 = 10n ** 18n;
const w = (n) => (BigInt(n) * E18).toString();
const addr = (n) => "0x" + n.toString(16).padStart(40, "0");
const SPONSOR = addr(0xa11ce);
const ME = addr(0xbeef01);

const spec = (over) => ({
  name: "", description: "", mode: "private",
  model: { arch: "mlp", input_shape: [30], num_classes: 2, hidden: [64, 32] },
  train: { learning_rate: 0.05, local_steps: 40, batch_size: 32, sample_rate: 0.05 },
  dp: { noise_multiplier: 1.1, clip_norm: 1.0, delta: 1e-5 },
  rounds: 20, reward_per_round: w(40), min_nodes: 6, max_nodes: 12, group_size: 4,
  audit_rate: 0.2, max_val_loss_increase: 0.5, init_seed: 0,
  validation_sha256: "a".repeat(64), shard_sha256s: [], ...over,
});

const jobs = MODE === "empty" ? [] : [
  { id: 1, sponsor: SPONSOR, status: "open", rounds_completed: 7, model_version: 7, paid_total: w(280),
    latest_val_loss: 0.4123, latest_val_accuracy: 0.8312, waiting_nodes: 3, created_at: now() - 86400 * 2,
    spec: spec({ name: "Clinic triage classifier", description: "Learns to flag records that need a second look, from data that stays on each clinic's machine." }) },
  { id: 2, sponsor: SPONSOR, status: "completed", rounds_completed: 8, model_version: 8, paid_total: w(160),
    latest_val_loss: 0.1873, latest_val_accuracy: 0.9421, waiting_nodes: 0, created_at: now() - 86400 * 9,
    spec: spec({ name: "Digit recognition (de-identified shards)", mode: "compute", dp: null, rounds: 8, reward_per_round: w(20),
      min_nodes: 4, max_nodes: 4, model: { arch: "cnn", input_shape: [1, 28, 28], num_classes: 10, hidden: [] },
      shard_sha256s: ["b".repeat(64), "c".repeat(64), "d".repeat(64), "e".repeat(64)] }) },
  { id: 3, sponsor: SPONSOR, status: "awaiting_data", rounds_completed: 0, model_version: 0, paid_total: "0",
    latest_val_loss: null, latest_val_accuracy: null, waiting_nodes: 0, created_at: now() - 3600,
    spec: spec({ name: "Weekly sales forecast", rounds: 12, model: { arch: "logreg", input_shape: [12], num_classes: 3, hidden: [] } }) },
];

function roundsFor(job) {
  const out = [];
  const priv = job.spec.mode === "private";
  for (let i = 0; i < job.rounds_completed; i++) {
    const loss = 0.9 * Math.exp(-0.22 * (i + 1)) + 0.15 + (i % 3) * 0.004;
    const acc = 0.98 - 0.4 * Math.exp(-0.28 * (i + 1));
    const groups = priv
      ? [0, 1, 2].map((g) => ({ group_id: g, members: [1, 2, 3, 4].map((m) => addr(0x1000 + g * 10 + m)), accepted: !(i === 3 && g === 2),
          reason: i === 3 && g === 2 ? "validation loss rose by 0.71, more than the allowed 0.5" : "", val_loss: loss + g * 0.01, audited: false }))
      : [1, 2, 3, 4].map((m, g) => ({ group_id: g, members: [addr(0x2000 + m)], accepted: !(i === 2 && g === 1),
          reason: i === 2 && g === 1 ? "audit mismatch: relative error 0.38 against re-execution" : "", val_loss: null, audited: g % 2 === 0 }));
    out.push({ id: `r-${job.id}-${i}`, job_id: job.id, index: i, phase: "done", participants: priv ? 12 : 4, deadline: null, groups,
      val_loss: loss, val_accuracy: acc, started_at: now() - 86400 - (job.rounds_completed - i) * 1800, finished_at: now() - 86400 - (job.rounds_completed - i) * 1800 + 600 });
  }
  if (job.status === "open") {
    out.push({ id: `r-${job.id}-live`, job_id: job.id, index: job.rounds_completed, phase: "masked", participants: 12, deadline: now() + 90,
      groups: [], val_loss: null, val_accuracy: null, started_at: now() - 120, finished_at: null });
    out.push({ id: `r-${job.id}-fail`, job_id: job.id, index: job.rounds_completed, phase: "failed", participants: 8, deadline: null,
      groups: [{ group_id: 0, members: [1, 2, 3, 4].map((m) => addr(0x3000 + m)), accepted: false, reason: "too few survivors to recover the sum", val_loss: null, audited: false }],
      val_loss: null, val_accuracy: null, started_at: now() - 7200, finished_at: now() - 6800 });
  }
  return out.sort((a, b) => b.started_at - a.started_at);
}

const nodes = MODE === "empty" ? [] : [
  { address: ME, device: "cpu", stake: w(500), reputation: 0.92, rounds_accepted: 11, rounds_rejected: 1, rounds_dropped: 0,
    earned_total: w(57), get last_seen() { return now() - 40; } },
  { address: addr(0x1001), device: "cuda", stake: w(300), reputation: 0.8, rounds_accepted: 5, rounds_rejected: 2, rounds_dropped: 1,
    earned_total: w(21), last_seen: now() - 4000 },
];

const payouts = {
  [ME]: [
    { job_id: 1, account: ME, held: w(4), allocated: "31500000000000000000", cumulative_amount: "24250000000000000000",
      proof: ["0x" + "11".repeat(32), "0x" + "22".repeat(32)], claimed: "10000000000000000000" },
    { job_id: 2, account: ME, allocated: w(25), cumulative_amount: w(25), proof: ["0x" + "33".repeat(32)], claimed: w(25) },
  ],
};

const json = (res, code, body) => {
  res.writeHead(code, { "content-type": "application/json", "access-control-allow-origin": "*", "cache-control": "no-store" });
  res.end(JSON.stringify(body));
};

http.createServer((req, res) => {
  if (req.method === "OPTIONS") return json(res, 204, {});
  const path = new URL(req.url ?? "/", "http://x").pathname;
  if (MODE === "error") return json(res, 500, { detail: "Fixture server is in error mode" });
  let m;
  if (path === "/v1/info") return json(res, 200, { protocol_version: "1", coordinator: addr(0xc0), chain_id: 31337, token: addr(0x70), stake_registry: addr(0x51), job_escrow: addr(0xe5), min_stake: w(100) });
  if (path === "/v1/stats") return json(res, 200, {
    nodes_online: nodes.filter((n) => now() - n.last_seen < 120).length, nodes_total: nodes.length,
    jobs_open: jobs.filter((j) => j.status === "open").length, jobs_total: jobs.length,
    rounds_completed: jobs.reduce((s, j) => s + j.rounds_completed, 0),
    rewards_allocated: jobs.reduce((s, j) => s + BigInt(j.paid_total), 0n).toString() });
  if (path === "/v1/jobs") return json(res, 200, jobs);
  if ((m = /^\/v1\/jobs\/(\d+)$/.exec(path))) { const j = jobs.find((x) => x.id === Number(m[1])); return j ? json(res, 200, j) : json(res, 404, { detail: "Unknown job" }); }
  if ((m = /^\/v1\/jobs\/(\d+)\/rounds$/.exec(path))) { const j = jobs.find((x) => x.id === Number(m[1])); return j ? json(res, 200, roundsFor(j)) : json(res, 404, { detail: "Unknown job" }); }
  if (path === "/v1/nodes") return json(res, 200, nodes);
  if ((m = /^\/v1\/nodes\/(0x[0-9a-fA-F]{40})$/.exec(path))) { const n = nodes.find((x) => x.address === m[1].toLowerCase()); return n ? json(res, 200, n) : json(res, 404, { detail: "Node is not registered" }); }
  if ((m = /^\/v1\/payouts\/(0x[0-9a-fA-F]{40})$/.exec(path))) return json(res, 200, payouts[m[1].toLowerCase()] ?? []);
  return json(res, 404, { detail: "Not found" });
}).listen(PORT, () => {
  console.log(`DEV-ONLY fixture server on http://localhost:${PORT} (mode: ${MODE}). Sample data is invented.`);
  console.log(`Try the node page with ${ME}`);
});

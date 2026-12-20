import type { JobSpec, JobStatus, RoundPhase } from "./api";
import { formatWithSymbol } from "./tokens";

export function describeModel(spec: JobSpec): string {
  const m = spec.model;
  const shape = m.input_shape.join("×");
  const kind =
    m.arch === "logreg"
      ? "a logistic regression model"
      : m.arch === "mlp"
        ? `a neural network with ${m.hidden.length === 0 ? "no hidden layers" : `hidden layers of ${m.hidden.join(", ")} units`}`
        : m.arch === "cnn"
          ? "a convolutional neural network"
          : m.lora_rank > 0
            ? `small add-on layers (LoRA, rank ${m.lora_rank}) for a pretrained language model`
            : "a transformer";
  if (m.arch === "transformer") {
    return `Trains ${kind} on texts of ${shape} tokens, ${m.objective === "lm" ? "predicting each next token" : `sorting them into ${m.num_classes} classes`}.`;
  }
  return `Trains ${kind} on inputs of shape ${shape}, sorting them into ${m.num_classes} classes.`;
}

export function describeWork(spec: JobSpec): string {
  const lr = spec.train.learning_rate;
  const steps = spec.train.local_steps.toLocaleString("en");
  const rounds = spec.rounds.toLocaleString("en");
  const nodes =
    spec.min_nodes === spec.max_nodes
      ? `${spec.min_nodes} nodes`
      : `${spec.min_nodes} to ${spec.max_nodes} nodes`;
  return `${rounds} ${spec.rounds === 1 ? "round" : "rounds"}, each with ${nodes} taking ${steps} local training ${spec.train.local_steps === 1 ? "step" : "steps"} (learning rate ${lr}).`;
}

export function describeReward(spec: JobSpec): string {
  return `Each round shares ${formatWithSymbol(spec.reward_per_round)} between the nodes whose work is accepted.${spec.mode === "private" ? " Part of each share is held until it is clear who contributed." : ""}`;
}

/** One plain sentence about what protects whom in this job. */
export function privacySentence(spec: JobSpec): string {
  if (spec.mode === "private") {
    const dp = spec.dp;
    const noise = dp ? ` Noise (multiplier ${dp.noise_multiplier}, clipping at ${dp.clip_norm}) is added on your computer before anything leaves it.` : "";
    return `Your data never leaves your machine, and the coordinator only sees the combined update of a random group of about ${spec.group_size} nodes, never fewer than 3.${noise}`;
  }
  const pct = Math.round(spec.audit_rate * 100);
  return `The sponsor supplies de-identified data in ${spec.shard_sha256s.length} ${spec.shard_sha256s.length === 1 ? "shard" : "shards"}; you will see the shard you train on, and the coordinator re-runs about ${pct}% of the work to check it.`;
}

export function modeLabel(mode: JobSpec["mode"]): string {
  return mode === "private" ? "Private" : "Compute";
}

export function modeHint(mode: JobSpec["mode"]): string {
  return mode === "private" ? "trains on your own data" : "trains on the sponsor's data";
}

export const STATUS_LABEL: Record<JobStatus, string> = {
  awaiting_data: "Waiting for data",
  open: "Open",
  completed: "Completed",
  cancelled: "Cancelled",
};

export const PHASE_LABEL: Record<RoundPhase, string> = {
  compute: "Training",
  keys: "Exchanging keys",
  shares: "Sharing secrets",
  masked: "Collecting masked updates",
  reveal: "Showing checkpoints for audit",
  unmask: "Unmasking the sum",
  done: "Done",
  failed: "Failed",
};

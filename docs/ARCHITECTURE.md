# Cairn architecture

Cairn is a network where sponsors pay people to train models on their own machines.
This document is the contract between components. The wire types live in
`src/cairn/protocol.py` and the chain interface in `src/cairn/chain/base.py`.

## Roles

| Role | Does |
| --- | --- |
| Sponsor | Defines a job, locks its budget in escrow, uploads validation data |
| Node | Stakes tokens, trains, earns a share of each round's reward |
| Coordinator | Runs rounds, aggregates, scores, publishes payout roots. Trusted for liveness and scoring, not with raw data |
| Witnesses | Recompute payouts and replay slashes; several must co-sign before either reaches the chain |
| Arbiter | Rules on challenged payouts |
| Guardian | Vetoes wrongful slashes |
| Admin | Changes roles and witnesses, only through a public time delay |

## Two training modes

Paying for work requires checking it; privacy means hiding it. One mode cannot do both fully, so there are two.

| | `private` | `compute` |
| --- | --- | --- |
| Whose data | The node's own; never leaves the machine | Sponsor's, de-identified before upload, split into shards |
| Protection | Record-level DP-SGD on the node, then secure aggregation | `cairn anonymise` before upload; nodes do see the shards |
| What the coordinator sees | Sum of a random group's noisy updates | Each update |
| How work is checked | Group score on validation data | Random re-execution (audits); mismatch is provable and slashable |
| Penalty | Pay shrinks with the evidence against a node; repeat offenders are left out | Slash |

## Private round

`keys -> shares -> masked -> unmask -> done`. Nodes poll `GET /v1/tasks/next` and do what it says.

1. **join** a lobby. At `min_nodes`, after a short wait, up to `max_nodes` are shuffled (secure RNG) into groups of about `group_size`; no group is smaller than `MIN_GROUP_SIZE`.
2. **keys**: each node sends two ephemeral X25519 public keys signed by its wallet.
3. **shares**: each node checks the signatures, then Shamir-shares its mask secret key and self-mask seed among its group, encrypted to each peer. Threshold is `secagg_threshold(len(adverts))`, always computed locally.
4. **masked**: the node trains with DP-SGD, encodes the delta in fixed point (scale 2^20, mod 2^32), adds pairwise and self masks, and uploads uint32 bytes. Pairwise masks cancel in the sum.
5. **unmask**: for peers that submitted, reveal the self-mask share; for peers that dropped out, the mask-key share. Never both for one peer, and only once per round.
6. The coordinator recovers each group's **sum**, divides by the survivor count, then scores it.

A phase ends when everyone expected has answered or the deadline passes. A group below threshold fails alone.

Group acceptance: finite values; validation loss after applying the group's mean delta to the base model is at most `base_loss + max_val_loss_increase`. The new model is base + mean of accepted groups' mean deltas, weighted by survivors.

### Differential privacy

Each node Poisson-samples its records at `sample_rate`, clips per-record gradients to `clip_norm`, adds `N(0, (noise_multiplier * clip_norm)^2)` to the sum, and divides by the expected batch size. It tracks its own loss with an RDP accountant in one persistent ledger shared by all of that node's jobs and datasets, and refuses to train past the owner's epsilon limit. The coordinator's claims are never trusted for this. The budget is deliberately not tied to a dataset's contents: otherwise adding one row would reset it. A budget is spent when training starts.

This protects single *records*. Someone with many records in one dataset gets weaker protection.

## Compute round

1. Participants (at most the number of shards) each get a distinct random shard and a seed.
2. A node checks the shard against `shard_sha256s[shard_index]`, trains on CPU or GPU, and uploads the float32 delta to a URL that names its shard, seed, model version and the hash of every checkpoint. The signature covers that URL, so neither side can change any of it later.
3. The coordinator chooses a secret random `audit_rate` fraction of updates, plus every one whose norm or distance from the coordinate-wise median is an outlier.
4. **Reveal:** for each audited update it picks `audit_segments` random segments. The node shows the two checkpoints around each, which must match the hashes it committed to.
5. The coordinator replays those segments. Failed audits are unpaid; clear cheating is slash-proposed. The rest are averaged.

**Segments** (`cairn.ml.training.ComputeRun`, `cairn.audit`). Training is cut into segments of 25 steps, each starting from a float32 checkpoint. This follows Proof-of-Learning (Jia et al., 2021) and Verde (Arun et al., 2025), with random segments chosen after the commitment instead of a search for the first disagreement. Over 25 steps, honest GPU and CPU results mostly differ by far less than 1%; over long runs of some models it was up to 20%. Leaving out one step of 25 moved the result by at least 4% in our measurements. Within 1% always passes. Otherwise the auditor repeats the segment from minutely nudged weights and allows twice the spread it sees. Stake is touched only above 40% error and twice that allowance. Someone who skips a fraction `f` of segments is caught by an audit with probability `1 - (1 - f)^audit_segments`. A node that will not reveal goes unpaid, and its whole update is replayed.

Cheating is unprofitable when `audit_rate * slash > (1 - audit_rate) * reward`. The coordinator rejects compute jobs whose parameters fail this for the minimum stake, with `reward = reward_per_round / min_nodes`.

## Larger models

`transformer` is a GPT-2 compatible model for classification or next-token prediction; `x` holds token ids. With `lora_rank > 0` the pretrained weights are frozen: the sponsor uploads them once, nodes check them against `base_sha256`, and only LoRA adapters (and a classifier head) are trained. For the size of GPT-2 small that is 0.44 million trained parameters, a 1.7 MB update. `cairn job import-gpt2` converts published `.safetensors` weights. For language models one record is one sequence, so that is what differential privacy protects.

## Rewards

A round's pool is `reward_per_round`; each participant has a slot worth `pool // participants`. What is not earned stays in escrow for the sponsor, so nobody gains from others failing.

Pay is a pure function of the public round history (`cairn.fairpay`), which anyone can fetch from `/v1/jobs/{id}/history` and recompute to the last wei.

**Compute jobs** pay accepted updates their slot at once.

**Private jobs** can only be judged by group, but groups are reshuffled every round, and that reveals individuals over time:

- `100 - contribution_pct` percent of an accepted slot is paid at once; the rest is held.
- When a group is rejected for harm, its members' slots are held. Each member's cheating rate is estimated from which groups failed (EM on a noisy-OR model), and each slot is paid in proportion to the chance that this member was not to blame; nothing above 50% blame.
- When a group is lost to dropouts, members who delivered keep the base part.
- The held part is withheld from nodes found not to have trained (next section). Such a node is then on probation: all its pay is held, and lost if the next settlement finds the same. One mistaken finding never costs everything.
- A node that proves a wrongly uncredited delivery gets its slot (see Receipts).
- Held pay is settled every 10 completed rounds and when the job ends. Settled pay never changes.

Nodes whose groups keep being rejected are grouped together, or left out while enough others are waiting, and are told so.

Measured, 1 cheater among 8 nodes over 10 rounds, 200 simulated jobs: honest nodes' mean pay is 99% of a full share (57% without this), the worst 92% (10%), the cheater's 0.

### Finding nodes that do not train

`cairn.lazy` builds on the idea of Quality Inference (Pejó and Biczók) and group testing (FedGT): who was in which group, over many rounds, reveals individuals. What it measures is new here. An update points along the negative loss gradients of the classes it was trained on, so each round's group updates are explained as sums of per-node, per-class training volumes by generalised least squares. The total volume is positive for any node that trained, however unusual its data, and near zero for one that did not.

Updates rebuilt from earlier public ones are found separately, through the old rounds' random privacy noise that they carry along. The round history stores only inner products (`RoundView.signal`); witnesses recompute them.

Thresholds were chosen on synthetic data and then frozen. On data not used for that, with 6, 12 and 24 nodes, even and very uneven data, judged after 10 and 20 rounds:

| | Random noise | Copied update | Mix of copied updates | Honest nodes flagged |
| --- | --- | --- | --- | --- |
| Digits, 10 classes | 98% caught | 96% | 96% | 7 of 2,220 |
| Breast cancer, 2 classes | **0%** | 84% | 96% | 2 of 2,220 |

The zero is real: that problem is learned in about one round, after which there is no progress to measure anyone by. Detection needs at least two groups per round and five rounds. It finds nodes that do not train, not nodes that train on little or poor data.

### Receipts

The coordinator signs a receipt for every update and unmasking step. A node stops working for a coordinator that does not return a valid one. If a finished round then does not credit it, the node's software sends the receipts to `POST /v1/jobs/{id}/complaints` by itself, and the pay is corrected. If the coordinator refuses, `cairn node dispute` puts the proof on chain, and witnesses refuse any payout that ignores it for more than 10 minutes.

An upload that the server never accepted cannot be proven: from outside, refusing looks the same as never sending (FOVA, ePrint 2026/643, makes the same point). But the node notices at once, before doing more work.

The coordinator builds a Merkle tree of cumulative earnings and proposes its root. After a challenge period it becomes final and anyone can trigger claims.

Merkle leaves are OpenZeppelin-style: `keccak256(bytes.concat(keccak256(abi.encode(uint256 jobId, address account, uint256 cumulativeAmount))))`, with sorted-pair hashing.

### Donated compute

Anyone can help a compute job whose sponsor set `accepts_donations`, without stake or pay (`cairn donate`, `cairn.donation`).

- A donor signs a pledge to work for free, once, for good. Witnesses check it, so a coordinator cannot relabel a paid node as a donor to keep its pay.
- Donors only fill places that no staked node wants. A paid slot is `pool // max(paid participants, min_nodes)`, so donors neither shrink nor inflate anyone's pay.
- With nothing at stake, donors are checked more, like BOINC's adaptive replication: every result until five in a row are clean, then 1 in 2, 1 in 3 and so on, never below `audit_rate`. A clear fake gets the address turned away. A new address is free but starts over, and gains nothing.
- Once all paid nodes have delivered, a round waits at most `donor_grace_s` for donors.
- Donors are kept out of private jobs, where free identities could surround one victim in a secure aggregation group, and out of the encrypted file relay.

## Witnesses

Jobs name the **WitnessGate** contract as their coordinator, and it alone may propose slashes. It acts only on a call by the coordinator's key plus signatures from a majority (at least two) of the witnesses. So the coordinator cannot pay or punish alone, and witnesses cannot act without it.

`cairn witness run` follows every job and signs only if:

- the round history only grows, and nothing it checked before has changed;
- in private rounds, every group verdict, score and new model follows from the group updates and the validation data;
- everyone credited has a deposit on chain;
- the payout root is what `cairn.fairpay` gives;
- for a slash, the node itself signed the task and the upload, and replaying it proves cheating.

**If witnesses are offline**, payouts still get through, more slowly. After `fallback_after_s` the coordinator announces the unsigned payout on chain (`queueRoot`). If no witness objects within the gate's `fallbackDelay`, it may go ahead (`releaseRoot`), and the escrow's own challenge period follows. One witness is enough to object (`objectRoot`), for good. Witnesses object by themselves to payouts they refused or could not check. Slashes have no such way around. If every witness is offline, only the sponsor's challenge stands between a dishonest coordinator and the job's budget, so the delay is at least three days outside a local chain.

## Encrypted files between nodes

`cairn transfer` sends a file from one node to another through the coordinator, which cannot read it (`cairn.transfer`).

- Each node publishes a transfer key signed by its wallet, so the relay cannot substitute its own.
- A fresh file key, the name, size and hash are wrapped with HPKE (RFC 9180) for X25519 + ML-KEM-768: recorded traffic stays closed unless both are broken.
- Content is encrypted with ChaCha20-Poly1305 in 64 KiB chunks using the STREAM construction, as in the age tool, so changes, reordering and truncation are detected.
- The sender's wallet signs the whole. Nothing is saved until every byte checks out, and file names from the sender are cleaned.
- Transfer keys are random and stored encrypted with the wallet's password. `cairn transfer setup --rotate` replaces them; after two rotations, older files can no longer be opened by anyone.

The relay still sees who sends to whom, when, and the size rounded up by at most 12%. Files expire after 7 days. Sending training data copies it: both nodes can then spend privacy budget on the same records, and those add up.

## Contracts (Solidity, OpenZeppelin)

**CairnToken** — ERC-20 + permit. Fixed supply of 1,000,000,000 minted once to the treasury. No mint function, no owner.

**StakeRegistry**`(token, minStake, unbondingPeriod, slashDelay, treasury, admin)`; requires `unbondingPeriod > slashDelay`
- `stake(uint256)`, `requestUnstake(uint256)`, `withdraw()`
- `stakeOf(address)` bonded stake, `isActive(address)` is `stakeOf >= minStake + reserved` (reserved = sum of the node's pending slashes, so a node whose deposit is already spoken for is not active), `minStake()`
- `proposeSlash(address node, uint256 amount, bytes32 evidence) returns (uint256 id)` `SLASHER_ROLE`; `executeSlash(uint256 id)` anyone after delay; `vetoSlash(uint256 id)` `GUARDIAN_ROLE`. An evidence hash can be used once, ever (also after a veto) and must be non-zero (`DuplicateEvidence`, `ZeroEvidence`); the Python clients treat a duplicate as already done
- Unbonding stake stays slashable. A pending slash blocks withdrawal of the amount at risk. Slashed tokens go to the treasury.

**WitnessGate**`(escrow, registry, operator, witnesses, threshold, owner, fallbackDelay)`
- `proposeRoot(jobId, root, cumulativeTotal, roundsCompleted, bytes[] signatures)` and `proposeSlash(node, amount, evidence, bytes[] signatures)`: operator only, signatures in ascending signer order, each approval usable once
- `queueRoot`, `releaseRoot` (operator), `objectRoot` (any witness), `queuedRoot`: the fallback for offline witnesses
- `complain(jobId, data)`: anyone; a public record of a node's receipts
- `setWitnesses`, `setOperator`: owner only, which is a `TimelockController`. The threshold must be at least 2 and a majority, and the operator cannot be a witness

**JobEscrow**`(token, feeBps, treasury, challengePeriod, arbiterTimeout, closeDelay, admin)`; works with any standard ERC-20, so a deployment can pay in a stablecoin. `closeDelay >= 2 * challengePeriod`.
- `createJob(bytes32 specHash, uint256 rewardPerRound, uint32 rounds, address coordinator) returns (uint256 jobId)` pulls `budget + budget * feeBps / 10000`. IDs start at 1.
- `proposeRoot(uint256 jobId, bytes32 root, uint256 cumulativeTotal, uint32 roundsCompleted)` coordinator only; one pending at a time; totals never decrease; `cumulativeTotal <= rewardPerRound * roundsCompleted`
- `challengeRoot(jobId)` sponsor, during the challenge period; `resolveChallenge(jobId, bool accept)` `ARBITER_ROLE`. With no ruling by `arbiterTimeout` the root can be finalized, so a sponsor cannot withhold pay by stalling.
- `finalizeRoot(jobId)` anyone; sends the fee on the newly finalized amount to the treasury
- `claim(uint256 jobId, address account, uint256 cumulativeAmount, bytes32[] proof)` anyone; pays `account` the difference
- `requestClose(jobId)` sponsor; `close(jobId)` after `closeDelay` with no pending root; refunds what was never finalized, with its fee. Finalized rewards stay claimable forever. Close clock: when a root is finalized, or rejected by the arbiter, while a close is requested, `closeRequestedAt` restarts at that moment (event `CloseClockRestarted`) if the root was proposed before the request or was ever challenged (even if the arbiter accepted it). Roots proposed after the request and never challenged do not restart it. This stops a sponsor from running out the clock on a pending root and refunding later earnings.
- Views: `getJob(jobId)`, `getPendingRoot(jobId)`, `claimed(jobId, account)`

`npx hardhat run scripts/deploy.ts --network localhost` writes `deployments/local.json`:
`{chainId, rpcUrl, token, stakeRegistry, jobEscrow, coordinator, treasury, witnessGate, timelock, witnesses, guardian, arbiter}`. Outside a local chain it refuses to run unless each power is assigned to a different address. The deployer keeps none.

## Coordinator HTTP API

Authentication (marked *signed*): headers `X-Cairn-Address/Timestamp/Nonce/Signature`, EIP-191 over `protocol.auth_message`. 120 s clock window, nonces single-use.

| Endpoint | |
| --- | --- |
| `GET /v1/info`, `GET /v1/stats` | `InfoResponse`, `StatsResponse` |
| `GET /v1/jobs`, `GET /v1/jobs/{id}` | `list[JobView]`, `JobView` |
| `POST /v1/jobs` *signed, sponsor* | `CreateJobRequest` -> `JobView`. Escrow must match on sponsor, spec hash, reward, rounds and coordinator |
| `PUT /v1/jobs/{id}/validation`, `PUT /v1/jobs/{id}/shards/{i}` *signed, sponsor* | Raw npz bytes with `x`, `y`; must match the committed hash. Job opens once all data is in |
| `GET /v1/jobs/{id}/shards/{i}` *signed, registered node* | npz bytes |
| `GET /v1/jobs/{id}/model?version=N` | float32 bytes; `X-Model-Version` header; latest by default |
| `GET /v1/jobs/{id}/rounds` | `list[RoundView]`, newest first |
| `GET /v1/nodes`, `GET /v1/nodes/{address}` | `list[NodeView]`, `NodeView` |
| `POST /v1/nodes/register` *signed* | `RegisterNodeRequest` -> `NodeView`; 403 without active stake |
| `POST /v1/jobs/{id}/join` *signed* | Enter or refresh the lobby -> `Ack` |
| `GET /v1/tasks/next?job_id=N` *signed* | `Task` |
| `POST /v1/rounds/{rid}/keys` *signed* | `KeyAdvert` |
| `POST /v1/rounds/{rid}/shares` *signed* | `SharesRequest` |
| `POST /v1/rounds/{rid}/masked` *signed* | uint32 bytes |
| `POST /v1/rounds/{rid}/unmask` *signed* | `UnmaskReveal` |
| `POST /v1/rounds/{rid}/compute?shard=&seed=&version=&chain=` *signed* | float32 bytes |
| `PUT`, `GET /v1/jobs/{id}/base` *signed* | Frozen pretrained weights, float32 bytes |
| `POST /v1/rounds/{rid}/checkpoints` *signed* | Two float32 checkpoints per asked segment |
| `POST /v1/jobs/{id}/complaints` *signed*, `GET /v1/jobs/{id}/corrections` | `Complaint`, `list[Complaint]` |
| `PUT /v1/transfer-key` *signed*, `GET /v1/transfer-key/{address}` | `TransferKey` |
| `POST`, `GET /v1/transfers`, `PUT`, `GET /v1/transfers/{id}/data`, `DELETE /v1/transfers/{id}` *signed* | `TransferManifest`, `list[TransferView]`, ciphertext |
| `GET /v1/jobs/{id}/history?after=N` | Finished rounds, oldest first, 200 at a time |
| `GET /v1/witness/work`, `POST /v1/witness/signatures` *signed, witness* | `WitnessWork`, `WitnessSignature` |
| `GET /v1/witness/jobs/{id}/validation`, `.../shards/{i}`, `.../deltas/{rid}/{gid}`, `/v1/witness/evidence/{hash}` *signed, witness* | What witnesses need to recompute results |
| `GET /v1/payouts/{address}` | `list[PayoutClaim]` |

Errors are `{"detail": "..."}` with a fitting 4xx code.

## Python module interfaces

```python
# cairn.ml.data
@dataclass(frozen=True) class Dataset: x: np.ndarray  # float32 (n, *input_shape)
                                       y: np.ndarray  # int64 (n,)
def to_npz_bytes(ds) -> bytes          # byte-for-byte deterministic
def from_npz_bytes(raw, spec: ModelSpec | None = None) -> Dataset  # allow_pickle=False; validates
def load_csv(path, features: list[str], label: str, classes: list[str] | None = None) -> Dataset
def fingerprint(ds) -> str             # sha256 hex

# cairn.ml.models
def num_params(spec) -> int
def init_params(spec, seed) -> np.ndarray          # flat float32
# cairn.ml.training
def train_private(spec, params, data, train: TrainConfig, dp: DPConfig, device="cpu") -> np.ndarray  # delta
def train_compute(spec, params, data, train: TrainConfig, seed: int, device="cpu") -> np.ndarray  # delta, deterministic
@dataclass class EvalResult: loss: float; accuracy: float
def evaluate(spec, params, data) -> EvalResult

# cairn.privacy.accountant
def epsilon(sample_rate, noise_multiplier, steps, delta) -> float
class PrivacyLedger:                   # JSON file, atomic writes
    def __init__(self, path, max_epsilon: float, delta: float)
    def spent(self, dataset_fp: str) -> float
    def charge(self, dataset_fp, sample_rate, noise_multiplier, steps) -> float  # raises BudgetExceeded, charging nothing

# cairn.privacy.secagg
class SecAggClient:
    def __init__(self, address, round_id, group_id, sign: Callable[[str], str])
    def advertise(self) -> KeyAdvert
    def make_shares(self, adverts: list[KeyAdvert]) -> list[EncryptedShare]
    def mask(self, delta: np.ndarray, incoming: list[EncryptedShare]) -> np.ndarray  # uint32
    def unmask(self, survivors: list[str]) -> UnmaskReveal
def verify_advert(advert, round_id, group_id) -> bool
def recover_sum(masked: dict[str, np.ndarray], adverts: list[KeyAdvert], share_senders: list[str],
                reveals: list[UnmaskReveal], round_id: str, group_id: int) -> np.ndarray  # float32 sum; raises SecAggError

# cairn.privacy.anonymise
def anonymise_csv(src, dst, *, drop, quasi, k, sensitive=None, l=1) -> AnonymiseReport

# cairn.chain
merkle.build(job_id, earnings: dict[str, int]) -> (root, proofs: dict[str, list[str]]);  merkle.verify(...)
memory.InMemoryChain; web3_client.Web3Chain.from_deployment(path, private_key)
sponsor/node helpers in web3_client: Wallet(...).stake / create_job / claim / balance / request_unstake / withdraw / request_close / close

# cairn.coordinator.app
def create_app(chain: ChainClient, settings: Settings) -> FastAPI
# cairn.node.agent
class NodeAgent: (coordinator_url, account, job_id, dataset | None, ledger | None, device) .run(stop_event)
```

## What this does not protect against

- Free-riders in private mode when the task is learned almost at once, when there is one group per round, or when they train a little instead of not at all.
- A node that sends one harmful update in an otherwise honest record. Its group shares the blame for that round.
- A coordinator that fills a group with its own staked identities. DP noise is added on the node, so that still protects records.
- De-identified shards in compute mode being re-identified using outside data. Sensitive data belongs in private mode.
- Many free donor identities taking up a job's empty places and not delivering. They delay rounds by up to `donor_grace_s`; with no paid nodes in the round, by the whole deadline.
- A coordinator that refuses a node's upload outright, or alters a group's sum before scoring it. Secure aggregation hides the second from witnesses. Neither lets it pay itself.
- A coordinator colluding with enough witnesses. Choose witnesses who are independent.

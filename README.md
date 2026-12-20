# Cairn

A source-available network that pays people to train machine learning models on their own computers, without collecting their data.

A sponsor locks a budget in escrow. People stake tokens, run a node, and earn a share of each training round that passes checks.

> **Alpha.** Nothing here has been independently audited. Use it on a local test chain only, not with real funds or sensitive data. See [SECURITY.md](SECURITY.md).

## Two kinds of job

| | Private | Compute |
| --- | --- | --- |
| Whose data | Yours; it never leaves your computer | The sponsor's, de-identified first |
| Protection | Noise is added on your computer (differential privacy), then updates are combined so that the coordinator only sees a group's total (secure aggregation) | `cairn anonymise` (k-anonymity) before upload |
| How work is checked | Groups are scored and reshuffled every round, which shows over time who helps and who harms | Random updates are re-run and compared |
| If you cheat | You lose your pay, and the others keep most of theirs | You lose stake |
| Hardware | CPU or GPU | CPU or GPU |

## Try it

You need [uv](https://docs.astral.sh/uv/). No blockchain is needed for the simulator.

```sh
uv sync
uv run cairn simulate --mode private --nodes 6 --rounds 5
uv run cairn simulate --mode compute --nodes 6 --rounds 5 --cheater
```

This runs a coordinator and several nodes on your machine with made-up data, and prints accuracy, privacy spent and earnings.

For an NVIDIA GPU, install with `uv sync --no-group cpu --group cuda`, then use `uv run --no-group cpu --group cuda cairn ...` and pass `--device cuda`.

## Donate compute

You can help training jobs for free, without a wallet, tokens or stake:

```sh
uv run cairn donate --coordinator https://coordinator.example
```

It looks for jobs that ask for help and works on them only while the computer is plugged in and nobody has used it for 5 minutes, for half of the time, at the lowest priority. `--hours 22-7`, `--daily 60`, `--share 25` and `--device cuda` change that. It runs only while the window is open; Ctrl-C stops it. Try it with `uv run cairn simulate --mode compute --nodes 4 --donors 3`.

Sponsors allow it per job with `cairn job init --mode compute --accept-donations`. Anyone can then download that job's training shards, so use it for public data only.

## Run the whole system locally

You also need Node.js 22 or newer. Wallet commands ask for a password, or read it from `CAIRN_PASSWORD`.

1. Start a test chain, and deploy from a second terminal:

   ```sh
   cd contracts
   npm ci
   npx hardhat node
   npx hardhat run scripts/deploy.ts --network localhost
   ```

2. Import Hardhat's public test accounts with `cairn wallet import --keystore <file>`. Account 1 is the coordinator, 2 the sponsor, 3 to 14 are nodes, 15 to 17 are witnesses. Choose which wallet a command uses with `--keystore` or `CAIRN_KEYSTORE`.

3. Start the coordinator with account 1:

   ```sh
   uv run cairn coordinator run --keystore coordinator.json
   ```

4. Start at least two witnesses, with accounts 15 and 16. Without them payouts take longer:

   ```sh
   uv run cairn witness run --keystore witness1.json
   ```

5. Create a job with account 2:

   ```sh
   uv run cairn job init job.json --mode private --rounds 3 --min-nodes 3 --features 8 --classes 3
   uv run cairn job create job.json --validation val.csv --keystore sponsor.json
   uv run cairn job upload 1 --keystore sponsor.json
   ```

6. Run at least three nodes, each with its own wallet, data and `--ledger` file:

   ```sh
   uv run cairn node stake --keystore node1.json
   uv run cairn node run --job 1 --data mydata.csv --ledger node1-ledger.json --keystore node1.json
   uv run cairn node claim --job 1 --keystore node1.json
   ```

7. Open the dashboard at http://localhost:5173:

   ```sh
   cd web
   npm ci
   npm run dev
   ```

## Fine-tune a language model

Download `model.safetensors` of a GPT-2 model, then:

```sh
uv run cairn job import-gpt2 model.safetensors job.json --mode compute
uv run cairn job create job.json --base job.base.f32 --validation val.npz --train train.npz --shards 20
```

Only small add-on layers (LoRA) are trained, so each update is a few megabytes. The `.npz` files hold `x`, token ids as float32 with one row per sequence, and `y`, int64 zeros. Tokenise your text first with the model's own tokeniser.

## Send a file to another node

Files are encrypted on your computer and only the receiving node can open them. The coordinator passes them on without being able to read them. Both nodes need a stake.

```sh
uv run cairn transfer setup --keystore node2.json
uv run cairn transfer send data.csv --to <address of node 2> --keystore node1.json
uv run cairn transfer inbox --keystore node2.json
uv run cairn transfer receive <id> --from <address of node 1> --keystore node2.json
```

Get the other address from its owner directly. If you send training data, it exists in two places afterwards, and the privacy spent by both nodes adds up.

## What it does not solve yet

- **Lazy work in private jobs is not always caught.** On unseen test data, 96 to 98% of nodes that sent noise or copied updates were found on a 10-class task. On an easy 2-class task, plain noise was never found. It needs at least two groups per round, and it does not find nodes that train only a little.
- **A one-off harmful update** can't be pinned on anyone, so its group shares the loss for that round.
- **The coordinator still runs the rounds.** It can't see raw data, pay or punish without independent witnesses, or deny work it has confirmed. It could still refuse a node's uploads.
- **Models up to about GPT-2 size.** Sponsors can't supply their own code, by design.
- **The token has no set value.** Supply is fixed at 1 billion, and nothing here creates a market for it. The escrow works with any standard ERC-20, including a stablecoin.

[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) has the full design and threat model. [docs/EMBEDDING.md](docs/EMBEDDING.md) looks at running Cairn inside other apps.

## Code

| Path | |
| --- | --- |
| `src/cairn/privacy` | Differential privacy accounting, secure aggregation, anonymiser |
| `src/cairn/ml` | Models and training |
| `src/cairn/coordinator` | Coordinator service |
| `src/cairn/node`, `src/cairn/cli.py` | Node and command line |
| `src/cairn/chain`, `contracts` | Chain client and Solidity contracts |
| `web` | Dashboard |

Licensed under [MITNC-1.0](LICENSE): MIT-style terms for everyone except Anthropic, PBC. Because it excludes a named company, it is source-available, not open source as the OSI defines it. Dependencies keep their own licences. See [CONTRIBUTING.md](CONTRIBUTING.md).

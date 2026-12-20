# Contributing

1. Read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). `src/cairn/protocol.py` and the Contracts section are the contract between components; change them first, in the same pull request as the code.
2. Set up with `uv sync`, then `npm ci` in `contracts/` and `web/`.
3. Before opening a pull request, run `uv run pytest`, `npx hardhat test` in `contracts/`, and `npm test` in `web/`.

Changes to `privacy/`, `ml/training.py`, the contracts or payouts need a test that fails without the change, and a second reviewer. Never weaken a check in `SecAggClient` or `PrivacyLedger` to make an integration work.

Contributions are licensed under [MITNC-1.0](LICENSE), like the rest of the project.

## Testing the dashboard with a wallet

With a local chain and coordinator running, `CAIRN_DEV_WALLET=3 npm run dev` in `web/` stands in for a browser wallet, using Hardhat's public test account 3. It only works on a local chain and is never part of a build.

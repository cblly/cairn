# Cairn dashboard

Static React + TypeScript app. It reads the coordinator's public `GET /v1/*` endpoints and uses an injected
browser wallet (EIP-1193, through viem) for staking and claiming. No analytics, no remote fonts or scripts.

```
npm install
npm run dev        # Vite dev server
npm run build      # type-check, then static files in dist/
npm run lint       # tsc --noEmit
npm test           # vitest
npm run fixtures   # DEV ONLY: invented sample data on :8000 (FIXTURE_MODE=empty|error also supported)
node scripts/contrast.mjs   # WCAG contrast check of the palette
```

Set `VITE_COORDINATOR_URL` at build time (default `http://localhost:8000`). Contract addresses and chain id
come from `/v1/info`. The coordinator must allow cross-origin `GET` requests from wherever the dashboard is served.

Routes use the URL hash (`#/`, `#/jobs/<id>`, `#/node/<address>`, `#/run`), so any static host works.

`src/lib/abi.ts` holds only the contract functions the dashboard calls. They were compared with
`contracts/contracts/*.sol`: `StakeRegistry.{stakeOf,minStake,unbondingOf,withdrawable,stake,requestUnstake,withdraw}`,
`JobEscrow.{claim,claimed}` and ERC-20 `{balanceOf,allowance,approve}`.

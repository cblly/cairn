import { useEffect, useState, type FormEvent } from "react";
import type { PublicClient, WalletClient } from "viem";
import { api, HttpError, type Address, type InfoResponse, type NodeView, type PayoutClaim } from "../lib/api";
import { jobEscrowAbi, stakeRegistryAbi, tokenAbi } from "../lib/abi";
import { splitClaim, totals, type JobEarnings } from "../lib/earnings";
import { ago, clock, isAddress, percent, plural, shortAddress } from "../lib/format";
import { href } from "../lib/route";
import { config } from "../lib/config";
import { formatToken, formatWithSymbol, parseToken } from "../lib/tokens";
import { useAsync } from "../lib/useAsync";
import { getProvider, IDLE, makeClients, runTransaction, useWallet, type TxState, type WalletApi } from "../lib/wallet";
import { Empty, Gate, Loading, Problem, StaleNote } from "../components/Status";
import { busy, TxStatus } from "../components/TxStatus";

export function NodePage({ address }: { address: string | null }) {
  const info = useAsync((s) => api.info(s), []);
  const wallet = useWallet();

  // With nothing entered, show the connected account: right after connecting, and on coming back here.
  useEffect(() => {
    if (wallet.state.kind === "connected" && address === null) {
      window.location.hash = href.node(wallet.state.account);
    }
  }, [wallet.state, address]);

  const connect = async () => { await wallet.connect(); };

  return (
    <>
      <h1>My node</h1>
      <p className="lede">Look up any address to see its stake and earnings. Connect a wallet to stake, unstake and claim.</p>
      <LookupForm initial={address ?? ""} />
      <WalletPanel wallet={wallet} info={info.status === "ready" ? info.data : null} onConnect={connect} />
      {address === null ? (
        <Empty title="No address yet">Enter an address above, or connect your wallet.</Empty>
      ) : !isAddress(address) ? (
        <Problem message={`“${address}” is not an address. It should start with 0x and have 40 more characters.`} />
      ) : (
        <Gate state={info} what="network details">
          {(i) => <NodeBody address={address.toLowerCase() as Address} info={i} wallet={wallet} />}
        </Gate>
      )}
    </>
  );
}

function LookupForm({ initial }: { initial: string }) {
  const [value, setValue] = useState(initial);
  useEffect(() => setValue(initial), [initial]);
  const submit = (e: FormEvent) => {
    e.preventDefault();
    const v = value.trim();
    window.location.hash = v ? href.node(v) : href.node();
  };
  return (
    <form className="lookup" onSubmit={submit} role="search" aria-label="Look up a node">
      <label htmlFor="addr">Node address</label>
      <div className="row">
        <input id="addr" name="addr" type="text" spellCheck={false} autoComplete="off" placeholder="0x…" value={value} onChange={(e) => setValue(e.target.value)} />
        <button type="submit" className="btn">Look up</button>
      </div>
    </form>
  );
}

function WalletPanel({ wallet, info, onConnect }: { wallet: WalletApi; info: InfoResponse | null; onConnect: () => void }) {
  const s = wallet.state;
  let body;
  if (s.kind === "unavailable") {
    body = <p>No browser wallet found. You can still look up addresses; to stake or claim from this page, install a wallet that supports EIP-1193 (such as MetaMask or Rabby). Or use the <a href={href.run()}>command line</a>.</p>;
  } else if (s.kind === "disconnected") {
    body = (
      <p>
        <button type="button" className="btn btn-primary" onClick={onConnect} disabled={wallet.connecting}>{wallet.connecting ? "Waiting for wallet…" : "Connect wallet"}</button>
      </p>
    );
  } else if (info && s.chainId !== info.chain_id) {
    body = (
      <div className="notice notice-warn" role="alert">
        <h3>Wrong network</h3>
        <p>Your wallet is on chain {s.chainId}; this network uses chain {info.chain_id}. Staking and claiming are switched off until you change it.</p>
        <p><button type="button" className="btn" onClick={() => void wallet.switchChain(info.chain_id)}>Switch to chain {info.chain_id}</button></p>
      </div>
    );
  } else {
    body = <p>Connected as <code title={s.account}>{shortAddress(s.account)}</code>{info ? <> on chain {info.chain_id}</> : null}.</p>;
  }
  return (
    <section className="wallet" aria-labelledby="wallet-h">
      <h2 id="wallet-h">Wallet</h2>
      {body}
      {wallet.error && <p className="tx tx-bad" role="alert">{wallet.error}</p>}
    </section>
  );
}

// ---------------------------------------------------------------- body

interface Profile { node: NodeView | null; payouts: PayoutClaim[] }

async function loadProfile(address: string, signal: AbortSignal): Promise<Profile> {
  const notFound = <T,>(fallback: T) => (e: unknown) => {
    if (e instanceof HttpError && e.status === 404) return fallback;
    throw e;
  };
  const [node, payouts] = await Promise.all([
    api.node(address, signal).catch(notFound<NodeView | null>(null)),
    api.payouts(address, signal).catch(notFound<PayoutClaim[]>([])),
  ]);
  return { node, payouts };
}

function NodeBody({ address, info, wallet }: { address: Address; info: InfoResponse; wallet: WalletApi }) {
  const profile = useAsync((s) => loadProfile(address, s), [address], 15_000);
  return (
    <Gate state={profile} what="this node">
      {(p, stale) => (
        <>
          <StaleNote stale={stale} />
          <p className="muted">Address <code>{address}</code></p>
          <StakeSection address={address} info={info} wallet={wallet} node={p.node} onChanged={profile.reload} />
          <EarningsSection address={address} info={info} wallet={wallet} payouts={p.payouts} onChanged={profile.reload} />
          <RecordSection node={p.node} />
        </>
      )}
    </Gate>
  );
}

// ---------------------------------------------------------------- chain access

interface ChainData {
  stake: bigint; balance: bigint; allowance: bigint; minStake: bigint;
  unbonding: bigint; releaseAt: number; withdrawable: bigint; reserved: bigint;
}

interface Session {
  pub: PublicClient; wallet: WalletClient; account: Address;
  token: Address; registry: Address; escrow: Address | null;
}

/** Everything needed to act: a connected account on the right chain and the contract addresses. */
function makeSession(info: InfoResponse, wallet: WalletApi): { session: Session | null; why: string | null } {
  const s = wallet.state;
  if (s.kind === "unavailable") return { session: null, why: "Connect a browser wallet to do this here." };
  if (s.kind === "disconnected") return { session: null, why: "Connect your wallet to do this here." };
  if (s.chainId !== info.chain_id) return { session: null, why: `Switch your wallet to chain ${info.chain_id} first.` };
  if (!info.token || !info.stake_registry) return { session: null, why: "The coordinator has not published its contract addresses yet." };
  const provider = getProvider();
  if (!provider) return { session: null, why: "Connect a browser wallet to do this here." };
  const { pub, wallet: wc } = makeClients(provider, s.chainId, s.account);
  return { session: { pub, wallet: wc, account: s.account, token: info.token, registry: info.stake_registry, escrow: info.job_escrow }, why: null };
}

async function readChain(sess: Session, address: Address): Promise<ChainData> {
  const r = sess.registry;
  const [stake, balance, allowance, minStake, unb, wd, reserved] = await Promise.all([
    sess.pub.readContract({ address: r, abi: stakeRegistryAbi, functionName: "stakeOf", args: [address] }),
    sess.pub.readContract({ address: sess.token, abi: tokenAbi, functionName: "balanceOf", args: [address] }),
    sess.pub.readContract({ address: sess.token, abi: tokenAbi, functionName: "allowance", args: [address, r] }),
    sess.pub.readContract({ address: r, abi: stakeRegistryAbi, functionName: "minStake" }),
    sess.pub.readContract({ address: r, abi: stakeRegistryAbi, functionName: "unbondingOf", args: [address] }),
    sess.pub.readContract({ address: r, abi: stakeRegistryAbi, functionName: "withdrawable", args: [address], blockTag: "pending" }),
    sess.pub.readContract({ address: r, abi: stakeRegistryAbi, functionName: "reserved", args: [address] }),
  ]);
  return { stake, balance, allowance, minStake, unbonding: unb[0], releaseAt: Number(unb[1]), withdrawable: wd, reserved };
}

// ---------------------------------------------------------------- stake

function StakeSection({ address, info, wallet, node, onChanged }: { address: Address; info: InfoResponse; wallet: WalletApi; node: NodeView | null; onChanged: () => void }) {
  const { session, why } = makeSession(info, wallet);
  const own = session !== null && session.account === address;
  const chain = useAsync(async () => (session && own ? readChain(session, address) : null), [session?.account, wallet.state.kind === "connected" ? wallet.state.chainId : 0, address, own]);
  const stakeNow = chain.status === "ready" && chain.data ? chain.data.stake : node?.stake ?? null;
  const minStake = chain.status === "ready" && chain.data ? chain.data.minStake : info.min_stake;
  const done = () => { chain.reload(); onChanged(); };

  return (
    <section aria-labelledby="stake-h">
      <h2 id="stake-h">Stake</h2>
      {stakeNow === null ? (
        <p>This address is not registered with this coordinator, so there is no stake to show yet.{own ? "" : " Connect the wallet that owns it to see its stake on chain."}</p>
      ) : (
        <dl className="facts">
          <div><dt>Staked</dt><dd>{formatWithSymbol(stakeNow)}</dd></div>
          <div><dt>Minimum to take part</dt><dd>{formatWithSymbol(minStake)}</dd></div>
          <div><dt>Status</dt><dd>{stakeNow >= minStake ? "Active" : "Below the minimum"}</dd></div>
        </dl>
      )}
      {chain.status === "ready" && chain.data && <ChainDetails data={chain.data} />}
      {session && !own && <p className="muted">This is not the connected account, so staking actions are off. Look up your own address to use them.</p>}
      {why && <p className="muted">{why}</p>}
      {session && own && chain.status === "loading" && <Loading what="your balance" />}
      {session && own && chain.status === "error" && <Problem message={`Could not read the contracts: ${chain.message}`} onRetry={chain.reload} />}
      {session && own && chain.status === "ready" && chain.data && <StakeActions session={session} data={chain.data} onDone={done} />}
    </section>
  );
}

function ChainDetails({ data }: { data: ChainData }) {
  const now = Date.now() / 1000;
  return (
    <ul className="plain">
      <li>In your wallet, ready to stake: {formatWithSymbol(data.balance)}</li>
      {data.unbonding > 0n && (
        <li>
          Unstaking: {formatWithSymbol(data.unbonding)}.{" "}
          {data.releaseAt > now ? <>Can be withdrawn from {clock(data.releaseAt)}. This stake is still at risk until then.</> : data.withdrawable > 0n ? <>Ready to withdraw: {formatWithSymbol(data.withdrawable)}.</> : data.reserved > 0n ? <>Waiting period is over, but a pending penalty of {formatWithSymbol(data.reserved)} is holding it back.</> : <>Waiting period is over. It can be withdrawn with the next block.</>}
        </li>
      )}
    </ul>
  );
}

function AmountForm(props: {
  id: string; label: string; button: string; max: bigint; maxLabel: string; tx: TxState; step?: string;
  onSubmit: (amount: bigint) => void; disabledReason?: string | null;
}) {
  const [text, setText] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const submit = (e: FormEvent) => {
    e.preventDefault();
    const a = parseToken(text);
    if (a === null) return setErr("Enter an amount like 25 or 0.5.");
    if (a === 0n) return setErr("The amount must be more than zero.");
    if (a > props.max) return setErr(`That is more than ${props.maxLabel} (${formatToken(props.max)} ${config.tokenSymbol}).`);
    setErr(null);
    props.onSubmit(a);
  };
  return (
    <form className="amount" onSubmit={submit} noValidate>
      <label htmlFor={props.id}>{props.label}</label>
      <div className="row">
        <input id={props.id} type="text" inputMode="decimal" autoComplete="off" value={text} aria-invalid={err !== null} aria-describedby={err ? `${props.id}-err` : undefined}
          onChange={(e) => { setText(e.target.value); setErr(null); }} placeholder={config.tokenSymbol} />
        <button type="button" className="btn btn-quiet" onClick={() => { setText(formatToken(props.max, { maxFraction: config.tokenDecimals })); setErr(null); }}>Use all</button>
        <button type="submit" className="btn" disabled={busy(props.tx) || !!props.disabledReason}>{props.button}</button>
      </div>
      {props.disabledReason && <p className="muted">{props.disabledReason}</p>}
      {err && <p id={`${props.id}-err`} className="field-error">{err}</p>}
      {props.step && busy(props.tx) && <p className="muted">{props.step}</p>}
    </form>
  );
}

function StakeActions({ session, data, onDone }: { session: Session; data: ChainData; onDone: () => void }) {
  const [stakeTx, setStakeTx] = useState<TxState>(IDLE);
  const [stakeStep, setStakeStep] = useState("");
  const [unTx, setUnTx] = useState<TxState>(IDLE);
  const [wdTx, setWdTx] = useState<TxState>(IDLE);

  const stake = async (amount: bigint) => {
    if (data.allowance < amount) {
      setStakeStep("Step 1 of 2: let the staking contract take this amount from your wallet.");
      const ok = await runTransaction(session.pub, () => session.wallet.writeContract({
        address: session.token, abi: tokenAbi, functionName: "approve", args: [session.registry, amount],
        account: session.account, chain: session.wallet.chain,
      }), setStakeTx);
      if (!ok) return;
    }
    setStakeStep(data.allowance < amount ? "Step 2 of 2: stake." : "");
    const ok = await runTransaction(session.pub, () => session.wallet.writeContract({
      address: session.registry, abi: stakeRegistryAbi, functionName: "stake", args: [amount],
      account: session.account, chain: session.wallet.chain,
    }), setStakeTx);
    if (ok) onDone();
  };

  const unstake = async (amount: bigint) => {
    const ok = await runTransaction(session.pub, () => session.wallet.writeContract({
      address: session.registry, abi: stakeRegistryAbi, functionName: "requestUnstake", args: [amount],
      account: session.account, chain: session.wallet.chain,
    }), setUnTx);
    if (ok) onDone();
  };

  const withdraw = async () => {
    const ok = await runTransaction(session.pub, () => session.wallet.writeContract({
      address: session.registry, abi: stakeRegistryAbi, functionName: "withdraw",
      account: session.account, chain: session.wallet.chain,
    }), setWdTx);
    if (ok) onDone();
  };

  const canWithdraw = data.withdrawable > 0n;
  return (
    <div className="actions">
      <AmountForm id="stake-amt" label="Stake more" button="Stake" max={data.balance} maxLabel="what is in your wallet" tx={stakeTx} step={stakeStep} onSubmit={(a) => void stake(a)}
        disabledReason={data.balance === 0n ? "Your wallet holds none of the token on this network." : null} />
      <TxStatus tx={stakeTx} doneText="Staked" />

      <AmountForm id="unstake-amt" label="Ask to unstake" button="Request unstake" max={data.stake} maxLabel="your stake" tx={unTx} onSubmit={(a) => void unstake(a)}
        disabledReason={data.stake === 0n ? "You have nothing staked." : null} />
      <p className="muted">Unstaked tokens wait out a delay before you can withdraw them, and each new request restarts that wait for everything waiting. Your node stops being eligible if its stake drops below the minimum.</p>
      <TxStatus tx={unTx} doneText="Unstake requested" />

      <p>
        <button type="button" className="btn" disabled={!canWithdraw || busy(wdTx)} onClick={() => void withdraw()}>
          {canWithdraw ? `Withdraw ${formatToken(data.withdrawable)} ${config.tokenSymbol}` : "Withdraw"}
        </button>
        {!canWithdraw && <span className="muted"> {data.unbonding > 0n ? "Not ready yet." : "Nothing is waiting to be withdrawn."}</span>}
      </p>
      <TxStatus tx={wdTx} doneText="Withdrawn" />
    </div>
  );
}

// ---------------------------------------------------------------- earnings

function EarningsSection({ address, info, wallet, payouts, onChanged }: { address: Address; info: InfoResponse; wallet: WalletApi; payouts: PayoutClaim[]; onChanged: () => void }) {
  const rows = payouts.map(splitClaim);
  const t = totals(rows);
  const { session, why } = makeSession(info, wallet);
  return (
    <section aria-labelledby="earn-h">
      <h2 id="earn-h">Earnings</h2>
      {rows.length === 0 ? (
        <Empty title="No earnings yet">Rewards appear here once this address has had work accepted in a round.</Empty>
      ) : (
        <>
          <dl className="facts">
            <div><dt>Allocated</dt><dd>{formatWithSymbol(t.allocated)}</dd><dd className="note">Earned; not yet in a final payout</dd></div>
            <div><dt>Claimable</dt><dd>{formatWithSymbol(t.claimable)}</dd><dd className="note">In a final payout; not yet paid</dd></div>
            <div><dt>Claimed</dt><dd>{formatWithSymbol(t.claimed)}</dd><dd className="note">Paid to this address</dd></div>
            <div><dt>Held</dt><dd>{formatWithSymbol(t.held)}</dd><dd className="note">Not decided yet</dd></div>
          </dl>
          <p className="muted">Allocated amounts become claimable after the coordinator publishes a payout and its challenge period ends. Anyone can send the claim; the tokens go to this address.</p>
          {t.held > 0n && <p className="muted">In private jobs nobody can see a single node&apos;s update, only its group&apos;s. Part of the pay is held until enough rounds show who did their share, then settled every 10 rounds and when the job ends. Some of it may not be paid.</p>}
          {t.claimable > 0n && why && <p className="muted">{why}</p>}
          <table className="payouts">
            <caption className="sr-only">Earnings by job</caption>
            <thead><tr><th scope="col">Job</th><th scope="col" className="num">Allocated</th><th scope="col" className="num">Claimable</th><th scope="col" className="num">Claimed</th><th scope="col" className="num">Held</th><th scope="col"><span className="sr-only">Action</span></th></tr></thead>
            <tbody>{rows.map((r) => <ClaimRow key={r.jobId} row={r} session={session} address={address} onDone={onChanged} />)}</tbody>
          </table>
        </>
      )}
    </section>
  );
}

function ClaimRow({ row, session, address, onDone }: { row: JobEarnings; session: Session | null; address: Address; onDone: () => void }) {
  const [tx, setTx] = useState<TxState>(IDLE);
  const can = session !== null && session.escrow !== null && row.claimable > 0n;
  const claim = async () => {
    if (!session || !session.escrow) return;
    const escrow = session.escrow;
    const ok = await runTransaction(session.pub, () => session.wallet.writeContract({
      address: escrow, abi: jobEscrowAbi, functionName: "claim",
      args: [BigInt(row.claim.job_id), address, row.claim.cumulative_amount, row.claim.proof],
      account: session.account, chain: session.wallet.chain,
    }), setTx);
    if (ok) onDone();
  };
  return (
    <>
      <tr>
        <th scope="row" data-label="Job"><a href={href.job(row.jobId)}>Job {row.jobId}</a></th>
        <td className="num" data-label="Allocated">{formatToken(row.allocated)}</td>
        <td className="num" data-label="Claimable">{formatToken(row.claimable)}</td>
        <td className="num" data-label="Claimed">{formatToken(row.claimed)}</td>
        <td className="num" data-label="Held">{formatToken(row.held)}</td>
        <td className="act">
          {row.claimable > 0n && (
            <button type="button" className="btn" disabled={!can || busy(tx)} onClick={() => void claim()} aria-label={`Claim ${formatToken(row.claimable)} ${config.tokenSymbol} from job ${row.jobId}`}>Claim</button>
          )}
        </td>
      </tr>
      {tx.phase !== "idle" && <tr className="tx-row"><td colSpan={6}><TxStatus tx={tx} doneText="Claimed" /></td></tr>}
    </>
  );
}

// ---------------------------------------------------------------- record

function RecordSection({ node }: { node: NodeView | null }) {
  if (node === null) {
    return (
      <section aria-labelledby="rec-h">
        <h2 id="rec-h">Track record</h2>
        <Empty title="Not registered with this coordinator">Once this address runs <code>cairn node run</code>, its rounds and reputation show up here.</Empty>
      </section>
    );
  }
  const total = node.rounds_accepted + node.rounds_rejected + node.rounds_dropped;
  return (
    <section aria-labelledby="rec-h">
      <h2 id="rec-h">Track record</h2>
      <dl className="facts">
        <div><dt>Reputation</dt><dd>{percent(node.reputation, 0)}</dd></div>
        <div><dt>Rounds</dt><dd>{total.toLocaleString("en")}</dd></div>
      </dl>
      {node.donor && <p>This node gives its work for free.</p>}
      <p>{plural(node.rounds_accepted, "round")} accepted, {plural(node.rounds_rejected, "round")} rejected, {plural(node.rounds_dropped, "round")} dropped. Device: {node.device}. Last seen {ago(node.last_seen)}.</p>
    </section>
  );
}

import { useCallback, useEffect, useState } from "react";
import {
  createPublicClient, createWalletClient, custom, defineChain, getAddress,
  type Chain, type PublicClient, type WalletClient,
} from "viem";
import type { Address } from "./api";

export interface Eip1193Provider {
  request(args: { method: string; params?: unknown[] | object }): Promise<unknown>;
  on?(event: string, listener: (...args: never[]) => void): void;
  removeListener?(event: string, listener: (...args: never[]) => void): void;
}

declare global {
  interface Window { ethereum?: Eip1193Provider }
}

export function getProvider(): Eip1193Provider | null {
  return typeof window !== "undefined" && window.ethereum ? window.ethereum : null;
}

export type WalletState =
  | { kind: "unavailable" }
  | { kind: "disconnected" }
  | { kind: "connected"; account: Address; chainId: number };

export interface WalletApi {
  state: WalletState;
  connecting: boolean;
  error: string | null;
  connect: () => Promise<void>;
  switchChain: (chainId: number) => Promise<void>;
}

function parseChainId(v: unknown): number {
  if (typeof v === "string") return v.startsWith("0x") ? parseInt(v, 16) : Number(v);
  if (typeof v === "number") return v;
  return NaN;
}

/** Turn a wallet or viem failure into one plain sentence. */
export function explainError(e: unknown): string {
  const code = typeof e === "object" && e !== null && "code" in e ? (e as { code: unknown }).code : undefined;
  const name = e instanceof Error ? e.name : "";
  const text = e instanceof Error ? e.message : "";
  if (code === 4001 || name === "UserRejectedRequestError" || /user (rejected|denied)/i.test(text)) return "You declined the request in your wallet.";
  if (code === -32002) return "Your wallet already has a request waiting. Open it to continue.";
  if (e instanceof Error) {
    const short = "shortMessage" in e && typeof e.shortMessage === "string" ? e.shortMessage : e.message;
    return short.split("\n")[0] ?? "Something went wrong.";
  }
  return "Something went wrong.";
}

export function useWallet(): WalletApi {
  const [state, setState] = useState<WalletState>(() => (getProvider() ? { kind: "disconnected" } : { kind: "unavailable" }));
  const [connecting, setConnecting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async (ask: boolean) => {
    const p = getProvider();
    if (!p) { setState({ kind: "unavailable" }); return; }
    const accounts = (await p.request({ method: ask ? "eth_requestAccounts" : "eth_accounts" })) as unknown;
    const first = Array.isArray(accounts) ? accounts[0] : undefined;
    if (typeof first !== "string") { setState({ kind: "disconnected" }); return; }
    const chainId = parseChainId(await p.request({ method: "eth_chainId" }));
    setState({ kind: "connected", account: first.toLowerCase() as Address, chainId });
  }, []);

  // Pick up an already-approved connection without prompting, and follow wallet changes.
  useEffect(() => {
    const p = getProvider();
    if (!p) return;
    refresh(false).catch(() => setState({ kind: "disconnected" }));
    const onChange = () => { refresh(false).catch(() => setState({ kind: "disconnected" })); };
    p.on?.("accountsChanged", onChange);
    p.on?.("chainChanged", onChange);
    return () => {
      p.removeListener?.("accountsChanged", onChange);
      p.removeListener?.("chainChanged", onChange);
    };
  }, [refresh]);

  const connect = useCallback(async () => {
    setError(null);
    setConnecting(true);
    try { await refresh(true); } catch (e) { setError(explainError(e)); } finally { setConnecting(false); }
  }, [refresh]);

  const switchChain = useCallback(async (chainId: number) => {
    setError(null);
    const p = getProvider();
    if (!p) return;
    try {
      await p.request({ method: "wallet_switchEthereumChain", params: [{ chainId: `0x${chainId.toString(16)}` }] });
      await refresh(false);
    } catch (e) {
      const code = typeof e === "object" && e !== null && "code" in e ? (e as { code: unknown }).code : undefined;
      setError(code === 4902
        ? `Your wallet does not know chain ${chainId}. Add that network in your wallet, then try again.`
        : explainError(e));
    }
  }, [refresh]);

  return { state, connecting, error, connect, switchChain };
}

export function makeChain(chainId: number): Chain {
  return defineChain({
    id: chainId,
    name: `Chain ${chainId}`,
    nativeCurrency: { name: "Ether", symbol: "ETH", decimals: 18 },
    // Every request goes through the wallet; the dashboard never talks to an RPC itself.
    rpcUrls: { default: { http: [] } },
  });
}

export function makeClients(provider: Eip1193Provider, chainId: number, account: Address): { pub: PublicClient; wallet: WalletClient } {
  const chain = makeChain(chainId);
  const transport = custom(provider as Parameters<typeof custom>[0]);
  return {
    pub: createPublicClient({ chain, transport }),
    wallet: createWalletClient({ chain, transport, account: getAddress(account) }),
  };
}

// ---------------------------------------------------------------- transaction state

export type TxState =
  | { phase: "idle" }
  | { phase: "wallet" } // waiting for the person to confirm in their wallet
  | { phase: "pending"; hash: `0x${string}` } // sent, waiting for a block
  | { phase: "done"; hash: `0x${string}` }
  | { phase: "error"; message: string; hash?: `0x${string}` };

export const IDLE: TxState = { phase: "idle" };

/** Send, then wait for the receipt, reporting each stage. `send` resolves with the tx hash. */
export async function runTransaction(
  pub: PublicClient,
  send: () => Promise<`0x${string}`>,
  set: (s: TxState) => void,
): Promise<boolean> {
  set({ phase: "wallet" });
  let hash: `0x${string}`;
  try {
    hash = await send();
  } catch (e) {
    set({ phase: "error", message: explainError(e) });
    return false;
  }
  set({ phase: "pending", hash });
  try {
    const receipt = await pub.waitForTransactionReceipt({ hash });
    if (receipt.status !== "success") {
      set({ phase: "error", hash, message: "The transaction was mined but failed on chain." });
      return false;
    }
    set({ phase: "done", hash });
    return true;
  } catch (e) {
    set({ phase: "error", hash, message: explainError(e) });
    return false;
  }
}

import type { TxState } from "../lib/wallet";
import { shortAddress } from "../lib/format";

export function TxStatus({ tx, doneText }: { tx: TxState; doneText: string }) {
  // Always rendered so screen readers hear changes in one live region.
  let text = "";
  let cls = "tx";
  switch (tx.phase) {
    case "idle": break;
    case "wallet": text = "Waiting for you to confirm in your wallet…"; cls += " tx-wait"; break;
    case "pending": text = `Sent (${shortAddress(tx.hash)}). Waiting for it to be mined…`; cls += " tx-wait"; break;
    case "done": text = `${doneText} (${shortAddress(tx.hash)})`; cls += " tx-ok"; break;
    case "error": text = `Not done: ${tx.message}`; cls += " tx-bad"; break;
  }
  return <p className={cls} role={tx.phase === "error" ? "alert" : "status"}>{text}</p>;
}

export const busy = (tx: TxState): boolean => tx.phase === "wallet" || tx.phase === "pending";

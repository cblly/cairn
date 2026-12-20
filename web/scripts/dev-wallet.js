// DEV ONLY. A stand-in for a browser wallet, for testing the dashboard against a local Hardhat chain:
//   CAIRN_DEV_WALLET=3 npm run dev        (use Hardhat's public account 3)
// It speaks the same interface as MetaMask (EIP-1193) and forwards requests to the local node, which
// signs with its public test accounts. It refuses every chain but 31337 and is never part of a build.
(() => {
  const RPC = "http://127.0.0.1:8545";
  const index = Number(window.__CAIRN_DEV_WALLET__);
  const listeners = {};
  let approved = false;
  let id = 0;
  const rpc = async (method, params = []) => {
    const r = await fetch(RPC, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ jsonrpc: "2.0", id: ++id, method, params }) });
    const j = await r.json();
    if (j.error) throw Object.assign(new Error(j.error.message), { code: j.error.code, data: j.error.data });
    return j.result;
  };
  const fail = (code, message) => Object.assign(new Error(message), { code });
  window.ethereum = {
    isCairnDevWallet: true,
    async request({ method, params }) {
      if ((await rpc("eth_chainId")) !== "0x7a69") throw fail(4901, "the dev wallet only works on a local chain (31337)");
      const account = (await rpc("eth_accounts"))[index];
      if (method === "eth_requestAccounts") approved = true;
      if (method === "eth_requestAccounts" || method === "eth_accounts") return approved ? [account] : [];
      if (method === "eth_sendTransaction") {
        const tx = params[0];
        if (!approved || tx.from.toLowerCase() !== account.toLowerCase()) throw fail(4100, "not authorised");
        if (window.__devWalletDecline) throw fail(4001, "User rejected the request.");
        (window.__devWalletLog ??= []).push(tx);
      }
      if (method === "wallet_switchEthereumChain") return null;
      return rpc(method, params);
    },
    on(e, f) { (listeners[e] ??= new Set()).add(f); },
    removeListener(e, f) { listeners[e]?.delete(f); },
  };
})();

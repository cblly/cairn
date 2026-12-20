/**
 * Minimal ABIs for the calls the dashboard makes. Written from docs/ARCHITECTURE.md
 * and checked against contracts/ (see the comparison note in web/README.md).
 */

export const tokenAbi = [
  { type: "function", name: "balanceOf", stateMutability: "view", inputs: [{ name: "account", type: "address" }], outputs: [{ type: "uint256" }] },
  { type: "function", name: "allowance", stateMutability: "view", inputs: [{ name: "owner", type: "address" }, { name: "spender", type: "address" }], outputs: [{ type: "uint256" }] },
  { type: "function", name: "approve", stateMutability: "nonpayable", inputs: [{ name: "spender", type: "address" }, { name: "amount", type: "uint256" }], outputs: [{ type: "bool" }] },
] as const;

export const stakeRegistryAbi = [
  { type: "function", name: "stakeOf", stateMutability: "view", inputs: [{ name: "node", type: "address" }], outputs: [{ type: "uint256" }] },
  { type: "function", name: "minStake", stateMutability: "view", inputs: [], outputs: [{ type: "uint256" }] },
  { type: "function", name: "unbondingOf", stateMutability: "view", inputs: [{ name: "node", type: "address" }], outputs: [{ name: "amount", type: "uint256" }, { name: "releaseAt", type: "uint64" }] },
  { type: "function", name: "reserved", stateMutability: "view", inputs: [{ name: "node", type: "address" }], outputs: [{ type: "uint256" }] },
  { type: "function", name: "withdrawable", stateMutability: "view", inputs: [{ name: "node", type: "address" }], outputs: [{ type: "uint256" }] },
  { type: "function", name: "stake", stateMutability: "nonpayable", inputs: [{ name: "amount", type: "uint256" }], outputs: [] },
  { type: "function", name: "requestUnstake", stateMutability: "nonpayable", inputs: [{ name: "amount", type: "uint256" }], outputs: [] },
  { type: "function", name: "withdraw", stateMutability: "nonpayable", inputs: [], outputs: [] },
] as const;

export const jobEscrowAbi = [
  {
    type: "function", name: "claim", stateMutability: "nonpayable",
    inputs: [
      { name: "jobId", type: "uint256" },
      { name: "account", type: "address" },
      { name: "cumulativeAmount", type: "uint256" },
      { name: "proof", type: "bytes32[]" },
    ],
    outputs: [],
  },
  { type: "function", name: "claimed", stateMutability: "view", inputs: [{ name: "jobId", type: "uint256" }, { name: "account", type: "address" }], outputs: [{ type: "uint256" }] },
] as const;

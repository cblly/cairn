import { HardhatUserConfig } from "hardhat/config";
import "@nomicfoundation/hardhat-toolbox";

// Only Hardhat's public development accounts are ever used. Nothing here reads real keys.
const rpcUrl = process.env.CAIRN_RPC_URL ?? "http://127.0.0.1:8545";
// Always 31337 unless a test deliberately starts a node with another id to exercise the deploy guard.
const chainId = Number(process.env.CAIRN_CHAIN_ID ?? 31337);

const config: HardhatUserConfig = {
  solidity: {
    version: "0.8.28",
    settings: {
      optimizer: { enabled: true, runs: 200 },
      evmVersion: "cancun",
    },
  },
  networks: {
    hardhat: { chainId },
    localhost: { url: rpcUrl, chainId },
  },
  paths: { sources: "./contracts", tests: "./test", cache: "./cache", artifacts: "./artifacts" },
  mocha: { timeout: 120_000 },
};

export default config;

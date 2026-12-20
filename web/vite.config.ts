import { readFileSync } from "node:fs";
import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";

// Dev server only: CAIRN_DEV_WALLET=<n> stands in for a browser wallet. See scripts/dev-wallet.js.
const devWallet = {
  name: "cairn-dev-wallet",
  apply: "serve" as const,
  transformIndexHtml() {
    const n = process.env.CAIRN_DEV_WALLET;
    if (!n || !/^\d+$/.test(n)) return [];
    const code = readFileSync(new URL("./scripts/dev-wallet.js", import.meta.url), "utf8");
    return [{ tag: "script", injectTo: "head-prepend" as const, children: `window.__CAIRN_DEV_WALLET__=${n};\n${code}` }];
  },
};

export default defineConfig({
  plugins: [react(), devWallet],
  base: "./",
  build: { sourcemap: false, target: "es2022" },
  test: {
    environment: "jsdom",
    include: ["tests/**/*.test.{ts,tsx}"],
    setupFiles: ["tests/setup.ts"],
  },
});

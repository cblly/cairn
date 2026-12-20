import { describe, expect, it, vi, afterEach } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import type { PublicClient } from "viem";
import { App } from "../src/App";
import { runTransaction, type TxState } from "../src/lib/wallet";
import { info, jsonResponse } from "./fixtures";

afterEach(() => { vi.unstubAllGlobals(); });

const HASH = ("0x" + "ab".repeat(32)) as `0x${string}`;

function recorder() {
  const seen: TxState[] = [];
  return { seen, set: (s: TxState) => { seen.push(s); } };
}

describe("runTransaction states", () => {
  it("goes wallet, pending, done", async () => {
    const r = recorder();
    const pub = { waitForTransactionReceipt: vi.fn(async () => ({ status: "success" })) } as unknown as PublicClient;
    expect(await runTransaction(pub, async () => HASH, r.set)).toBe(true);
    expect(r.seen.map((s) => s.phase)).toEqual(["wallet", "pending", "done"]);
  });
  it("reports a declined signature plainly", async () => {
    const r = recorder();
    const pub = { waitForTransactionReceipt: vi.fn() } as unknown as PublicClient;
    const ok = await runTransaction(pub, async () => { throw Object.assign(new Error("denied"), { code: 4001 }); }, r.set);
    expect(ok).toBe(false);
    const last = r.seen[r.seen.length - 1];
    expect(last?.phase === "error" && last.message).toMatch(/declined/);
  });
  it("reports a reverted transaction", async () => {
    const r = recorder();
    const pub = { waitForTransactionReceipt: vi.fn(async () => ({ status: "reverted" })) } as unknown as PublicClient;
    expect(await runTransaction(pub, async () => HASH, r.set)).toBe(false);
    const last = r.seen[r.seen.length - 1];
    expect(last?.phase === "error" && last.hash).toBe(HASH);
  });
});

describe("App shell", () => {
  it("navigates between screens and marks the current one", async () => {
    vi.stubGlobal("matchMedia", () => ({ matches: false, addEventListener() {}, removeEventListener() {} }));
    vi.stubGlobal("fetch", vi.fn(async (u: string) => (new URL(u).pathname === "/v1/info" ? jsonResponse(info) : jsonResponse({ detail: "no" }, 404))));
    render(<App />);
    fireEvent.click(screen.getByRole("link", { name: "Run a node" }));
    window.location.hash = "#/run";
    await screen.findByRole("heading", { name: "Run a node", level: 1 });
    window.location.hash = "#/node";
    await screen.findByRole("heading", { name: "My node", level: 1 });
    expect(screen.getByRole("link", { name: "My node" }).getAttribute("aria-current")).toBe("page");
  });

  it("toggles theme", () => {
    vi.stubGlobal("matchMedia", () => ({ matches: false, addEventListener() {}, removeEventListener() {} }));
    vi.stubGlobal("fetch", vi.fn(() => new Promise(() => {})));
    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: "Switch to dark theme" }));
    expect(document.documentElement.dataset.theme).toBe("dark");
    expect(screen.getByRole("button", { name: "Switch to light theme" })).toBeTruthy();
  });
});

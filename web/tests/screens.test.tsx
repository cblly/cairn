import { describe, expect, it, vi, beforeEach, afterEach } from "vitest";
import { render, screen, waitFor, fireEvent } from "@testing-library/react";
import { NetworkPage } from "../src/pages/Network";
import { JobPage } from "../src/pages/Job";
import { NodePage } from "../src/pages/Node";
import { RunPage } from "../src/pages/Run";
import { Chart } from "../src/components/Chart";
import { ADDR, info, job, jsonResponse, node, payout, round, stats } from "./fixtures";

type Handler = (path: string) => Response | Promise<Response>;
function serve(h: Handler) {
  vi.stubGlobal("fetch", vi.fn(async (url: string) => h(new URL(url).pathname)));
}

beforeEach(() => { vi.stubGlobal("matchMedia", () => ({ matches: false, addEventListener() {}, removeEventListener() {} })); });
afterEach(() => { vi.unstubAllGlobals(); });

describe("Network", () => {
  it("shows a loading state first", () => {
    serve(() => new Promise<Response>(() => {}));
    render(<NetworkPage />);
    expect(screen.getByRole("status").textContent).toMatch(/Loading network/);
  });

  it("lists jobs with their real numbers", async () => {
    serve((p) => (p === "/v1/stats" ? jsonResponse(stats) : jsonResponse([job])));
    render(<NetworkPage />);
    await screen.findByRole("link", { name: "Test job" });
    expect(screen.getByText("200 CAIRN")).toBeTruthy();
    expect(screen.getByText("40 CAIRN")).toBeTruthy();
    expect(screen.getByText("83.0%")).toBeTruthy();
    expect(screen.getByText(/5 of 20 rounds/)).toBeTruthy();
  });

  it("explains an empty network", async () => {
    serve((p) => (p === "/v1/stats" ? jsonResponse({ ...stats, jobs_total: 0, jobs_open: 0 }) : jsonResponse([])));
    render(<NetworkPage />);
    await screen.findByText("No jobs yet");
  });

  it("says when the coordinator is offline", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => { throw new TypeError("Failed to fetch"); }));
    render(<NetworkPage />);
    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toMatch(/not answering/);
    expect(screen.getByRole("button", { name: "Try again" })).toBeTruthy();
  });

  it("reports a malformed response instead of crashing", async () => {
    serve((p) => (p === "/v1/stats" ? jsonResponse({ nope: 1 }) : jsonResponse([])));
    render(<NetworkPage />);
    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toMatch(/Unexpected response/);
  });

  it("surfaces server errors", async () => {
    serve(() => jsonResponse({ detail: "database is on fire" }, 500));
    render(<NetworkPage />);
    expect((await screen.findByRole("alert")).textContent).toMatch(/database is on fire/);
  });
});

describe("Job", () => {
  it("shows spec, privacy sentence, rounds with reasons", async () => {
    serve((p) => (p.endsWith("/rounds") ? jsonResponse([round]) : jsonResponse(job)));
    render(<JobPage id={1} />);
    await screen.findByRole("heading", { name: "Test job", level: 1 });
    expect(screen.getByText(/never leaves your machine/)).toBeTruthy();
    expect(screen.getByText(/validation loss rose too far/)).toBeTruthy();
    expect(screen.getByText(/1 accepted, 1 rejected/)).toBeTruthy();
    expect(screen.getAllByRole("img").some((i) => /Accuracy on validation data: 1 value/.test(i.querySelector("desc")?.textContent ?? ""))).toBe(true);
  });

  it("handles an unknown job", async () => {
    serve(() => jsonResponse({ detail: "Unknown job" }, 404));
    render(<JobPage id={9} />);
    expect((await screen.findByRole("alert")).textContent).toMatch(/Unknown job/);
  });

  it("shows no chart values when none exist", () => {
    render(<Chart title="Loss" xLabel="Round" yLabel="Loss" points={[]} format={String} />);
    expect(screen.getByText(/No loss has been recorded yet/)).toBeTruthy();
  });
});

function fakeWallet(chainId: string, account = ADDR) {
  const request = vi.fn(async ({ method }: { method: string }) => {
    if (method === "eth_accounts" || method === "eth_requestAccounts") return [account];
    if (method === "eth_chainId") return chainId;
    throw new Error(`unexpected ${method}`);
  });
  (window as { ethereum?: unknown }).ethereum = { request, on() {}, removeListener() {} };
  return request;
}

function serveNode() {
  serve((p) => {
    if (p === "/v1/info") return jsonResponse(info);
    if (p.startsWith("/v1/nodes/")) return jsonResponse(node);
    if (p.startsWith("/v1/payouts/")) return jsonResponse([payout]);
    return jsonResponse({ detail: "nope" }, 404);
  });
}

describe("My node", () => {
  it("asks for an address when none is given", async () => {
    serveNode();
    render(<NodePage address={null} />);
    expect(screen.getByText("No address yet")).toBeTruthy();
    expect(screen.getByText(/No browser wallet found/)).toBeTruthy();
  });

  it("rejects something that is not an address", () => {
    serveNode();
    render(<NodePage address="hello" />);
    expect(screen.getByRole("alert").textContent).toMatch(/not an address/);
  });

  it("splits earnings exactly and disables actions without a wallet", async () => {
    serveNode();
    render(<NodePage address={ADDR} />);
    await screen.findByText("Allocated", { selector: "dt" });
    const facts = screen.getByText("Claimable", { selector: "dt" }).closest("div");
    expect(facts?.textContent).toMatch(/15 CAIRN/);
    expect(screen.getByText("Claimed", { selector: "dt" }).closest("div")?.textContent).toMatch(/5 CAIRN/);
    expect(screen.getByText("Allocated", { selector: "dt" }).closest("div")?.textContent).toMatch(/10 CAIRN/);
    expect(screen.getByText("500 CAIRN")).toBeTruthy();
    const claim = screen.getByRole("button", { name: /Claim 15 CAIRN from job 1/ });
    expect((claim as HTMLButtonElement).disabled).toBe(true);
    expect(screen.getAllByText(/Connect a browser wallet|Connect your wallet/).length).toBeGreaterThan(0);
  });

  it("shows an explicit wrong-network state and turns off actions", async () => {
    fakeWallet("0x1");
    serveNode();
    render(<NodePage address={ADDR} />);
    const warn = await screen.findByText("Wrong network");
    expect(warn.closest("[role=alert]")?.textContent).toMatch(/chain 1; this network uses chain 31337/);
    expect(screen.getByRole("button", { name: "Switch to chain 31337" })).toBeTruthy();
    await screen.findByText("Allocated", { selector: "dt" });
    expect((screen.getByRole("button", { name: /Claim 15 CAIRN/ }) as HTMLButtonElement).disabled).toBe(true);
    expect(screen.queryByRole("button", { name: "Request unstake" })).toBeNull();
  });

  it("asks the wallet to switch when told to", async () => {
    const request = fakeWallet("0x1");
    serveNode();
    render(<NodePage address={ADDR} />);
    fireEvent.click(await screen.findByRole("button", { name: "Switch to chain 31337" }));
    await waitFor(() => expect(request).toHaveBeenCalledWith({ method: "wallet_switchEthereumChain", params: [{ chainId: "0x7a69" }] }));
  });

  it("offers to connect when the wallet is not connected", async () => {
    (window as { ethereum?: unknown }).ethereum = { request: vi.fn(async () => []), on() {}, removeListener() {} };
    serveNode();
    render(<NodePage address={null} />);
    expect(await screen.findByRole("button", { name: "Connect wallet" })).toBeTruthy();
  });

  it("treats a 404 node as not registered but still shows earnings", async () => {
    serve((p) => {
      if (p === "/v1/info") return jsonResponse(info);
      if (p.startsWith("/v1/nodes/")) return jsonResponse({ detail: "no" }, 404);
      return jsonResponse([]);
    });
    render(<NodePage address={ADDR} />);
    await screen.findByText("Not registered with this coordinator");
    expect(screen.getByText("No earnings yet")).toBeTruthy();
  });
});

describe("Run a node", () => {
  it("gives the three commands", () => {
    render(<RunPage />);
    expect(screen.getByLabelText("Create a wallet").textContent).toBe("cairn wallet new");
    expect(screen.getByLabelText("Stake tokens").textContent).toBe("cairn node stake");
    expect(screen.getByLabelText("Run a node on a job").textContent).toContain("cairn node run --job");
  });
});

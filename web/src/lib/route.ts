import { useEffect, useState } from "react";

export type Route =
  | { page: "network" }
  | { page: "job"; id: number }
  | { page: "node"; address: string | null }
  | { page: "run" }
  | { page: "missing"; path: string };

export function parseHash(hash: string): Route {
  const path = hash.replace(/^#/, "").replace(/^\/+|\/+$/g, "");
  if (path === "") return { page: "network" };
  const parts = path.split("/");
  if (parts[0] === "jobs" && parts.length === 2 && /^\d+$/.test(parts[1] ?? "")) {
    return { page: "job", id: Number(parts[1]) };
  }
  if (parts[0] === "node" && parts.length <= 2) {
    return { page: "node", address: parts[1] ? decodeURIComponent(parts[1]) : null };
  }
  if (parts[0] === "run" && parts.length === 1) return { page: "run" };
  return { page: "missing", path };
}

export function useRoute(): Route {
  const [hash, setHash] = useState(() => window.location.hash);
  useEffect(() => {
    const on = () => setHash(window.location.hash);
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  return parseHash(hash);
}

export const href = {
  network: () => "#/",
  job: (id: number) => `#/jobs/${id}`,
  node: (address?: string) => (address ? `#/node/${address}` : "#/node"),
  run: () => "#/run",
};

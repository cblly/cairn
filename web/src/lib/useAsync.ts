import { useCallback, useEffect, useRef, useState } from "react";
import { HttpError, OfflineError } from "./api";

export type Async<T> =
  | { status: "loading" }
  | { status: "ready"; data: T; refreshing: boolean; stale: boolean }
  | { status: "offline"; base: string }
  | { status: "notfound"; message: string }
  | { status: "error"; message: string };

/**
 * Runs `load` on mount and whenever `deps` change; refetches every `pollMs` while
 * the tab is visible. Keeps the last good data on screen if a refresh fails.
 */
export function useAsync<T>(load: (signal: AbortSignal) => Promise<T>, deps: readonly unknown[], pollMs = 0): Async<T> & { reload: () => void } {
  const [state, setState] = useState<Async<T>>({ status: "loading" });
  const [tick, setTick] = useState(0);
  const loadRef = useRef(load);
  loadRef.current = load;
  const reload = useCallback(() => setTick((t) => t + 1), []);

  useEffect(() => {
    const ctl = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    let first = true;

    const run = async () => {
      if (!first) setState((s) => (s.status === "ready" ? { ...s, refreshing: true } : s));
      try {
        const data = await loadRef.current(ctl.signal);
        if (!ctl.signal.aborted) setState({ status: "ready", data, refreshing: false, stale: false });
      } catch (e) {
        if (ctl.signal.aborted) return;
        setState((prev) => {
          if (prev.status === "ready" && !first) return { ...prev, refreshing: false, stale: true }; // keep last good data
          if (e instanceof OfflineError) return { status: "offline", base: e.base };
          if (e instanceof HttpError && e.status === 404) return { status: "notfound", message: e.detail || "Not found" };
          return { status: "error", message: e instanceof Error ? e.message : "Something went wrong" };
        });
      }
      first = false;
      if (pollMs > 0 && !ctl.signal.aborted) timer = setTimeout(poll, pollMs);
    };
    const poll = () => {
      if (document.visibilityState === "hidden") { timer = setTimeout(poll, pollMs); return; }
      void run();
    };

    setState({ status: "loading" });
    void run();
    return () => { ctl.abort(); if (timer) clearTimeout(timer); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, pollMs, tick]);

  return { ...state, reload };
}

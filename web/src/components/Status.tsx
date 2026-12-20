import type { ReactNode } from "react";
import { config } from "../lib/config";
import type { Async } from "../lib/useAsync";

export function Loading({ what }: { what: string }) {
  return <p className="status" role="status"><span className="pulse" aria-hidden="true" />Loading {what}…</p>;
}

export function Offline({ base, onRetry }: { base: string; onRetry: () => void }) {
  return (
    <div className="notice notice-warn" role="alert">
      <h2>The coordinator is not answering</h2>
      <p>The dashboard could not reach <code>{base}</code>. The coordinator may be down, or its address may be wrong
        (the address is set with <code>VITE_COORDINATOR_URL</code> when the dashboard is built).</p>
      <p><button type="button" className="btn" onClick={onRetry}>Try again</button></p>
    </div>
  );
}

export function Problem({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div className="notice notice-error" role="alert">
      <h2>Something went wrong</h2>
      <p>{message}</p>
      {onRetry && <p><button type="button" className="btn" onClick={onRetry}>Try again</button></p>}
    </div>
  );
}

export function Empty({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="empty">
      <p className="empty-title">{title}</p>
      {children && <div className="muted">{children}</div>}
    </div>
  );
}

export function StaleNote({ stale }: { stale: boolean }) {
  if (!stale) return null;
  return <p className="notice notice-warn" role="status">Could not refresh just now. Showing the last data received from {config.coordinatorUrl}.</p>;
}

/** Renders loading, offline and error states; calls `children` with data when ready. */
export function Gate<T>({ state, what, children }: { state: Async<T> & { reload: () => void }; what: string; children: (data: T, stale: boolean) => ReactNode }) {
  switch (state.status) {
    case "loading": return <Loading what={what} />;
    case "offline": return <Offline base={state.base} onRetry={state.reload} />;
    case "notfound": return <Problem message={state.message} />;
    case "error": return <Problem message={state.message} onRetry={state.reload} />;
    case "ready": return <>{children(state.data, state.stale)}</>;
  }
}

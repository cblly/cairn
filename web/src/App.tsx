import { lazy, Suspense, useEffect, useState } from "react";
import { config } from "./lib/config";
import { href, useRoute, type Route } from "./lib/route";
import { NetworkPage } from "./pages/Network";
import { JobPage } from "./pages/Job";
const NodePage = lazy(() => import("./pages/Node").then((m) => ({ default: m.NodePage })));
import { RunPage } from "./pages/Run";
import { Empty, Loading } from "./components/Status";

type Theme = "light" | "dark";

function systemTheme(): Theme {
  return window.matchMedia?.("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function ThemeToggle() {
  const [theme, setTheme] = useState<Theme>(() => {
    const t = document.documentElement.dataset.theme;
    return t === "light" || t === "dark" ? t : systemTheme();
  });
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);
  const next: Theme = theme === "dark" ? "light" : "dark";
  return (
    <button type="button" className="btn btn-quiet theme" onClick={() => {
      setTheme(next);
      try { localStorage.setItem("cairn-theme", next); } catch { /* storage unavailable */ }
    }} aria-label={`Switch to ${next} theme`}>
      {theme === "dark" ? "Light" : "Dark"} theme
    </button>
  );
}

function Nav({ route }: { route: Route }) {
  const items: { label: string; to: string; on: boolean }[] = [
    { label: "Network", to: href.network(), on: route.page === "network" || route.page === "job" },
    { label: "My node", to: href.node(), on: route.page === "node" },
    { label: "Run a node", to: href.run(), on: route.page === "run" },
  ];
  return (
    <nav aria-label="Main">
      <ul>
        {items.map((i) => (
          <li key={i.to}><a href={i.to} aria-current={i.on ? "page" : undefined}>{i.label}</a></li>
        ))}
      </ul>
    </nav>
  );
}

function Page({ route }: { route: Route }) {
  switch (route.page) {
    case "network": return <NetworkPage />;
    case "job": return <JobPage id={route.id} />;
    case "node": return <Suspense fallback={<Loading what="page" />}><NodePage address={route.address} /></Suspense>;
    case "run": return <RunPage />;
    case "missing": return <Empty title="There is no page here"><a href={href.network()}>Go to the network</a></Empty>;
  }
}

export function App() {
  const route = useRoute();
  useEffect(() => {
    const titles: Record<Route["page"], string> = { network: "Network", job: "Job", node: "My node", run: "Run a node", missing: "Not found" };
    document.title = `${titles[route.page]} · Cairn`;
    // Move focus to the new page's heading so keyboard and screen-reader users land on it.
    window.scrollTo(0, 0);
  }, [route]);

  return (
    <>
      <a className="skip" href="#main" onClick={(e) => { e.preventDefault(); document.getElementById("main")?.focus(); }}>Skip to content</a>
      <header className="site">
        <a className="brand" href={href.network()}>
          <svg viewBox="0 0 32 32" width="26" height="26" aria-hidden="true">
            <ellipse className="stone stone-a" cx="16" cy="26" rx="12" ry="4.5" />
            <ellipse className="stone stone-b" cx="16" cy="18" rx="9" ry="4" />
            <ellipse className="stone stone-c" cx="16" cy="11" rx="6" ry="3.5" />
            <ellipse className="stone stone-a" cx="16" cy="5.5" rx="3.2" ry="2.5" />
          </svg>
          <span>Cairn</span>
        </a>
        <Nav route={route} />
        <ThemeToggle />
      </header>
      <main id="main" tabIndex={-1}><Page key={JSON.stringify(route)} route={route} /></main>
      <footer className="site">
        <p>Reading from <code>{config.coordinatorUrl}</code>. This page loads nothing from other sites and keeps only your theme choice, in this browser.</p>
      </footer>
    </>
  );
}

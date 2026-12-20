import { useRef, useState } from "react";

export function CopyCommand({ command, label }: { command: string; label: string }) {
  const [msg, setMsg] = useState("");
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);

  const copy = async () => {
    let ok = false;
    try {
      await navigator.clipboard.writeText(command);
      ok = true;
    } catch {
      ok = false;
    }
    setMsg(ok ? "Copied" : "Copy failed: select the text and copy it yourself");
    clearTimeout(timer.current);
    timer.current = setTimeout(() => setMsg(""), 2500);
  };

  return (
    <div className="command">
      <pre tabIndex={0} aria-label={label}><code>{command}</code></pre>
      <button type="button" className="btn btn-quiet" onClick={() => void copy()} aria-label={`Copy: ${label}`}>Copy</button>
      <span className="sr-or-note" role="status">{msg}</span>
    </div>
  );
}

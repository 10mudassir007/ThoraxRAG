import { useCallback, useEffect, useState } from "react";
import { RefreshCw, ShieldAlert } from "lucide-react";

type StatusState = { text: string; error: boolean };

/**
 * Test-only diagnostics page served at GET /test/ (X-Test-Only: true).
 * Reads GET /test/health and prints the raw diagnostics JSON.
 */
export function DiagnosticsApp() {
  const [output, setOutput] = useState("Loading…");
  const [status, setStatus] = useState<StatusState>({ text: "Loading…", error: false });
  const [loading, setLoading] = useState(false);

  const load = useCallback(async () => {
    setLoading(true);
    setStatus({ text: "Loading…", error: false });
    try {
      const response = await fetch("/test/health", { cache: "no-store" });
      const text = await response.text();
      let body: unknown;
      try {
        body = JSON.parse(text);
      } catch {
        body = text;
      }
      if (!response.ok) {
        const rawDetail =
          body && typeof body === "object" && "detail" in body
            ? (body as { detail: unknown }).detail
            : response.statusText;
        const detail = typeof rawDetail === "string" ? rawDetail : JSON.stringify(rawDetail);
        throw new Error(`HTTP ${response.status} — ${detail}`);
      }
      setOutput(JSON.stringify(body, null, 2));
      setStatus({
        text: `OK · request ${response.headers.get("X-Request-ID") || "?"}`,
        error: false,
      });
    } catch (error) {
      setOutput("");
      const message = error instanceof Error ? error.message : String(error);
      setStatus({ text: `Could not load diagnostics: ${message}`, error: true });
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  return (
    <div className="diag-page" id="top">
      <div className="diag-note" role="note">
        <div className="diag-note__inner">
          <ShieldAlert className="diag-note__mark" size={17} strokeWidth={1.75} aria-hidden="true" />
          <div>
            <strong>Test-only page.</strong> This diagnostics page and <code>GET /test/health</code>{" "}
            are the only test-only routes (responses carry <code>X-Test-Only: true</code>). The
            product UI lives at <a href="/">/</a>.
          </div>
        </div>
      </div>

      <main className="diag-main">
        <header className="diag-head">
          <h1>ThoraxRAG diagnostics</h1>
          <p>
            Manual check surface for index, provider, confidence-pool and label-sharing
            metadata. Not part of the product UI.
          </p>
        </header>

        <section className="diag-panel ticks" aria-label="Diagnostics output">
          <div className="diag-actions">
            <button
              id="refresh"
              className="btn btn--sm"
              type="button"
              disabled={loading}
              onClick={() => void load()}
            >
              <RefreshCw className="btn__icon" size={15} strokeWidth={1.75} aria-hidden="true" />
              Refresh <code>GET /test/health</code>
            </button>
            <p
              id="status"
              className={`diag-status${status.error ? " diag-status--error" : ""}`}
              role="status"
              aria-live="polite"
            >
              {status.text}
            </p>
          </div>
          <pre className="diag-pre" id="output">
            {output}
          </pre>
        </section>

        <section className="diag-panel ticks" aria-label="Route summary">
          <h2>Route summary</h2>
          <ul className="diag-list">
            <li>
              <a href="/">/</a> — product UI (not test-only)
            </li>
            <li>
              <code>GET /api/status</code>, <code>GET /api/studies</code>,{" "}
              <code>POST /api/search/*</code>, <code>POST /api/ask</code>,{" "}
              <code>POST /api/ask/stream</code>, <code>GET /api/images/*</code> — product API
            </li>
            <li>
              <code>GET /test/</code>, <code>GET /test/health</code> — test-only (disabled with{" "}
              <code>ENABLE_TEST_UI=false</code>)
            </li>
          </ul>
        </section>
      </main>
    </div>
  );
}

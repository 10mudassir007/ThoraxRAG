/**
 * Local stand-in for the Vercel deployment (vercel.json + api/proxy.js).
 *
 * Emulates the two rewrites in vercel.json:
 *   /            -> app/static/index.html
 *   /api/<rest>  -> api/proxy?target=api/<rest>
 * and runs the real BFF proxy handler against FASTAPI_BACKEND_URL with
 * BACKEND_API_KEY.  Useful for verifying the proxy -> FastAPI path locally:
 *
 *   $env:FASTAPI_BACKEND_URL = "http://127.0.0.1:7860"
 *   $env:BACKEND_API_KEY = "<same value as APP_API_KEY>"
 *   node scripts/proxy_local.mjs            # listens on 127.0.0.1:8787
 *
 * This is a development/verification harness, not the production deployment.
 */

import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";

import handler from "../api/proxy.js";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const PORT = Number(process.env.PORT || 8787);
const HOST = process.env.HOST || "127.0.0.1";

function parseQuery(searchParams) {
  const query = {};
  for (const [key, value] of searchParams.entries()) {
    if (key in query) {
      query[key] = Array.isArray(query[key]) ? [...query[key], value] : [query[key], value];
    } else {
      query[key] = value;
    }
  }
  return query;
}

const server = http.createServer((req, res) => {
  const url = new URL(req.url, `http://${req.headers.host || "localhost"}`);

  if (url.pathname === "/" && (req.method === "GET" || req.method === "HEAD")) {
    const html = fs.readFileSync(path.join(ROOT, "app", "static", "index.html"), "utf8");
    res.writeHead(200, {
      "content-type": "text/html; charset=utf-8",
      "cache-control": "no-cache",
      "x-content-type-options": "nosniff",
      "x-frame-options": "DENY",
    });
    res.end(req.method === "HEAD" ? undefined : html);
    return;
  }

  if (url.pathname.startsWith("/api/")) {
    const isProxyPath = url.pathname === "/api/proxy";
    const rest = url.pathname.slice("/api/".length);
    if (!isProxyPath && !rest) {
      res.writeHead(404, { "content-type": "application/json" });
      res.end(JSON.stringify({ detail: "Not found" }));
      return;
    }
    req.query = parseQuery(url.searchParams);
    if (!isProxyPath) {
      // Mirrors: { "source": "/api/(.*)", "destination": "/api/proxy?target=api/$1" }
      req.query = { ...req.query, target: `api/${rest}` };
    }
    handler(req, res).catch((err) => {
      if (!res.headersSent) res.writeHead(500, { "content-type": "application/json" });
      res.end(JSON.stringify({ detail: err instanceof Error ? err.message : "proxy error" }));
    });
    return;
  }

  res.writeHead(404, { "content-type": "application/json" });
  res.end(JSON.stringify({ detail: "Not found" }));
});

server.listen(PORT, HOST, () => {
  console.log(`Local Vercel-like proxy on http://${HOST}:${PORT}`);
});

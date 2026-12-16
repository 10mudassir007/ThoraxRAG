/**
 * Proxy tests for api/proxy.js (run with: node --test tests/proxy.test.mjs).
 *
 * Wraps the Vercel handler in a plain Node HTTP server (adding req.query the
 * way Vercel does) and points it at a local mock upstream, so the proxy's
 * auth-header injection, path allow-list, error handling and SSE streaming are
 * verified without deploying anything.
 */

import assert from "node:assert/strict";
import http from "node:http";
import { after, before, test } from "node:test";

import handler from "../api/proxy.js";

let upstream;
let proxy;
let upstreamUrl;
const seen = [];

before(async () => {
  upstream = http.createServer((req, res) => {
    seen.push({
      method: req.method,
      url: req.url,
      headers: req.headers,
    });
    if (req.url === "/api/ask/stream") {
      res.writeHead(200, {
        "content-type": "text/event-stream",
        "cache-control": "no-store",
        "x-request-id": "upstream-req-1",
      });
      res.write('data: {"type":"token","text":"Hello "}\n\n');
      setTimeout(() => {
        res.write('data: {"type":"final","result":{"answer":"Hello world"}}\n\n');
        res.end();
      }, 25);
      return;
    }
    if (req.url.startsWith("/api/boom")) {
      res.writeHead(500, { "content-type": "application/json" });
      res.end(JSON.stringify({ detail: "boom" }));
      return;
    }
    res.writeHead(200, {
      "content-type": "application/json",
      "x-request-id": "upstream-req-1",
      "x-ratelimit-limit": "5",
    });
    res.end(JSON.stringify({ ok: true, url: req.url }));
  });
  await new Promise((resolve) => upstream.listen(0, "127.0.0.1", resolve));
  const upstreamPort = upstream.address().port;
  upstreamUrl = `http://127.0.0.1:${upstreamPort}`;

  proxy = http.createServer((req, res) => {
    const url = new URL(req.url, "http://localhost");
    req.query = {};
    for (const [key, value] of url.searchParams.entries()) {
      if (key in req.query) {
        req.query[key] = Array.isArray(req.query[key])
          ? [...req.query[key], value]
          : [req.query[key], value];
      } else {
        req.query[key] = value;
      }
    }
    handler(req, res).catch((err) => {
      res.statusCode = 599;
      res.end(String(err));
    });
  });
  await new Promise((resolve) => proxy.listen(0, "127.0.0.1", resolve));
});

after(async () => {
  await new Promise((resolve) => proxy.close(resolve));
  await new Promise((resolve) => upstream.close(resolve));
});

function proxyUrl() {
  return `http://127.0.0.1:${proxy.address().port}`;
}

function configure(env = {}) {
  process.env.FASTAPI_BACKEND_URL = upstreamUrl;
  process.env.BACKEND_API_KEY = "server-only-secret";
  for (const [key, value] of Object.entries(env)) {
    if (value === undefined) delete process.env[key];
    else process.env[key] = value;
  }
}

test("forwards allowed /api path with server-side API key and request id", async () => {
  configure();
  seen.length = 0;
  const response = await fetch(`${proxyUrl()}/api/proxy?target=api/studies&k=3`, {
    headers: { "x-request-id": "client-trace-7" },
  });
  assert.equal(response.status, 200);
  assert.equal(response.headers.get("x-request-id"), "upstream-req-1");
  assert.equal(response.headers.get("x-ratelimit-limit"), "5");
  const body = await response.json();
  assert.equal(body.ok, true);
  assert.equal(body.url, "/api/studies?k=3");
  assert.equal(seen.length, 1);
  assert.equal(seen[0].headers["x-api-key"], "server-only-secret");
  assert.equal(seen[0].headers["x-request-id"], "client-trace-7");
  assert.equal(seen[0].headers["x-forwarded-for"], "127.0.0.1");
});

test("rejects disallowed targets, traversal and unsupported methods", async () => {
  configure();
  for (const target of ["test/health", "../secret", "api/../../x", "healthz", ""]) {
    const response = await fetch(
      `${proxyUrl()}/api/proxy?target=${encodeURIComponent(target)}`,
    );
    assert.equal(response.status, 400, target);
  }
  const put = await fetch(`${proxyUrl()}/api/proxy?target=api/studies`, { method: "PUT" });
  assert.equal(put.status, 405);
});

test("returns 500 when proxy env is missing", async () => {
  configure({ BACKEND_API_KEY: undefined });
  const response = await fetch(`${proxyUrl()}/api/proxy?target=api/studies`);
  assert.equal(response.status, 500);
  const body = await response.json();
  assert.match(body.detail, /misconfigured/);
});

test("propagates upstream status and streams SSE chunks", async () => {
  configure();
  const upstreamError = await fetch(`${proxyUrl()}/api/proxy?target=api/boom`);
  assert.equal(upstreamError.status, 500);

  const response = await fetch(`${proxyUrl()}/api/proxy?target=api/ask/stream`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ question: "q" }),
  });
  assert.equal(response.status, 200);
  assert.match(response.headers.get("content-type"), /text\/event-stream/);
  assert.equal(response.headers.get("cache-control"), "no-store");
  const body = await response.text();
  assert.match(body, /"type":"token"/);
  assert.match(body, /"type":"final"/);
});

test("returns 502 when the upstream is unreachable", async () => {
  configure({ FASTAPI_BACKEND_URL: "http://127.0.0.1:1" });
  const response = await fetch(`${proxyUrl()}/api/proxy?target=api/studies`);
  assert.equal(response.status, 502);
  const body = await response.json();
  assert.match(body.detail, /Upstream FastAPI request failed/);
});

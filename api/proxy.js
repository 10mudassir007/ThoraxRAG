/**
 * Vercel Serverless BFF (Backend-for-Frontend) Proxy for ThoraxRAG.
 *
 * Keeps BACKEND_API_KEY strictly on the server so it never appears in
 * browser DevTools, network requests, or client-side JavaScript.
 *
 * Only product API paths are proxied (``api/...``); the test-only
 * ``/test/*`` surface is not reachable through this proxy.
 */

export const config = {
  api: {
    bodyParser: false,
  },
  maxDuration: 60,
};

const ALLOWED_TARGET = /^api\/[a-zA-Z0-9_.\-\/]+$/;
const ALLOWED_METHODS = new Set(["GET", "POST", "HEAD"]);
const SAFE_REQUEST_ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/;

const FORWARDED_RESPONSE_HEADERS = [
  "content-type",
  "cache-control",
  "retry-after",
  "server-timing",
  "x-ratelimit-limit",
  "x-ratelimit-remaining",
  "x-ratelimit-reset",
  "x-request-id",
];

function sendJson(res, status, payload) {
  const body = JSON.stringify(payload);
  res.statusCode = status;
  res.setHeader("content-type", "application/json; charset=utf-8");
  res.setHeader("cache-control", "no-store");
  res.end(body);
}

function getClientIp(req) {
  const vercelIp = req.headers["x-vercel-forwarded-for"];
  if (typeof vercelIp === "string" && vercelIp.trim()) {
    return vercelIp.split(",")[0].trim();
  }
  const forwarded = req.headers["x-forwarded-for"];
  if (typeof forwarded === "string" && forwarded.trim()) {
    return forwarded.split(",")[0].trim();
  }
  return req.socket?.remoteAddress || "unknown";
}

export default async function handler(req, res) {
  const backendUrl = (process.env.FASTAPI_BACKEND_URL || "").replace(/\/+$/, "");
  const apiKey = (process.env.BACKEND_API_KEY || "").trim();

  if (!backendUrl || !apiKey) {
    sendJson(res, 500, {
      detail: "Vercel proxy is misconfigured: set FASTAPI_BACKEND_URL and BACKEND_API_KEY.",
    });
    return;
  }

  const method = String(req.method || "GET").toUpperCase();
  if (!ALLOWED_METHODS.has(method)) {
    sendJson(res, 405, { detail: "Method not allowed." });
    return;
  }

  const rawTarget = Array.isArray(req.query.target)
    ? req.query.target.join("/")
    : String(req.query.target || "");

  if (!ALLOWED_TARGET.test(rawTarget) || rawTarget.includes("..")) {
    sendJson(res, 400, { detail: "Invalid API target path." });
    return;
  }

  const upstreamUrl = new URL(`${backendUrl}/${rawTarget}`);
  for (const [key, value] of Object.entries(req.query)) {
    if (key === "target") continue;
    if (Array.isArray(value)) {
      for (const item of value) upstreamUrl.searchParams.append(key, String(item));
    } else if (value !== undefined) {
      upstreamUrl.searchParams.set(key, String(value));
    }
  }

  const headers = new Headers();
  if (req.headers["content-type"]) {
    headers.set("content-type", req.headers["content-type"]);
  }
  if (req.headers["accept"]) {
    headers.set("accept", req.headers["accept"]);
  }
  const incomingRequestId = req.headers["x-request-id"];
  if (typeof incomingRequestId === "string" && SAFE_REQUEST_ID.test(incomingRequestId.trim())) {
    headers.set("x-request-id", incomingRequestId.trim());
  }
  headers.set("x-api-key", apiKey);
  headers.set("x-forwarded-for", getClientIp(req));

  const hasBody = method !== "GET" && method !== "HEAD";

  try {
    const upstreamResponse = await fetch(upstreamUrl.toString(), {
      method,
      headers,
      body: hasBody ? req : undefined,
      ...(hasBody ? { duplex: "half" } : {}),
    });

    res.statusCode = upstreamResponse.status;
    for (const headerName of FORWARDED_RESPONSE_HEADERS) {
      const val = upstreamResponse.headers.get(headerName);
      if (val) res.setHeader(headerName, val);
    }
    if (typeof res.flushHeaders === "function") res.flushHeaders();

    if (!upstreamResponse.body) {
      res.end();
      return;
    }

    const reader = upstreamResponse.body.getReader();
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      res.write(Buffer.from(value));
    }
    res.end();
  } catch (err) {
    if (res.headersSent) {
      res.end();
      return;
    }
    sendJson(res, 502, {
      detail: `Upstream FastAPI request failed: ${err instanceof Error ? err.message : "unknown error"}`,
    });
  }
}

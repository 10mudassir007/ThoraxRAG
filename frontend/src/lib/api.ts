/** Fetch wrapper for the ThoraxRAG API: typed errors, rate-limit metadata, SSE. */

import type {
  ConfidenceJob,
  RagResponse,
  SearchResponse,
  StatusResponse,
  StreamEvent,
  StudiesResponse,
  StudyInfo,
} from "./types";
import {
  STATIC_STATUS,
  STATIC_STUDIES,
  staticAsk,
  staticImageSearch,
  staticStudy,
  staticStudySearch,
} from "./staticData";

/* ---------- Demo mode: bundled static data when the API is unavailable ---------- */

let demoMode = false;
const demoListeners = new Set<(on: boolean) => void>();

export function isDemoMode(): boolean {
  return demoMode;
}

export function subscribeDemoMode(listener: (on: boolean) => void): () => void {
  demoListeners.add(listener);
  return () => demoListeners.delete(listener);
}

function enterDemoMode(): void {
  if (demoMode) return;
  demoMode = true;
  for (const listener of demoListeners) listener(true);
}

function isUnavailable(error: unknown, notFoundCounts = false): boolean {
  if (!(error instanceof ApiError)) return false;
  return error.status === 0 || error.status >= 500 || (notFoundCounts && error.status === 404);
}

/** Run the live request; on API unavailability fall back to bundled demo data. */
async function withStatic<T>(
  run: () => Promise<T>,
  fallback: () => T,
  options?: { notFoundCounts?: boolean },
): Promise<T> {
  try {
    return await run();
  } catch (error) {
    const notFoundCounts = options?.notFoundCounts || demoMode;
    if (!isUnavailable(error, notFoundCounts)) throw error;
    enterDemoMode();
    return fallback();
  }
}

export interface RateLimitInfo {
  limit: number | null;
  remaining: number | null;
  reset: number | null;
}

export interface RequestMeta {
  requestId: string | null;
  rateLimit: RateLimitInfo | null;
  at: number;
}

const metaListeners = new Set<(meta: RequestMeta) => void>();
let lastMeta: RequestMeta = { requestId: null, rateLimit: null, at: 0 };

export function getRequestMeta(): RequestMeta {
  return lastMeta;
}

export function subscribeRequestMeta(listener: (meta: RequestMeta) => void): () => void {
  metaListeners.add(listener);
  return () => metaListeners.delete(listener);
}

function toInt(value: string | null): number | null {
  if (value === null) return null;
  const parsed = Number.parseInt(value, 10);
  return Number.isFinite(parsed) ? parsed : null;
}

function readRateLimit(headers: Headers): RateLimitInfo | null {
  const limit = toInt(headers.get("x-ratelimit-limit"));
  const remaining = toInt(headers.get("x-ratelimit-remaining"));
  const reset = toInt(headers.get("x-ratelimit-reset"));
  if (limit === null && remaining === null && reset === null) return null;
  return { limit, remaining, reset };
}

function noteMeta(response: Response): void {
  const requestId = response.headers.get("x-request-id");
  const rateLimit = readRateLimit(response.headers);
  lastMeta = {
    requestId: requestId ?? lastMeta.requestId,
    rateLimit: rateLimit ?? lastMeta.rateLimit,
    at: Date.now(),
  };
  for (const listener of metaListeners) listener(lastMeta);
}

export class ApiError extends Error {
  readonly status: number;
  readonly detail: string;
  readonly retryAfter: string | null;
  readonly requestId: string | null;
  readonly rateLimit: RateLimitInfo | null;

  constructor(
    message: string,
    options: {
      status: number;
      detail: string;
      retryAfter?: string | null;
      requestId?: string | null;
      rateLimit?: RateLimitInfo | null;
    },
  ) {
    super(message);
    this.name = "ApiError";
    this.status = options.status;
    this.detail = options.detail;
    this.retryAfter = options.retryAfter ?? null;
    this.requestId = options.requestId ?? null;
    this.rateLimit = options.rateLimit ?? null;
  }
}

export function errorMessage(error: unknown): string {
  if (error instanceof ApiError) {
    if (error.status === 429) {
      const wait = retryAfterText(error.retryAfter);
      return `Too many requests right now. ${error.detail}${wait ? ` ${wait}` : ""}`;
    }
    if (error.status === 401 || error.status === 403) {
      return `Not authorised. ${error.detail}`;
    }
    return error.message;
  }
  if (error instanceof Error) return error.message;
  return String(error);
}

function retryAfterText(value: string | null): string {
  if (!value) return "";
  const seconds = Number(value);
  if (Number.isFinite(seconds) && seconds > 0) {
    if (seconds >= 3600) return `Try again in about ${Math.ceil(seconds / 3600)} h.`;
    if (seconds >= 60) return `Try again in about ${Math.ceil(seconds / 60)} min.`;
    return `Try again in ${Math.ceil(seconds)} s.`;
  }
  return `Retry-After: ${value}.`;
}

async function toApiError(response: Response): Promise<ApiError> {
  let body: unknown = null;
  let text = "";
  try {
    text = await response.text();
    body = text ? JSON.parse(text) : null;
  } catch {
    body = null;
  }
  let detail = response.statusText || "Something went wrong. Please try again.";
  if (body && typeof body === "object" && "detail" in body) {
    const raw = (body as { detail: unknown }).detail;
    detail = typeof raw === "string" ? raw : JSON.stringify(raw);
  } else if (text && !body) {
    detail = text.slice(0, 240);
  }
  return new ApiError(detail, {
    status: response.status,
    detail,
    retryAfter: response.headers.get("retry-after"),
    requestId: response.headers.get("x-request-id"),
    rateLimit: readRateLimit(response.headers),
  });
}

async function parseJson<T>(response: Response): Promise<T> {
  const text = await response.text();
  if (!text) return null as T;
  try {
    return JSON.parse(text) as T;
  } catch {
    throw new ApiError("The service returned a response that could not be read.", {
      status: response.status,
      detail: "invalid JSON",
    });
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, init);
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error;
    throw new ApiError("Could not reach the service. Check your connection and try again.", {
      status: 0,
      detail: "network error",
    });
  }
  noteMeta(response);
  if (!response.ok) throw await toApiError(response);
  return parseJson<T>(response);
}

/* ---------- Endpoints ---------- */

export function getStatus(signal?: AbortSignal): Promise<StatusResponse> {
  return withStatic(
    () => request<StatusResponse>("/api/status", { signal, cache: "no-store" }),
    () => STATIC_STATUS,
    { notFoundCounts: true },
  );
}

export function getStudies(signal?: AbortSignal): Promise<StudiesResponse> {
  return withStatic(
    () => request<StudiesResponse>("/api/studies", { signal }),
    () => STATIC_STUDIES,
    { notFoundCounts: true },
  );
}

export function getStudy(studyId: string, signal?: AbortSignal): Promise<{ mode: "study"; query: StudyInfo }> {
  return withStatic(
    () => request<{ mode: "study"; query: StudyInfo }>(`/api/studies/${encodeURIComponent(studyId)}`, { signal }),
    () => ({ mode: "study", query: staticStudy(studyId) }),
  );
}

export function searchStudy(studyId: string, k: number): Promise<SearchResponse> {
  return withStatic(
    () =>
      request<SearchResponse>("/api/search/study", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ study_id: studyId, k }),
      }),
    () => staticStudySearch(studyId, k),
  );
}

export function searchImages(files: File[], k: number): Promise<SearchResponse> {
  const form = new FormData();
  for (const file of files) form.append("files", file);
  form.append("k", String(k));
  return withStatic(
    () => request<SearchResponse>("/api/search/images", { method: "POST", body: form }),
    () => staticImageSearch(files, k),
  );
}

export function askQuestion(form: FormData): Promise<RagResponse> {
  return withStatic(
    () => request<RagResponse>("/api/ask", { method: "POST", body: form }),
    () => staticAsk(String(form.get("question") ?? ""), String(form.get("study_id") ?? "") || null),
  );
}

export function getConfidence(jobId: string, signal?: AbortSignal): Promise<ConfidenceJob> {
  return request<ConfidenceJob>(`/api/ask/confidence/${encodeURIComponent(jobId)}`, { signal });
}

export interface StreamHandlers {
  onSections?: (event: Extract<StreamEvent, { type: "sections" }>) => void;
  onStart?: (event: Extract<StreamEvent, { type: "start" }>) => void;
  onToken?: (event: Extract<StreamEvent, { type: "token" }>) => void;
}

/**
 * Consume `POST /api/ask/stream` (Server-Sent Events over fetch).
 * HTTP errors are thrown as ApiError; a dropped stream or a missing `final`
 * event throws a plain Error so the caller can fall back to `POST /api/ask`.
 * When the API is unavailable, the bundled static demo answer is streamed
 * through the same handlers instead.
 */
export async function streamAsk(form: FormData, handlers: StreamHandlers): Promise<RagResponse> {
  try {
    return await streamAskLive(form, handlers);
  } catch (error) {
    if (!isUnavailable(error, demoMode)) throw error;
    enterDemoMode();
    return emitStaticStream(form, handlers);
  }
}

function emitStaticStream(form: FormData, handlers: StreamHandlers): RagResponse {
  const result = staticAsk(
    String(form.get("question") ?? ""),
    String(form.get("study_id") ?? "") || null,
  );
  handlers.onSections?.({
    type: "sections",
    sections: result.sections,
    stats: result.stats,
    query: result.query,
    corpus: result.corpus,
    request_id: result.request_id,
  });
  handlers.onStart?.({
    type: "start",
    generator: result.generator ?? "static demo snapshot",
    fallback_from: null,
  });
  const answer = result.answer ?? "";
  let chunk = "";
  for (const token of answer.split(/(\s+)/)) {
    chunk += token;
    if (chunk.length >= 24) {
      handlers.onToken?.({ type: "token", text: chunk });
      chunk = "";
    }
  }
  if (chunk) handlers.onToken?.({ type: "token", text: chunk });
  return result;
}

async function streamAskLive(form: FormData, handlers: StreamHandlers): Promise<RagResponse> {
  let response: Response;
  try {
    response = await fetch("/api/ask/stream", {
      method: "POST",
      body: form,
      headers: { Accept: "text/event-stream" },
    });
  } catch {
    throw new ApiError("Could not reach the service. Check your connection and try again.", {
      status: 0,
      detail: "network error",
    });
  }
  noteMeta(response);
  if (!response.ok || !response.body) throw await toApiError(response);

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finalResult: RagResponse | null = null;

  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let boundary = buffer.indexOf("\n\n");
      while (boundary >= 0) {
        const block = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 2);
        for (const rawLine of block.split(/\r?\n/)) {
          const line = rawLine.trimStart();
          if (!line.startsWith("data:")) continue;
          const payload = line.slice(5).trim();
          if (!payload) continue;
          let event: StreamEvent;
          try {
            event = JSON.parse(payload) as StreamEvent;
          } catch {
            continue;
          }
          switch (event.type) {
            case "sections":
              handlers.onSections?.(event);
              break;
            case "start":
              handlers.onStart?.(event);
              break;
            case "token":
              handlers.onToken?.(event);
              break;
            case "final":
              finalResult = event.result;
              break;
            case "error":
              // Mid-stream failure after HTTP 200: thrown as a plain Error so
              // the caller falls back to POST /api/ask. Authoritative HTTP
              // errors (401/404/429) are raised as ApiError above and are not
              // retried.
              throw new Error(event.message || "The answer stream failed.");
          }
        }
        boundary = buffer.indexOf("\n\n");
      }
    }
  } catch (error) {
    if (error instanceof ApiError) throw error;
    if (error instanceof Error && error.message) throw error;
    throw new Error("The answer stream was interrupted.");
  }

  if (!finalResult) throw new Error("The answer stream ended without a final answer.");
  return finalResult;
}

/** Display formatting shared by the workbench components. */

export function prettyLabel(label: string): string {
  const words = String(label ?? "").replaceAll("_", " ").trim();
  if (!words) return "";
  return words.charAt(0).toUpperCase() + words.slice(1);
}

export function fmtScore(value: number | null | undefined, digits = 4): string {
  const n = Number(value);
  return Number.isFinite(n) ? n.toFixed(digits) : "—";
}

export function fmtPct(value: number | null | undefined, digits = 1): string {
  const n = Number(value);
  return Number.isFinite(n) ? `${(n * 100).toFixed(digits)}%` : "—";
}

export function fmtInt(value: number | null | undefined): string {
  const n = Number(value);
  return Number.isFinite(n) ? n.toLocaleString("en-US") : "—";
}

export function clampK(value: string | number): number {
  const n = typeof value === "number" ? Math.trunc(value) : Number.parseInt(value, 10);
  if (!Number.isFinite(n)) return 10;
  return Math.min(50, Math.max(1, n));
}

export function clamp01(value: number | null | undefined): number {
  const n = Number(value);
  if (!Number.isFinite(n)) return 0;
  return Math.min(1, Math.max(0, n));
}

export function providerName(provider: string | null | undefined): string {
  const names: Record<string, string> = { gemini: "Gemini", groq: "Groq" };
  if (!provider) return "the generator";
  return names[provider] ?? provider;
}

const CITATION_GROUP = /\[((?:CXR\d+)(?:\s*[,;]\s*CXR\d+)*)\]/g;

export interface AnswerSegment {
  kind: "text" | "citation";
  text: string;
  ids?: string[];
}

/** Split an answer into plain text and `[CXR####]` citation groups. */
export function splitCitations(answer: string): AnswerSegment[] {
  const segments: AnswerSegment[] = [];
  let cursor = 0;
  for (const match of answer.matchAll(CITATION_GROUP)) {
    const index = match.index ?? 0;
    if (index > cursor) segments.push({ kind: "text", text: answer.slice(cursor, index) });
    const ids = match[1].split(/\s*[,;]\s*/).filter(Boolean);
    segments.push({ kind: "citation", text: match[0], ids });
    cursor = index + match[0].length;
  }
  if (cursor < answer.length) segments.push({ kind: "text", text: answer.slice(cursor) });
  return segments;
}

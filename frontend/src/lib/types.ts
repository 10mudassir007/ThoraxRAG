/** Shared API contract for the ThoraxRAG FastAPI service (`app/main.py`). */

export type Mode = "study" | "upload" | "ask";

export interface StudyImage {
  image_id: string;
  view: string;
  url: string;
}

export interface StudyInfo {
  study_id: string;
  fold: number | null;
  labels: string[];
  findings: string;
  impression: string;
  images: StudyImage[];
}

export interface StudyListItem {
  study_id: string;
  n_images: number;
  labels: string[];
  views: string[];
}

export interface StudiesResponse {
  count: number;
  studies_total: number;
  studies_without_images: number;
  studies: StudyListItem[];
}

export interface LabelShareStats {
  share: number;
  chance: number;
  n_labels: number;
  n_queries: number;
  method: string;
  metric: string;
  source: string;
}

export interface LlmStatus {
  configured: boolean;
  primary: string | null;
  gemini: boolean;
  groq: boolean;
  gemini_model: string | null;
  groq_model: string | null;
}

export interface RerankStatus {
  provider: string;
  mode: string;
  candidates: number;
  local_model: string;
  cohere_model: string | null;
}

export interface RagStatusInfo {
  enabled: boolean;
  llm: LlmStatus;
  rerank: RerankStatus;
  weak_text_threshold: number;
  confidence_mode: string;
  confidence_async: boolean;
  confidence_jobs: Record<string, unknown>;
  endpoint: string;
}

export interface StatusResponse {
  status: string;
  request_id: string;
  qdrant_target: string | null;
  qdrant_target_kind: string | null;
  index_version: string;
  bundle_index_version: string;
  collection: string;
  dim: number | null;
  distance: string;
  points: number;
  studies_in_dropdown: number;
  studies_total: number;
  studies_without_images: number;
  encoder_loaded: boolean;
  sklearn_version: string;
  created_at: string | null;
  label_share: LabelShareStats | null;
  rag: RagStatusInfo;
}

export interface SearchResultCard {
  study_id: string;
  score: number;
  labels: string[];
  shared_labels: string[];
  fold: number | null;
  findings: string;
  impression: string;
  images: StudyImage[];
}

export interface StudySearchResponse {
  mode: "study";
  query: StudyInfo;
  k: number;
  results: SearchResultCard[];
}

export interface UploadQueryInfo {
  n_images: number;
  filenames: string[];
  labels: null;
  note: string;
}

export interface ImageSearchResponse {
  mode: "upload";
  query: UploadQueryInfo;
  k: number;
  results: SearchResultCard[];
}

export type SearchResponse = StudySearchResponse | ImageSearchResponse;

/* ---------- Grounded QA (RAG) ---------- */

export interface LabelStatRow {
  label: string;
  count: number;
  fraction: number;
  base_count: number;
  base_rate: number;
}

export interface SectionStats {
  section: string;
  n_cases: number;
  labels: LabelStatRow[];
}

export interface RagCase {
  study_id: string;
  score: number;
  rerank_score?: number | null;
  section: string;
  labels: string[];
  fold: number | null;
  findings: string;
  impression: string;
  images: StudyImage[];
}

export interface RagSection {
  section: "image" | "text";
  title: string;
  n_cases: number;
  cases: RagCase[];
  stats: SectionStats;
}

export type RagStatus = "answered" | "refused" | "retrieval_only";

export interface RagConfidence {
  score: number | null;
  method?: string;
  components?: Record<string, number>;
  status?: "pending" | "error" | "done";
  job_id?: string;
  heuristic?: number;
  fallback_reason?: string;
}

export interface VerificationInfo {
  status?: string;
  citations?: string[];
  citation_validity?: number;
  total_citations?: number;
  valid_citations?: number;
  total_sentences?: number;
  dropped_sentences?: number;
  unsupported_sentence_rate?: number;
  uncited_claims?: number;
  numeric_claims?: number;
  numeric_ok?: number;
  issues?: string[];
}

export interface RagQueryInfo {
  study_id: string | null;
  n_images: number;
  arms: string[];
}

export interface RagCorpusInfo {
  n_studies: number;
  studies_total: number;
  studies_without_images: number;
  summary: string;
}

export interface RagResponse {
  question: string;
  status: RagStatus;
  refusal_reason: string | null;
  message: string;
  answer: string | null;
  citations: string[];
  sections: RagSection[];
  stats: SectionStats[];
  verification: VerificationInfo | null;
  generator: string | null;
  llm_fallback_from: string | null;
  confidence: RagConfidence | null;
  query: RagQueryInfo;
  corpus: RagCorpusInfo;
  request_id: string;
}

export interface SectionsEvent {
  type: "sections";
  sections: RagSection[];
  stats: SectionStats[];
  query: RagQueryInfo;
  corpus: RagCorpusInfo;
  request_id?: string;
}

export interface StartEvent {
  type: "start";
  generator: string;
  fallback_from: string | null;
}

export interface TokenEvent {
  type: "token";
  text: string;
}

export interface FinalEvent {
  type: "final";
  result: RagResponse;
}

export interface ErrorEvent {
  type: "error";
  message: string;
}

export type StreamEvent = SectionsEvent | StartEvent | TokenEvent | FinalEvent | ErrorEvent;

export interface ConfidenceJob {
  job_id: string;
  status: "pending" | "done" | "error";
  confidence: RagConfidence | null;
  error: string | null;
}

export interface FieldNeighbor {
  study_id: string;
  score: number;
}

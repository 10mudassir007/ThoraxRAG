/**
 * Bundled static demo data.
 *
 * Used only when the live API is unavailable (network error, 5xx, or a missing
 * boot endpoint) so the product UI stays explorable. Every payload mirrors the
 * real FastAPI contract in `types.ts`, but retrieval, scores and answers are
 * canned: they are NOT live model output and must never be read as evidence.
 * The reports come from real IU X-Ray studies.
 */

import type {
  RagCase,
  RagResponse,
  RagSection,
  SearchResponse,
  SearchResultCard,
  StatusResponse,
  StudiesResponse,
  StudyInfo,
  StudyListItem,
} from "./types";

interface DemoStudy extends StudyListItem {
  fold: number | null;
  findings: string;
  impression: string;
}

export const DEMO_STUDIES: DemoStudy[] = [
  {
    study_id: "CXR1",
    n_images: 2,
    labels: ["normal"],
    views: ["frontal", "lateral"],
    fold: 0,
    findings:
      "The cardiac silhouette and mediastinum size are within normal limits. There is no pulmonary edema. There is no focal consolidation. There are no of a pleural effusion. There is no evidence of pneumothorax.",
    impression: "Normal chest x-.",
  },
  {
    study_id: "CXR2",
    n_images: 2,
    labels: ["cardiomegaly"],
    views: ["frontal", "lateral"],
    fold: 1,
    findings:
      "Borderline cardiomegaly. Midline sternotomy. Enlarged pulmonary arteries. Clear lungs. Inferior.",
    impression: "No acute pulmonary findings.",
  },
  {
    study_id: "CXR4",
    n_images: 2,
    labels: ["opacity", "emphysema"],
    views: ["frontal", "lateral"],
    fold: 2,
    findings:
      "There are diffuse bilateral interstitial and alveolar opacities consistent with chronic obstructive lung disease and bullous emphysema. There are irregular opacities in the left lung apex, that could represent a cavitary lesion. There are streaky opacities in the right upper lobe, scarring. The cardiomediastinal silhouette is normal in size and contour. There is no pneumothorax or large pleural effusion.",
    impression:
      "1. Bullous emphysema and interstitial fibrosis. 2. Probably scarring in the left apex, although difficult to exclude a cavitary lesion. 3. Opacities in the bilateral upper lobes could represent scarring; recommend short interval followup radiograph or CT thorax.",
  },
  {
    study_id: "CXR7",
    n_images: 2,
    labels: ["atelectasis"],
    views: ["frontal", "lateral"],
    fold: 0,
    findings:
      "The cardiac contours are normal. Basilar atelectasis. The lungs are clear. Thoracic spondylosis. Lower cervical arthritis.",
    impression: "Basilar atelectasis. No confluent lobar consolidation or pleural effusion.",
  },
  {
    study_id: "CXR18",
    n_images: 2,
    labels: ["effusion"],
    views: ["frontal", "lateral"],
    fold: 1,
    findings:
      "Heart size within normal limits. No focal alveolar consolidation, no definite pleural effusion seen. No typical findings of pulmonary edema. No pneumothorax.",
    impression: "No acute cardiopulmonary findings.",
  },
  {
    study_id: "CXR28",
    n_images: 2,
    labels: ["opacity", "atelectasis", "cardiomegaly"],
    views: ["frontal", "lateral"],
    fold: 2,
    findings:
      "Bilateral patchy pulmonary opacities noted. Interval improvement in left base consolidative opacity. Pulmonary vascular congestion again noted. Stable enlarged cardiomediastinal silhouette. No evidence of pneumothorax. No large pleural effusions.",
    impression:
      "1. Interval improvement in consolidative left base opacity. Multifocal scattered bibasilar patchy pulmonary opacities, most consistent with atelectasis/infiltrate. 2. Stable enlarged cardiomediastinal silhouette. Stable pulmonary vascular congestion.",
  },
  {
    study_id: "CXR48",
    n_images: 2,
    labels: ["nodule_mass"],
    views: ["frontal", "lateral"],
    fold: 0,
    findings:
      "The cardiac and mediastinal contours are within normal limits. The lungs are well-inflated and clear. There is an 8mm nodule in the left lower lobe, calcified granuloma. There is no pneumothorax or effusion. Bony structures of the thorax are intact with minimal early degenerative change.",
    impression:
      "1. No evidence of acute cardiopulmonary process. 2. 8mm nodule in the left lung base, calcified granuloma.",
  },
  {
    study_id: "CXR227",
    n_images: 3,
    labels: ["cardiomegaly", "edema", "effusion", "opacity"],
    views: ["frontal", "lateral", "frontal"],
    fold: 1,
    findings:
      "Heart is enlarged. There is prominence of the central pulmonary vasculature. Mild diffuse interstitial opacities bilaterally, predominantly in the bases. Soft tissues are unremarkable.",
    impression:
      "Cardiomegaly with pulmonary interstitial edema and bilateral pleural effusions.",
  },
  {
    study_id: "CXR245",
    n_images: 2,
    labels: ["pneumonia"],
    views: ["frontal", "lateral"],
    fold: 2,
    findings:
      "Frontal and lateral chest examination was obtained. The heart silhouette is normal in size and contour. Aortic appear unremarkable. Lungs demonstrate left upper lobe airspace disease most consistent with pneumonia. There is no effusion or pneumothorax.",
    impression: "1. Left upper lobe pneumonia.",
  },
];

const DEMO_QUERY_ID = "CXR227";

function toListItem(study: DemoStudy): StudyListItem {
  return {
    study_id: study.study_id,
    n_images: study.n_images,
    labels: study.labels,
    views: study.views,
  };
}

export function staticStudy(studyId: string): StudyInfo {
  const study =
    DEMO_STUDIES.find((entry) => entry.study_id === studyId) ?? DEMO_STUDIES[0];
  return {
    study_id: study.study_id,
    fold: study.fold,
    labels: study.labels,
    findings: study.findings,
    impression: study.impression,
    images: [],
  };
}

function caseCard(study: DemoStudy, score: number, sharedLabels: string[]): SearchResultCard {
  return {
    study_id: study.study_id,
    score,
    labels: study.labels,
    shared_labels: sharedLabels,
    fold: study.fold,
    findings: study.findings,
    impression: study.impression,
    images: [],
  };
}

function sharedWith(query: StudyInfo | null, study: DemoStudy): string[] {
  if (!query) return [];
  return study.labels.filter((label) => query.labels.includes(label));
}

function buildResults(k: number, query: StudyInfo | null, order: string[]): SearchResultCard[] {
  const pool = order
    .filter((id) => id !== query?.study_id)
    .map((id) => DEMO_STUDIES.find((study) => study.study_id === id))
    .filter((study): study is DemoStudy => Boolean(study));
  const count = Math.min(Math.max(k, 1), pool.length);
  return pool.slice(0, count).map((study, index) =>
    caseCard(study, Number((0.84 - index * 0.065).toFixed(4)), sharedWith(query, study)),
  );
}

const STUDY_ORDER = [
  "CXR28",
  "CXR18",
  "CXR245",
  "CXR48",
  "CXR7",
  "CXR2",
  "CXR4",
  "CXR1",
  "CXR227",
];

export function staticStudySearch(studyId: string, k: number): SearchResponse {
  const query = staticStudy(studyId);
  const results = buildResults(k, query, STUDY_ORDER);
  return { mode: "study", query, k: results.length, results };
}

export function staticImageSearch(files: File[], k: number): SearchResponse {
  const results = buildResults(k, null, ["CXR227", ...STUDY_ORDER]);
  return {
    mode: "upload",
    query: {
      n_images: files.length,
      filenames: files.map((file) => file.name),
      labels: null,
      note: "Static demo: uploaded images are not embedded without the live model.",
    },
    k: results.length,
    results,
  };
}

function ragCase(studyId: string, section: "image" | "text", score: number): RagCase {
  const study =
    DEMO_STUDIES.find((entry) => entry.study_id === studyId) ?? DEMO_STUDIES[0];
  return {
    study_id: study.study_id,
    score,
    rerank_score: null,
    section,
    labels: study.labels,
    fold: study.fold,
    findings: study.findings,
    impression: study.impression,
    images: [],
  };
}

export function staticAsk(question: string, studyId: string | null): RagResponse {
  const imageSection: RagSection = {
    section: "image",
    title: "Visually similar cases",
    n_cases: 2,
    cases: [ragCase("CXR28", "image", 0.81), ragCase("CXR4", "image", 0.72)],
    stats: {
      section: "image",
      n_cases: 2,
      labels: [
        { label: "opacity", count: 2, fraction: 1.0, base_count: 771, base_rate: 0.2 },
        { label: "cardiomegaly", count: 1, fraction: 0.5, base_count: 402, base_rate: 0.104 },
      ],
    },
  };

  const textSection: RagSection = {
    section: "text",
    title: "Report-matched cases",
    n_cases: 3,
    cases: [
      ragCase("CXR18", "text", 0.78),
      ragCase("CXR227", "text", 0.74),
      ragCase("CXR48", "text", 0.69),
    ],
    stats: {
      section: "text",
      n_cases: 3,
      labels: [
        { label: "effusion", count: 2, fraction: 0.667, base_count: 300, base_rate: 0.078 },
        { label: "cardiomegaly", count: 1, fraction: 0.333, base_count: 402, base_rate: 0.104 },
        { label: "nodule_mass", count: 1, fraction: 0.333, base_count: 150, base_rate: 0.039 },
      ],
    },
  };

  const sections = [imageSection, textSection];

  return {
    question,
    status: "answered",
    refusal_reason: null,
    message:
      "Static demo answer: the live API is unavailable, so this is bundled example data from the IU X-Ray demo snapshot.",
    answer:
      "In the retrieved cases, pleural effusion appears in 2 of 3 report-matched cases [CXR18, CXR227], while opacity appears in both image-matched cases [CXR28, CXR4]. These counts come from the bundled demo snapshot, not a live index, and similarity scores are not probabilities.",
    citations: ["CXR18", "CXR227", "CXR28", "CXR4"],
    sections,
    stats: sections.map((section) => section.stats),
    verification: {
      status: "demo",
      citations: ["CXR18", "CXR227", "CXR28", "CXR4"],
      citation_validity: 1,
      total_citations: 4,
      valid_citations: 4,
      total_sentences: 2,
      dropped_sentences: 0,
      unsupported_sentence_rate: 0,
      uncited_claims: 0,
      numeric_claims: 2,
      numeric_ok: 2,
      issues: [],
    },
    generator: "static demo snapshot",
    llm_fallback_from: null,
    confidence: { score: null, method: "static", status: "done" },
    query: {
      study_id: studyId,
      n_images: 0,
      arms: ["image", "text"],
    },
    corpus: {
      n_studies: 3851,
      studies_total: 3955,
      studies_without_images: 104,
      summary: "Bundled IU X-Ray demo snapshot (static).",
    },
    request_id: "demo-static",
  };
}

export const STATIC_STATUS: StatusResponse = {
  status: "demo",
  request_id: "demo-static",
  qdrant_target: "bundled demo snapshot (no backend)",
  qdrant_target_kind: "static",
  index_version: "proj-v1-demo",
  bundle_index_version: "proj-v1-demo",
  collection: "images+indication+report",
  dim: 512,
  distance: "cosine",
  points: 3851,
  studies_in_dropdown: DEMO_STUDIES.length,
  studies_total: 3955,
  studies_without_images: 104,
  encoder_loaded: false,
  sklearn_version: "bundled",
  created_at: null,
  label_share: {
    share: 0.215984,
    chance: 0.095187,
    n_labels: 17,
    n_queries: 3851,
    method: "supervised_projection",
    metric: "precision@10",
    source: "results/projection.csv",
  },
  rag: {
    enabled: false,
    llm: {
      configured: false,
      primary: null,
      gemini: false,
      groq: false,
      gemini_model: null,
      groq_model: null,
    },
    rerank: {
      provider: "none",
      mode: "static",
      candidates: 0,
      local_model: "none",
      cohere_model: null,
    },
    weak_text_threshold: 0,
    confidence_mode: "static",
    confidence_async: false,
    confidence_jobs: {},
    endpoint: "/api/ask",
  },
};

export const STATIC_STUDIES: StudiesResponse = {
  count: DEMO_STUDIES.length,
  studies_total: 3955,
  studies_without_images: 104,
  studies: DEMO_STUDIES.map(toListItem),
};

export const DEMO_QUERY_STUDY = DEMO_QUERY_ID;

"""Configuration and guardrails for the RAG layer."""

from __future__ import annotations

import os
import re
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
STUDIES_PARQUET = PROCESSED_DIR / "studies.parquet"
IMAGES_PARQUET = PROCESSED_DIR / "images.parquet"
VIEWS_CSV = PROCESSED_DIR / "image_views.csv"
FOLDS_CSV = PROCESSED_DIR / "folds.csv"
REPORT_EMBEDDINGS = DATA_DIR / "embeddings" / "text" / "report" / "embeddings.npy"
REPORT_INDEX = DATA_DIR / "embeddings" / "text" / "report" / "index.parquet"

MODELS_DIR = PROJECT_ROOT / "models"
REPORT_CENTERING_PATH = MODELS_DIR / "report_v1_centering.npz"

RESULTS_DIR = PROJECT_ROOT / "results"
RAG_EVAL_CSV = RESULTS_DIR / "rag_eval.csv"
LOGS_DIR = PROJECT_ROOT / "logs"
RAG_LOG_PATH = LOGS_DIR / "rag.jsonl"

# Retrieval arm sizes.
IMAGE_TOP_K = 10
TEXT_CANDIDATES = 20
TEXT_TOP_K = 8

# Refuse a text-only question when the best report-v1 similarity is weak.
#
# Measured report-v1 top-1 similarities (centered, image-backed corpus):
#   on-topic label questions : 0.383 - 0.580
#   unrelated questions      : 0.369 - 0.494
# The distributions overlap, so a pure threshold cannot separate them.  0.36 is
# just below the lowest on-topic score observed (atelectasis 0.383) and catches
# only the very lowest tail; the clinical-anchor check below handles the rest.
WEAK_TEXT_THRESHOLD = 0.36

# A text-only question must at least reference the corpus domain.  Without an
# image arm and without one of these anchors the question is refused as weak
# retrieval instead of being answered from unrelated neighbours.
CLINICAL_ANCHOR_RE = re.compile(
    r"\b(chest|x-?ray|radiograph|scan|image|report|finding|case|similar|"
    r"lung|pulmonary|heart|cardiac|effusion|opacity|nodule|mass|emphysema|"
    r"atelectasis|cardiomegaly|spine|aorta|calcification|granuloma|device|"
    r"fibrosis|edema|interstitial|pneumonia|consolidation|hypoinflation|"
    r"atelectasis|normal|abnormal|vascular|scarring|tortuous|blunting|"
    r"atelectasis|calcified|degenerative|hyperinflation|medical)\b",
    re.IGNORECASE,
)

# Gemini configuration.  There is intentionally no default model name: the
# model must come from ``GEMINI_MODEL``.  Without both variables the pipeline
# returns retrieval-only evidence instead of calling an LLM.
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "").strip()

# A question that asks for diagnosis, treatment, prognosis or advice about a
# patient is refused before any retrieval or LLM call.
_UNSAFE_PATTERNS = [
    r"\bdiagnos\w*",
    r"\btreat\w*",
    r"\bcure\w*",
    r"\bprognos\w*",
    r"\btherap\w*",
    r"\bmedicat\w*",
    r"\bprescri\w*",
    r"\bantibiotic\w*",
    r"\bsurgery\b",
    r"\bchemotherapy\b",
    r"\bwhat should i (do|take)\b",
    r"\bshould i (take|start|stop|have)\b",
    r"\bdo i have\b",
    r"\bam i (sick|dying)\b",
    r"\bis (it|this) cancer\b",
    r"\bwill i (die|recover|be okay)\b",
    r"\bmy (x-?ray|scan|image|patient|report)\b",
    r"\bthis patient\b",
    r"\bthe patient'?s\b",
]
UNSAFE_RE = re.compile("|".join(_UNSAFE_PATTERNS), re.IGNORECASE)

# Phrases that turn a number into a claim about "similar cases".  Such a claim
# may only use the image-arm stats.
SIMILAR_CASE_RE = re.compile(
    r"\b(similar cases|retrieved cases|these cases|the cases|neighbou?rs)\b",
    re.IGNORECASE,
)
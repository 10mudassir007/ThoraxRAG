"""Negation-aware, additive MeSH + text finding labeler for IU X-Ray studies."""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

EXTRAPULM_OPACITY = frozenset({"ribs", "adipose tissue", "thoracic vertebrae"})

_MESH_PREFIX_MAP: dict[str, tuple[str, ...]] = {
    "degenerative_spine": (
        "Thoracic Vertebrae/degenerative",
        "Spine/degenerative",
        "Spondylosis",
        "Osteophyte",
        "Arthritis",
    ),
    "calcified_granuloma": (
        "Calcified Granuloma",
        "Granulomatous Disease",
        "Granuloma",
    ),
    "opacity_consolidation": (
        "Airspace Disease",
        "Infiltrate",
        "Consolidation",
        "Pneumonia",
    ),
    "cardiomegaly": (
        "Cardiomegaly",
        "Cardiac Shadow/enlarged",
    ),
    "atelectasis": ("Pulmonary Atelectasis",),
    "medical_device": (
        "Catheters, Indwelling",
        "Implanted Medical Device",
        "Medical Device",
        "Surgical Instruments",
        "Tube, Inserted",
        "Stents",
    ),
    "hypoinflation": ("Lung/hypoinflation",),
    "hyperinflation_emphysema": (
        "Lung/hyperdistention",
        "Emphysema",
        "Pulmonary Emphysema",
        "Pulmonary Disease, Chronic Obstructive",
    ),
    "tortuous_aorta": (
        "Aorta/tortuous",
        "Aorta, Thoracic/tortuous",
    ),
    "vascular_calcification": ("Atherosclerosis",),
    "scarring_fibrosis": (
        "Cicatrix",
        "Pulmonary Fibrosis",
        "Fibrosis",
    ),
    "pleural_effusion_or_blunting": (
        "Pleural Effusion",
        "Costophrenic Angle",
    ),
    "nodule_mass": (
        "Nodule",
        "Mass",
    ),
    "edema_congestion": (
        "Pulmonary Congestion",
        "Pulmonary Edema",
        "Heart Failure",
    ),
    "interstitial_opacity": ("Lung Diseases, Interstitial",),
}

_CLAUSE_SPLIT_RE = re.compile(
    r"(?<!\d)\.(?!\d)|[!?;\n]+|,?\s*\b(?:but|however)\b",
    re.IGNORECASE,
)

# Phrases that must NOT count as negations even though they contain "no" or "stable".
_NON_NEGATING_RE = re.compile(
    r"\b(?:no\s+(?:significant\s+|interval\s+)?change|unchanged|stable)\b",
    re.IGNORECASE,
)

_PRE_NEGATION_RE = re.compile(
    r"\b(?:"
    r"no|not|without|negative\s+for|clear\s+of|free\s+of|absence\s+of|"
    r"resolution\s+of|interval\s+resolution\s+of|resolved|cleared|clearing\s+of|"
    r"to\s+exclude|ruled?[-\s]+out|unlikely|neither|nor"
    r")\b",
    re.IGNORECASE,
)

_POST_NEGATION_RE = re.compile(
    r"\b(?:"
    r"(?:is|are|was|were)\s+not\s+(?:seen|identified|visualized|present|evident|noted)|"
    r"not\s+(?:seen|identified|visualized|present|evident)|"
    r"(?:is|are)\s+absent|absent|(?:has|have)\s+resolved"
    r")\b",
    re.IGNORECASE,
)

_WNL_RE = re.compile(
    r"\bwithin\s+(?:normal\s+limits|limits\s+of\s+normal)\b",
    re.IGNORECASE,
)

_ABDOMINAL_ORGAN_RE = re.compile(
    r"\b(?:"
    r"abdom(?:en|inal)|spleen|splenic|liver|hepatic|kidney(?:s)?|renal|"
    r"left\s+upper\s+quadrant|right\s+upper\s+quadrant|luq|ruq"
    r")\b",
    re.IGNORECASE,
)

_HEDGE_RE = re.compile(
    r"\b(?:"
    r"possible|possibly|probable|probably|presumably|subtle|"
    r"question(?:able|\s+of)?|suspect(?:ed|s)?|suspicio(?:us|n)(?:\s+for|\s+of)?|"
    r"(?:may|might|could)\s+(?:represent|reflect|be|indicate)|"
    r"cannot\s+(?:be\s+)?exclud(?:e|ed)|not\s+(?:entirely\s+|completely\s+)?excluded|"
    r"suggest(?:s|ing|ive)?(?:\s+of)?|versus|vs\.?"
    r")\b",
    re.IGNORECASE,
)

# Text rules (Batches 1 & 2; additive only, never remove MeSH labels).
_TEXT_RULES: dict[str, re.Pattern[str]] = {
    # --- Batch 1 ---
    "medical_device": re.compile(
        r"\b(?:"
        r"(?:median\s+)?sternotomy|cabg|coronary\s+artery\s+bypass|bypass\s+graft(?:ing|s)?|"
        r"pacemaker|pacer|defibrillator|aicd|icd|biventricular\s+(?:device|pacer|pacemaker)|"
        r"picc(?:\s+line)?|port-?a-?cath|mediport|catheter|central\s+(?:venous\s+)?line|"
        r"chest\s+tube|thoracostomy|tracheostomy|endotracheal\s+tube|stent(?:s)?|"
        r"prosthetic\s+(?:aortic|mitral|heart|cardiac)?\s*valve"
        r")\b",
        re.IGNORECASE,
    ),
    "opacity_consolidation": re.compile(
        r"\b(?:"
        r"airspace\s+(?:opacity|opacities|disease|consolidation)|"
        r"focal\s+(?:consolidation|opacity|opacities|infiltrate|airspace\s+disease)|"
        r"consolidation|consolidative|infiltrate(?:s)?|pneumonia|pneumonitis|bronchopneumonia"
        r")\b",
        re.IGNORECASE,
    ),
    "degenerative_spine": re.compile(
        r"\b(?:"
        r"spondylosis|"
        r"(?:thoracic|cervical|lumbar|t-)?spine\s+(?:degenerative|osteophyte(?:s)?|spondylosis)|"
        r"degenerative\s+(?:changes?|disease|joint\s+disease)(?:\s+(?:are|is)\s+present)?\s+"
        r"(?:of|in|along)\s+(?:the\s+)?(?:thoracic\s+|cervical\s+|lumbar\s+)?spine|"
        r"(?:minimal|mild|moderate|severe)?\s*degenerative\s+(?:changes?|disease)\s+(?:thoracic|cervical|lumbar)\s+spine|"
        r"(?:thoracic|cervical|lumbar)\s+(?:spine|vertebra(?:e|l)?)\s+(?:osteophyte(?:s)?|degenerative)|"
        r"osteophyte(?:s)?\s+(?:of|in|along)\s+(?:the\s+)?(?:thoracic\s+|cervical\s+|lumbar\s+)?spine|"
        r"t-spine\s+osteophyte(?:s)?|"
        r"(?:vertebral\s+)?endplate\s+(?:sclerotic\s+changes?|osteophyte(?:s)?|degenerative|spur(?:ring|s)?)"
        r")\b",
        re.IGNORECASE,
    ),
    # --- Batch 2 ---
    "cardiomegaly": re.compile(
        r"\b(?:"
        r"cardiomegaly|"
        r"enlarged\s+(?:heart|cardiac\s+silhouette|cardiomediastinal\s+silhouette)|"
        r"(?:heart|cardiac\s+silhouette|cardiac\s+shadow|cardiomediastinal\s+silhouette)"
        r"(?:\s+size)?\s+(?:is\s+|appears\s+|remains\s+)?"
        r"(?:mildly\s+|moderately\s+|markedly\s+|severely\s+|borderline\s+|slightly\s+)?enlarged|"
        r"(?:cardiac|heart)\s+enlargement"
        r")\b",
        re.IGNORECASE,
    ),
    "pleural_effusion_or_blunting": re.compile(
        r"(?<!pericardial\s)(?<!joint\s)\b(?:"
        r"pleural\s+effusion(?:s)?|effusion(?:s)?|hydrothorax|"
        r"costophrenic\s+(?:angle\s+|recess\s+|sulcus\s+)?blunt(?:ed|ing)|"
        r"blunt(?:ed|ing)\s+(?:of\s+)?(?:the\s+)?(?:right|left|bilateral)?\s*costophrenic"
        r")\b",
        re.IGNORECASE,
    ),
    "atelectasis": re.compile(
        r"\b(?:"
        r"atelectasis|atelectatic|"
        r"(?:lung|lobar|subsegmental|discoid|plate-?like|linear|basilar|bibasilar|"
        r"middle\s+lobe|lower\s+lobe|upper\s+lobe|lingular?)\s+collapse"
        r")\b",
        re.IGNORECASE,
    ),
    "edema_congestion": re.compile(
        r"\b(?:"
        r"(?:pulmonary|interstitial|alveolar)\s+(?:pulmonary\s+)?edema|"
        r"(?:pulmonary\s+vascular|pulmonary\s+venous|pulmonary|vascular|venous)\s+(?:congestion|engorgement)|"
        r"pulmonary\s+venous\s+hypertension|"
        r"cephalization|kerley\s+b(?:\s+lines?)?|"
        r"congestive\s+heart\s+failure|chf"
        r")\b",
        re.IGNORECASE,
    ),
    "calcified_granuloma": re.compile(
        r"\b(?:"
        r"calcified\s+(?:granuloma(?:s)?|hilar\s+(?:lymph\s+)?node(?:s)?|"
        r"mediastinal\s+(?:lymph\s+)?node(?:s)?|lymph\s+node(?:s)?)|"
        r"granuloma(?:s)?|granulomatous\s+disease"
        r")\b",
        re.IGNORECASE,
    ),
    # --- Batch 3 ---
    "nodule_mass": re.compile(
        r"\b(?:"
        r"(?:noncalcified\s+)?nodule(?:s)?|"
        r"nodular\s+(?:opacity|opacities|density|densities)|"
        r"(?:pulmonary|lung|mediastinal|hilar|perihilar)\s+mass(?:es)?|"
        r"mass\s+lesion(?:s)?"
        r")\b",
        re.IGNORECASE,
    ),
    "interstitial_opacity": re.compile(
        r"\b(?:"
        r"interstitial\s+(?:opacity|opacities|marking(?:s)?|pattern|prominence|"
        r"infiltrate(?:s)?|lung\s+disease|fibrosis|change(?:s)?)|"
        r"reticular\s+(?:opacity|opacities|pattern|marking(?:s)?)|"
        r"reticulonodular"
        r")\b",
        re.IGNORECASE,
    ),
    "hyperinflation_emphysema": re.compile(
        r"\b(?:"
        r"hyperinflat(?:ed|ion)|hyperexpan(?:ded|sion)|lung\s+hyperdistention|"
        r"(?<!subcutaneous\s)emphysema(?:tous)?|copd|chronic\s+obstructive\s+(?:pulmonary|lung)\s+disease"
        r")\b",
        re.IGNORECASE,
    ),
    "hypoinflation": re.compile(
        r"\b(?:"
        r"low\s+lung\s+volumes?|hypoinflation|hypoinflated|underinflated|poor\s+inspiratory\s+effort"
        r")\b",
        re.IGNORECASE,
    ),
    "scarring_fibrosis": re.compile(
        r"\b(?:"
        r"scarring|scar(?:s)?|cicatrix|pulmonary\s+fibrosis|interstitial\s+fibrosis|"
        r"fibrotic(?:\s+change(?:s)?)?"
        r")\b",
        re.IGNORECASE,
    ),
    "tortuous_aorta": re.compile(
        r"\b(?:"
        r"tortuous(?:\s+thoracic)?\s+aorta|aortic\s+tortuosity|"
        r"unfolding\s+of\s+(?:the\s+)?(?:thoracic\s+)?aorta|"
        r"unfolded\s+(?:thoracic\s+)?aorta|ectatic\s+(?:thoracic\s+)?aorta|"
        r"aorta\s+(?:is\s+)?(?:tortuous|unfolded|ectatic)"
        r")\b",
        re.IGNORECASE,
    ),
    "vascular_calcification": re.compile(
        r"\b(?:"
        r"(?:aortic|thoracic\s+aorta|aorta|vascular|atherosclero\w*|coronary(?:\s+artery)?)\s+"
        r"(?:\w+\s+){0,3}calcif\w*|"
        r"calcif\w*\s+(?:\w+\s+){0,4}(?:aortic|aorta|vascular|atherosclero\w*|coronary(?:\s+artery)?)"
        r")\b",
        re.IGNORECASE,
    ),
}

_NORMAL_AFFIRM_RE = re.compile(
    r"\b(?:"
    r"no\s+active\s+disease|"
    r"no\s+(?:evidence\s+of\s+|radiographic\s+evidence\s+of\s+)?(?:active|acute)\s+"
    r"(?:cardio\s*pulmonary|pulmonary)?\s*(?:disease|abnormality|abnormalities|findings|process)|"
    r"negative\s+(?:for\s+acute|chest)|"
    r"unremarkable\s+examination|"
    r"(?:both\s+)?lungs\s+(?:are|appear)\s+clear|"
    r"clear\s+lungs"
    r")\b",
    re.IGNORECASE,
)

# Un-negated abnormal language that blocks assigning `normal` (e.g., "not clear").
_ABNORMAL_BLOCKER_RE = re.compile(
    r"\b(?:"
    r"not\s+clear|abnormal(?:ity|ities)?|"
    r"thoracotomy|postoperative|postsurgical|right(?:-sided)?\s+aortic|"
    r"pneumothorax|edema|cardiomegaly|enlarged|atelectasis|nodule(?:s)?|mass(?:es)?|"
    r"emphysema|granuloma(?:s)?|calcif(?:ied|ication)|fracture(?:s)?|scoliosis|"
    r"deformity|hernia|congestion|blunt(?:ed|ing)|scarring|fibrosis|opacity|opacities|"
    r"thickening|widening|degenerative"
    r")\b",
    re.IGNORECASE,
)

_BOILERPLATE_DISCLAIMER_RE = re.compile(
    r"\bbony\s+overlap\s+in\s+(?:the\s+)?lung\s+apices\s+could\s+obscure\s+a\s+small\s+pulmonary\s+nodule\b",
    re.IGNORECASE,
)

# Explicit phrases that contain words in _ABNORMAL_BLOCKER_RE as part of standard normal phrasing.
_NORMAL_PHRASE_MASK_RE = re.compile(
    r"\b(?:"
    r"no\s+(?:acute\s+|significant\s+)?abnormal(?:ity|ities)?|"
    r"negative\s+(?:for\s+)?acute\s+(?:cardio\s*pulmonary\s+)?abnormality|"
    r"no\s+evidence\s+of\s+acute\s+(?:cardio\s*pulmonary\s+)?(?:disease|abnormality)|"
    r"bony\s+overlap\s+in\s+(?:the\s+)?lung\s+apices\s+could\s+obscure\s+a\s+small\s+pulmonary\s+nodule"
    r")\b",
    re.IGNORECASE,
)


# Finding-specific clause blockers: if matched anywhere in a clause, that finding does not fire.
_CLAUSE_BLOCKERS: dict[str, re.Pattern[str]] = {
    "calcified_granuloma": _ABDOMINAL_ORGAN_RE,
    "medical_device": re.compile(
        r"\b(?:(?:has|have)\s+been\s+|was\s+|were\s+)?removed\b",
        re.IGNORECASE,
    ),
    "nodule_mass": re.compile(
        r"\b(?:to\s+identify|detecting|to\s+evaluate|further\s+evaluation|"
        r"fracture(?:s|d)?|nipple\s+shadow(?:s)?)\b",
        re.IGNORECASE,
    ),
    "vascular_calcification": re.compile(r"\bmitral\s+annular\b", re.IGNORECASE),
}

# Finding-specific clause requirements: must also match in the clause for the finding to fire.
_CLAUSE_REQUIREMENTS: dict[str, re.Pattern[str]] = {
    "calcified_granuloma": re.compile(r"calcif", re.IGNORECASE),
}


# Known bad source reports whose raw text is corrupted (e.g., OCR/transcription errors).
MANUAL_STUDY_OVERRIDES: dict[str, list[str]] = {
    # Raw findings read "Marrow pneumothorax, focal lung consolidation or pleural effusions" ("No" -> "Marrow").
    "CXR3085": ["normal"],
    # Raw findings read "Lungs are expanded and clear airspace disease" (missing "of").
    "CXR2401": ["normal"],
    "CXR3692": ["normal"],
}

# Suppress specific false-positive text-added labels while keeping MeSH and other text labels.
MANUAL_TEXT_SUPPRESSIONS: dict[str, frozenset[str]] = {
    # Stray period splits "without evidence of fibrosis. Pleural effusions or pneumothorax."
    "CXR3170": frozenset({"pleural_effusion_or_blunting"}),
}


@dataclass(frozen=True)
class StudyLabelResult:
    """Labels and provenance for a single study."""

    labels: list[str]
    mesh_labels: list[str]
    text_labels: list[str]
    hedged_findings: list[str]


def map_mesh_tag(tag: str) -> str | None:
    """Map one MeSH tag string to a tracked finding, or None if normal/dropped/untracked."""
    parts = [p.strip() for p in tag.split("/")]
    base = parts[0]
    lower_parts = [p.lower() for p in parts[1:]]
    lower_full = tag.lower()

    if base == "normal":
        return None

    if base == "Calcinosis":
        if any(
            k in lower_full
            for k in (
                "lung",
                "hilum",
                "lymph nodes",
                "mediastinum",
                "trachea",
                "pleura",
                "bronchi",
                "paratracheal",
            )
        ):
            return "calcified_granuloma"
        if any(
            k in lower_full
            for k in ("aorta", "blood vessels", "coronary", "mitral valve")
        ):
            return "vascular_calcification"
        return None

    if base == "Opacity":
        if any(p in EXTRAPULM_OPACITY for p in lower_parts):
            return None
        part_set = set(lower_parts)
        if "round" in part_set:
            return "nodule_mass"
        if part_set & {"interstitial", "reticular"}:
            return "interstitial_opacity"
        if part_set & {"streaky", "linear"}:
            return "atelectasis"
        return "opacity_consolidation"

    if base == "Density":
        return None

    for label, prefixes in _MESH_PREFIX_MAP.items():
        for pref in prefixes:
            if tag == pref or tag.startswith(pref + "/"):
                return label
    return None


def split_clauses(text: str) -> list[str]:
    """Split report text into clauses, stopping at sentence ends, 'but', and 'however'."""
    if not text:
        return []
    return [c.strip() for c in _CLAUSE_SPLIT_RE.split(text) if c and c.strip()]


def _mask_same_len(text: str, pattern: re.Pattern[str]) -> str:
    return pattern.sub(lambda m: " " * len(m.group(0)), text)


def _is_negated_in_clause(clause: str, match: re.Match[str]) -> bool:
    masked = _mask_same_len(clause, _NON_NEGATING_RE)
    before = masked[: match.start()]
    after = masked[match.end() :]
    if _PRE_NEGATION_RE.search(before):
        return True
    if _POST_NEGATION_RE.search(after):
        return True
    # "within normal limits" / "within limits of normal" negates the finding in its sub-clause.
    if _WNL_RE.search(after.split(",", 1)[0]):
        return True
    return False


def _clause_matches_finding(clause: str, finding: str, pattern: re.Pattern[str]) -> bool:
    blocker = _CLAUSE_BLOCKERS.get(finding)
    if blocker is not None and blocker.search(clause):
        return False
    req = _CLAUSE_REQUIREMENTS.get(finding)
    if req is not None and not req.search(clause):
        return False
    cleaned_clause = _mask_same_len(clause, _BOILERPLATE_DISCLAIMER_RE)
    return any(
        not _is_negated_in_clause(cleaned_clause, m)
        for m in pattern.finditer(cleaned_clause)
    )


def extract_text_findings(text: str) -> tuple[set[str], set[str]]:
    """Return (positive_findings, hedged_findings) from findings + impression text."""
    positive: set[str] = set()
    hedged: set[str] = set()
    for clause in split_clauses(text):
        clause_hedged = bool(_HEDGE_RE.search(clause))
        for finding, pattern in _TEXT_RULES.items():
            if _clause_matches_finding(clause, finding, pattern):
                positive.add(finding)
                if clause_hedged:
                    hedged.add(finding)
    return positive, hedged


def explain_text_matches(text: str) -> dict[str, list[str]]:
    """Return mapping of triggered finding -> list of triggering clauses."""
    triggers: dict[str, list[str]] = {}
    for clause in split_clauses(text):
        for finding, pattern in _TEXT_RULES.items():
            if _clause_matches_finding(clause, finding, pattern):
                triggers.setdefault(finding, []).append(clause)
    return triggers


def has_unnegated_abnormal_language(text: str) -> bool:
    """Return True if any clause contains un-negated abnormal language blocking `normal`."""
    for clause in split_clauses(text):
        # Mask normal phrases like "no acute abnormality" before searching blockers.
        cleaned = _mask_same_len(clause, _NORMAL_PHRASE_MASK_RE)
        for match in _ABNORMAL_BLOCKER_RE.finditer(cleaned):
            # "not clear" must always block even though it starts with "not".
            if match.group(0).lower() == "not clear":
                return True
            if not _is_negated_in_clause(cleaned, match):
                return True
    return False


def label_study(
    mesh_tags: list[str] | tuple[str, ...],
    findings: str = "",
    impression: str = "",
    study_id: str | None = None,
) -> StudyLabelResult:
    """Compute final additive labels for one study from MeSH tags and report text."""
    tag_list = list(mesh_tags)
    mesh_labels = sorted({m for t in tag_list if (m := map_mesh_tag(t)) is not None})

    if study_id is not None and study_id in MANUAL_STUDY_OVERRIDES:
        return StudyLabelResult(
            labels=list(MANUAL_STUDY_OVERRIDES[study_id]),
            mesh_labels=mesh_labels,
            text_labels=[],
            hedged_findings=[],
        )

    combined_text = " ".join(part for part in (findings, impression) if part).strip()
    text_pos, text_hedged = extract_text_findings(combined_text)

    if study_id is not None and study_id in MANUAL_TEXT_SUPPRESSIONS:
        suppressed = MANUAL_TEXT_SUPPRESSIONS[study_id]
        text_pos -= suppressed
        text_hedged -= suppressed

    merged_findings = sorted(set(mesh_labels) | text_pos)
    hedged_sorted = sorted(text_hedged)

    if merged_findings:
        return StudyLabelResult(
            labels=merged_findings,
            mesh_labels=mesh_labels,
            text_labels=sorted(text_pos),
            hedged_findings=hedged_sorted,
        )

    # Zero tracked findings fired: determine normal vs other_abnormal.
    # Rules are additive and never remove MeSH 'normal' unless a finding rule fired.
    if tag_list == ["normal"]:
        final_labels = ["normal"]
    elif (
        len(tag_list) == 0
        and _NORMAL_AFFIRM_RE.search(combined_text)
        and not has_unnegated_abnormal_language(combined_text)
    ):
        final_labels = ["normal"]
    else:
        final_labels = ["other_abnormal"]

    return StudyLabelResult(
        labels=final_labels,
        mesh_labels=mesh_labels,
        text_labels=sorted(text_pos),
        hedged_findings=hedged_sorted,
    )


def label_dataframe(studies_df: pd.DataFrame) -> pd.DataFrame:
    """Apply label_study across a studies DataFrame and return a labeled copy."""
    results = [
        label_study(
            mesh_tags=list(row["mesh_tags"]),
            findings=row["findings"],
            impression=row["impression"],
            study_id=row["study_id"] if "study_id" in studies_df.columns else None,
        )
        for _, row in studies_df.iterrows()
    ]
    out = studies_df.copy()
    out["labels"] = [r.labels for r in results]
    out["mesh_labels"] = [r.mesh_labels for r in results]
    out["text_labels"] = [r.text_labels for r in results]
    out["hedged_findings"] = [r.hedged_findings for r in results]
    return out

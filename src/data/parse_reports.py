"""Parse IU X-Ray XML reports into persisted study and image Parquet tables."""

from __future__ import annotations

import argparse
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

DEFAULT_REPORTS_DIR = Path("data/NLMCXR_reports/ecgen-radiology")
DEFAULT_IMAGES_DIR = Path("data/NLMCXR_png")
DEFAULT_OUT_DIR = Path("data/processed")

_PLACEHOLDER_RE = re.compile(r"X{4,}")
_WHITESPACE_RE = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.,;:!?])")
_HAS_ALNUM_RE = re.compile(r"[A-Za-z0-9]")

STUDY_SCHEMA = pa.schema(
    [
        ("study_id", pa.string()),
        ("indication", pa.string()),
        ("comparison", pa.string()),
        ("findings", pa.string()),
        ("impression", pa.string()),
        ("mesh_tags", pa.list_(pa.string())),
        ("image_ids", pa.list_(pa.string())),
    ]
)

IMAGE_SCHEMA = pa.schema(
    [
        ("image_id", pa.string()),
        ("study_id", pa.string()),
        ("file_path", pa.string()),
        ("file_exists", pa.bool_()),
    ]
)


@dataclass(frozen=True)
class SanityCounts:
    """Summary counts verifying parsed IU X-Ray study and image tables."""

    studies: int
    images: int
    missing_images_on_disk: int
    studies_without_images: int
    studies_empty_findings: int
    studies_empty_impression: int
    studies_empty_indication: int
    studies_empty_comparison: int
    studies_without_mesh_tags: int


def clean_text(text: str | None) -> str:
    """Remove de-identification XXXX placeholders and collapse extra whitespace."""
    if not text:
        return ""
    cleaned = _PLACEHOLDER_RE.sub("", text)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
    if not _HAS_ALNUM_RE.search(cleaned):
        return ""
    return cleaned


def _xml_sort_key(path: Path) -> tuple[int, int | str]:
    return (0, int(path.stem)) if path.stem.isdigit() else (1, path.stem)


def parse_study_xml(
    xml_path: Path,
    images_dir: Path,
    root_dir: Path | None = None,
) -> tuple[dict, list[dict]]:
    """Parse one IU X-Ray XML report into a study record and its image records."""
    root = ET.parse(xml_path).getroot()  # noqa: S314 - trusted local dataset XML

    uid_el = root.find("uId")
    if uid_el is None or "id" not in uid_el.attrib:
        raise ValueError(f"Missing <uId id='...'> in {xml_path}")
    study_id = uid_el.attrib["id"].strip()

    sections: dict[str, str] = {}
    for el in root.findall(".//AbstractText"):
        label = (el.attrib.get("Label") or "").strip().upper()
        if label:
            sections[label] = clean_text(el.text)

    mesh_tags: list[str] = []
    mesh_el = root.find("MeSH")
    if mesh_el is not None:
        for tag_el in mesh_el.findall("major"):
            tag = _WHITESPACE_RE.sub(" ", (tag_el.text or "")).strip()
            # 'No Indexing' is NLM's sentinel meaning no MeSH terms were assigned.
            if tag and tag.lower() != "no indexing":
                mesh_tags.append(tag)

    image_ids: list[str] = []
    image_rows: list[dict] = []
    for img_el in root.findall("parentImage"):
        image_id = (img_el.attrib.get("id") or "").strip()
        if not image_id:
            continue
        image_ids.append(image_id)
        abs_path = images_dir / f"{image_id}.png"
        if root_dir is not None:
            try:
                rel_path = abs_path.relative_to(root_dir)
            except ValueError:
                rel_path = abs_path
        else:
            rel_path = abs_path
        image_rows.append(
            {
                "image_id": image_id,
                "study_id": study_id,
                "file_path": rel_path.as_posix(),
                "file_exists": abs_path.is_file(),
            }
        )

    study_row = {
        "study_id": study_id,
        "indication": sections.get("INDICATION", ""),
        "comparison": sections.get("COMPARISON", ""),
        "findings": sections.get("FINDINGS", ""),
        "impression": sections.get("IMPRESSION", ""),
        "mesh_tags": mesh_tags,
        "image_ids": image_ids,
    }
    return study_row, image_rows


def build_tables(
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    images_dir: Path = DEFAULT_IMAGES_DIR,
    root_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse all XML reports in reports_dir into (studies_df, images_df)."""
    xml_paths = sorted(reports_dir.glob("*.xml"), key=_xml_sort_key)
    if not xml_paths:
        raise FileNotFoundError(f"No XML files found in {reports_dir}")

    study_rows: list[dict] = []
    image_rows: list[dict] = []
    for xml_path in xml_paths:
        study_row, img_rows = parse_study_xml(xml_path, images_dir, root_dir=root_dir)
        study_rows.append(study_row)
        image_rows.extend(img_rows)

    studies_df = pd.DataFrame(
        study_rows,
        columns=[
            "study_id",
            "indication",
            "comparison",
            "findings",
            "impression",
            "mesh_tags",
            "image_ids",
        ],
    )
    images_df = pd.DataFrame(
        image_rows,
        columns=["image_id", "study_id", "file_path", "file_exists"],
    )
    return studies_df, images_df


def compute_sanity_counts(
    studies_df: pd.DataFrame,
    images_df: pd.DataFrame,
) -> SanityCounts:
    """Compute sanity-check counts over the study and image tables."""
    return SanityCounts(
        studies=len(studies_df),
        images=len(images_df),
        missing_images_on_disk=int((~images_df["file_exists"]).sum()),
        studies_without_images=int((studies_df["image_ids"].str.len() == 0).sum()),
        studies_empty_findings=int((studies_df["findings"] == "").sum()),
        studies_empty_impression=int((studies_df["impression"] == "").sum()),
        studies_empty_indication=int((studies_df["indication"] == "").sum()),
        studies_empty_comparison=int((studies_df["comparison"] == "").sum()),
        studies_without_mesh_tags=int((studies_df["mesh_tags"].str.len() == 0).sum()),
    )


def save_tables(
    studies_df: pd.DataFrame,
    images_df: pd.DataFrame,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> tuple[Path, Path]:
    """Save studies and images tables to Parquet files in out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    studies_path = out_dir / "studies.parquet"
    images_path = out_dir / "images.parquet"

    pq.write_table(pa.Table.from_pandas(studies_df, schema=STUDY_SCHEMA, preserve_index=False), studies_path)
    pq.write_table(pa.Table.from_pandas(images_df, schema=IMAGE_SCHEMA, preserve_index=False), images_path)
    return studies_path, images_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse IU X-Ray XML reports to Parquet tables.")
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--images-dir", type=Path, default=DEFAULT_IMAGES_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    studies_df, images_df = build_tables(
        reports_dir=args.reports_dir,
        images_dir=args.images_dir,
        root_dir=Path.cwd(),
    )
    studies_path, images_path = save_tables(studies_df, images_df, out_dir=args.out_dir)
    counts = compute_sanity_counts(studies_df, images_df)

    print(f"Saved studies table: {studies_path} ({counts.studies} rows)")
    print(f"Saved images table:  {images_path} ({counts.images} rows)")
    print("Sanity counts:")
    print(f"  studies:                   {counts.studies}")
    print(f"  images:                    {counts.images}")
    print(f"  missing_images_on_disk:    {counts.missing_images_on_disk}")
    print(f"  studies_without_images:    {counts.studies_without_images}")
    print(f"  studies_empty_findings:    {counts.studies_empty_findings}")
    print(f"  studies_empty_impression:  {counts.studies_empty_impression}")
    print(f"  studies_empty_indication:  {counts.studies_empty_indication}")
    print(f"  studies_empty_comparison:  {counts.studies_empty_comparison}")
    print(f"  studies_without_mesh_tags: {counts.studies_without_mesh_tags}")


if __name__ == "__main__":
    main()

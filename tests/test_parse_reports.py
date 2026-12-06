"""Unit tests for IU X-Ray XML report parsing and table generation."""

from pathlib import Path

from src.data.parse_reports import build_tables, clean_text, compute_sanity_counts, save_tables


def test_clean_text_removes_placeholders_and_whitespace() -> None:
    assert clean_text("  Normal   chest   x-XXXX. \n") == "Normal chest x-."
    assert clean_text("XXXX PA and   lateral") == "PA and lateral"
    assert clean_text("XXXX-year-old male, XXXX.") == "-year-old male,."
    assert clean_text("XXXX, XXXX.") == ""
    assert clean_text("XXXXXXXX") == ""
    assert clean_text(None) == ""


def test_build_and_save_tables(tmp_path: Path) -> None:
    reports_dir = tmp_path / "reports"
    images_dir = tmp_path / "images"
    out_dir = tmp_path / "processed"
    reports_dir.mkdir()
    images_dir.mkdir()

    (images_dir / "CXR1_IM1.png").write_bytes(b"png")

    (reports_dir / "1.xml").write_text(
        """<?xml version="1.0" encoding="utf-8"?>
<eCitation>
  <uId id="CXR1"/>
  <MedlineCitation>
    <Article>
      <Abstract>
        <AbstractText Label="COMPARISON">None.  </AbstractText>
        <AbstractText Label="INDICATION">XXXX chest pain</AbstractText>
        <AbstractText Label="FINDINGS">There are no XXXX of effusion.</AbstractText>
        <AbstractText Label="IMPRESSION">Normal chest.</AbstractText>
      </Abstract>
    </Article>
  </MedlineCitation>
  <MeSH><major>normal</major></MeSH>
  <parentImage id="CXR1_IM1"/>
  <parentImage id="CXR1_IM2"/>
</eCitation>
""",
        encoding="utf-8",
    )

    (reports_dir / "2.xml").write_text(
        """<?xml version="1.0" encoding="utf-8"?>
<eCitation>
  <uId id="CXR2"/>
  <MedlineCitation>
    <Article>
      <Abstract>
        <AbstractText Label="COMPARISON">XXXX.</AbstractText>
        <AbstractText Label="INDICATION"></AbstractText>
        <AbstractText Label="FINDINGS"></AbstractText>
        <AbstractText Label="IMPRESSION"></AbstractText>
      </Abstract>
    </Article>
  </MedlineCitation>
  <MeSH><major>No Indexing</major></MeSH>
</eCitation>
""",
        encoding="utf-8",
    )

    studies_df, images_df = build_tables(reports_dir=reports_dir, images_dir=images_dir, root_dir=tmp_path)
    assert list(studies_df.columns) == [
        "study_id",
        "indication",
        "comparison",
        "findings",
        "impression",
        "mesh_tags",
        "image_ids",
    ]
    assert list(images_df.columns) == ["image_id", "study_id", "file_path", "file_exists"]

    counts = compute_sanity_counts(studies_df, images_df)
    assert counts.studies == 2
    assert counts.images == 2
    assert counts.missing_images_on_disk == 1
    assert counts.studies_without_images == 1
    assert counts.studies_empty_findings == 1
    assert counts.studies_empty_impression == 1
    assert counts.studies_empty_indication == 1
    assert counts.studies_empty_comparison == 1
    assert counts.studies_without_mesh_tags == 1

    studies_path, images_path = save_tables(studies_df, images_df, out_dir=out_dir)
    assert studies_path.is_file()
    assert images_path.is_file()

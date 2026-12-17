"""Unit tests for Batch 1 of the negation-aware MeSH + text labeler."""

from pathlib import Path

import pandas as pd

from src.data.labeler import label_dataframe, label_study

STUDIES_PARQUET = Path("data/processed/studies.parquet")
# Minimal committed subset (117 studies) so dataset regression cases run in CI,
# where the gitignored IU X-Ray data is absent.
FIXTURE_PARQUET = Path(__file__).parent / "fixtures" / "studies.parquet"
STUDIES_PATH = STUDIES_PARQUET if STUDIES_PARQUET.is_file() else FIXTURE_PARQUET


def test_clause_negation_and_non_negating_stability() -> None:
    res = label_study(
        mesh_tags=[],
        findings="No pleural effusion, but unchanged right basilar consolidation.",
        impression="",
    )
    assert "pleural_effusion_or_blunting" not in res.labels
    assert "opacity_consolidation" in res.labels

    res_however = label_study(
        mesh_tags=[],
        findings="No pleural effusion; however, stable left pacemaker is noted.",
        impression="",
    )
    assert "pleural_effusion_or_blunting" not in res_however.labels
    assert "medical_device" in res_however.labels


def test_mesh_labels_are_never_removed() -> None:
    res = label_study(
        mesh_tags=["Cardiomegaly"],
        findings="No cardiomegaly. Clear lungs.",
        impression="Normal chest.",
    )
    assert res.labels == ["cardiomegaly"]


def test_device_only_and_redacted_devices() -> None:
    res_dev = label_study(
        mesh_tags=[],
        findings="Median sternotomy wires intact. Lungs are clear.",
        impression="No acute cardiopulmonary disease.",
    )
    assert res_dev.labels == ["medical_device"]

    # Redacted device fragments ("Right -a-", "cardiac projecting") should not be chased.
    res_redacted = label_study(
        mesh_tags=[],
        findings="Right -a- remains in. Lungs are clear.",
        impression="1. No evidence of active disease.",
    )
    assert "medical_device" not in res_redacted.labels


def test_required_dataset_cases() -> None:
    studies = pd.read_parquet(STUDIES_PATH)
    by_id = studies.set_index("study_id")

    # 1. CXR3707 adds opacity_consolidation, tagged hedged.
    r3707 = by_id.loc["CXR3707"]
    res3707 = label_study(r3707["mesh_tags"], r3707["findings"], r3707["impression"])
    assert "opacity_consolidation" in res3707.labels
    assert "opacity_consolidation" in res3707.hedged_findings

    # 2. CXR3579 does not add pleural_effusion_or_blunting.
    r3579 = by_id.loc["CXR3579"]
    res3579 = label_study(r3579["mesh_tags"], r3579["findings"], r3579["impression"])
    assert "pleural_effusion_or_blunting" not in res3579.labels
    assert "medical_device" in res3579.labels

    # 3. CXR875 does not add degenerative_spine.
    r875 = by_id.loc["CXR875"]
    res875 = label_study(r875["mesh_tags"], r875["findings"], r875["impression"])
    assert "degenerative_spine" not in res875.labels

    # 4. CXR2550 is not normal.
    r2550 = by_id.loc["CXR2550"]
    res2550 = label_study(r2550["mesh_tags"], r2550["findings"], r2550["impression"])
    assert res2550.labels != ["normal"]
    assert "normal" not in res2550.labels

    # 5. All 52 CXR39 template reports are normal.
    cxr39_tpl = studies[
        (studies["mesh_tags"].str.len() == 0)
        & (studies["impression"] == "No active disease.")
    ]
    assert len(cxr39_tpl) == 52
    labeled_tpl = label_dataframe(cxr39_tpl)
    assert all(lbls == ["normal"] for lbls in labeled_tpl["labels"])

    # 6. Manual override for known corrupted report CXR3085.
    r3085 = by_id.loc["CXR3085"]
    res3085 = label_study(
        r3085["mesh_tags"],
        r3085["findings"],
        r3085["impression"],
        study_id="CXR3085",
    )
    assert res3085.labels == ["normal"]


def test_batch2_traps() -> None:
    res = label_study(
        mesh_tags=[],
        findings=(
            "Heart size normal. No atelectasis. No edema. "
            "Resolution of prior pleural effusion. "
            "Lungs are clear."
        ),
        impression="No acute cardiopulmonary abnormality.",
    )
    assert res.labels == ["normal"]

    res_resolved = label_study(
        mesh_tags=[],
        findings="Pulmonary edema has resolved. No cardiomegaly.",
        impression="Clear lungs. No acute cardiopulmonary disease.",
    )
    assert res_resolved.labels == ["normal"]


def test_wnl_negation_and_abdominal_granuloma_exclusion() -> None:
    res_wnl = label_study(
        mesh_tags=[],
        findings="Heart size and pulmonary vascular engorgement appear within limits of normal. Lungs are clear.",
        impression="No acute cardiopulmonary abnormality.",
    )
    assert "edema_congestion" not in res_wnl.labels

    res_org = label_study(
        mesh_tags=[],
        findings="Extensive left upper quadrant splenic calcification may reflect old granulomatous disease.",
        impression="No acute cardiopulmonary abnormality.",
    )
    assert "calcified_granuloma" not in res_org.labels

    res_liver = label_study(
        mesh_tags=[],
        findings="Calcified granuloma in the liver.",
        impression="",
    )
    assert "calcified_granuloma" not in res_liver.labels


def test_cxr3170_suppression_and_batch3_traps() -> None:
    studies = pd.read_parquet(STUDIES_PATH).set_index("study_id")

    # CXR3170 suppresses only text-added pleural_effusion_or_blunting, keeps MeSH tortuous_aorta.
    r3170 = studies.loc["CXR3170"]
    res3170 = label_study(
        r3170["mesh_tags"],
        r3170["findings"],
        r3170["impression"],
        study_id="CXR3170",
    )
    assert "pleural_effusion_or_blunting" not in res3170.labels
    assert "tortuous_aorta" in res3170.labels
    assert "degenerative_spine" in res3170.labels

    # CXR179 negated "noncalcified nodule" must not fire nodule_mass.
    r179 = studies.loc["CXR179"]
    res179 = label_study(r179["mesh_tags"], r179["findings"], r179["impression"], study_id="CXR179")
    assert "nodule_mass" not in res179.labels
    assert res179.labels == ["normal"]

    # vascular_calcification must not fire on nodal/pulmonary calcification.
    res_nodal = label_study(
        mesh_tags=[],
        findings="Calcified hilar lymph nodes and calcified granuloma.",
        impression="No acute cardiopulmonary disease.",
    )
    assert "vascular_calcification" not in res_nodal.labels
    assert "calcified_granuloma" in res_nodal.labels

    # hypoinflation vs hyperinflation_emphysema must not fire both from the same phrase.
    res_hypo = label_study(mesh_tags=[], findings="Low lung volumes with hypoinflation.", impression="")
    assert res_hypo.labels == ["hypoinflation"]

    res_hyper = label_study(mesh_tags=[], findings="Hyperinflated lungs consistent with emphysema.", impression="")
    assert res_hyper.labels == ["hyperinflation_emphysema"]

    # Subcutaneous emphysema must not fire hyperinflation_emphysema.
    res_subq = label_study(
        mesh_tags=[],
        findings="Extensive subcutaneous emphysema in the right chest wall and neck.",
        impression="",
    )
    assert "hyperinflation_emphysema" not in res_subq.labels

    # "to exclude" and "rule out" negate in the clause (fixes CXR420).
    r420 = studies.loc["CXR420"]
    res420 = label_study(r420["mesh_tags"], r420["findings"], r420["impression"], study_id="CXR420")
    assert "nodule_mass" not in res420.labels

    res_ruleout = label_study(
        mesh_tags=[],
        findings="Recommend CT to rule out pulmonary nodule.",
        impression="",
    )
    assert "nodule_mass" not in res_ruleout.labels

    # "removed" / "has been removed" negates medical_device.
    r1674 = studies.loc["CXR1674"]
    res1674 = label_study(r1674["mesh_tags"], r1674["findings"], r1674["impression"], study_id="CXR1674")
    assert res1674.labels == ["normal"]

    # "to identify", "detecting", "to evaluate", "further evaluation", and "fracture" block nodule_mass.
    for sid in ("CXR1608", "CXR2385", "CXR147"):
        row = studies.loc[sid]
        res_n = label_study(row["mesh_tags"], row["findings"], row["impression"], study_id=sid)
        assert "nodule_mass" not in res_n.labels

    # Manual overrides for CXR2401 and CXR3692.
    for sid in ("CXR2401", "CXR3692"):
        row = studies.loc[sid]
        res_o = label_study(row["mesh_tags"], row["findings"], row["impression"], study_id=sid)
        assert res_o.labels == ["normal"]


def test_nipple_shadow_vascular_calcif_granuloma_and_hedges() -> None:
    res_nipple = label_study(
        mesh_tags=[],
        findings="Small nodular density likely represents nipple shadow.",
        impression="",
    )
    assert "nodule_mass" not in res_nipple.labels

    res_femoral = label_study(
        mesh_tags=[],
        findings="Extensive atherosclerotic vascular disease throughout the superficial femoral artery.",
        impression="",
    )
    assert "vascular_calcification" not in res_femoral.labels

    res_mitral = label_study(
        mesh_tags=[],
        findings="Mitral annular calcifications with aortic vascular calcification.",
        impression="",
    )
    assert "vascular_calcification" not in res_mitral.labels

    res_aorta_calc = label_study(
        mesh_tags=[],
        findings="Atherosclerotic calcification of the thoracic aorta.",
        impression="",
    )
    assert "vascular_calcification" in res_aorta_calc.labels

    res_bare_gran = label_study(
        mesh_tags=[],
        findings="Stable lingular nodule, presumably granuloma.",
        impression="",
    )
    assert "calcified_granuloma" not in res_bare_gran.labels
    assert "nodule_mass" in res_bare_gran.labels
    assert "nodule_mass" in res_bare_gran.hedged_findings

    res_hedges = label_study(
        mesh_tags=[],
        findings="Suspicion for small bilateral pleural effusions. Opacity suggesting pneumonia.",
        impression="",
    )
    assert {"pleural_effusion_or_blunting", "opacity_consolidation"} <= set(res_hedges.hedged_findings)

"""Unit tests for resumable image batch embedding."""

from pathlib import Path

import numpy as np

from src.embed.embed_images import batch_files, embed_image_batches


def test_embed_batches_normalizes_and_resumes(tmp_path: Path) -> None:
    ids = [f"IMG_{i}" for i in range(7)]
    paths = [tmp_path / f"{iid}.png" for iid in ids]
    for p in paths:
        p.write_bytes(b"stub")

    calls: list[list[Path]] = []

    def fake_encode(batch_paths: list[Path]) -> np.ndarray:
        calls.append(list(batch_paths))
        rng = np.random.default_rng(len(calls))
        return rng.normal(size=(len(batch_paths), 8)).astype(np.float32) * 5.0

    out_dir = tmp_path / "emb"

    # Run first 2 batches of size 3 (6 images).
    s1 = embed_image_batches(ids, paths, fake_encode, out_dir=out_dir, batch_size=3, max_batches=2)
    assert s1.batches_processed == 2
    assert s1.batches_skipped == 0
    assert s1.images_embedded == 6
    assert s1.embedding_dim == 8
    assert len(calls) == 2

    vec0, ids0 = batch_files(out_dir, 0)
    arr0 = np.load(vec0)
    assert arr0.shape == (3, 8)
    assert np.allclose(np.linalg.norm(arr0, axis=-1), 1.0, atol=1e-5)
    assert ids0.read_text(encoding="utf-8").splitlines() == ["IMG_0", "IMG_1", "IMG_2"]

    # Restart: must skip batches 0 and 1 and only encode batch 2 (1 remaining image).
    s2 = embed_image_batches(ids, paths, fake_encode, out_dir=out_dir, batch_size=3)
    assert s2.batches_skipped == 2
    assert s2.batches_processed == 1
    assert s2.images_embedded == 1
    assert len(calls) == 3

    vec2, ids2 = batch_files(out_dir, 2)
    assert np.load(vec2).shape == (1, 8)
    assert ids2.read_text(encoding="utf-8").splitlines() == ["IMG_6"]

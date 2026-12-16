"""Embed chest X-ray images on CPU with BiomedCLIP in resumable batches."""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

MODEL_NAME = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
DEFAULT_IMAGES_PARQUET = Path("data/processed/images.parquet")
DEFAULT_OUT_DIR = Path("data/embeddings")
DEFAULT_BATCH_SIZE = 32


@dataclass(frozen=True)
class EmbedRunSummary:
    """Summary metrics from an embedding run."""

    model_name: str
    embedding_dim: int
    total_images: int
    batches_processed: int
    batches_skipped: int
    images_embedded: int
    elapsed_seconds: float
    images_per_second: float
    estimated_total_seconds: float


def batch_files(out_dir: Path, batch_idx: int) -> tuple[Path, Path]:
    """Return (vectors_npy_path, image_ids_txt_path) for a 0-based batch index."""
    stem = f"images_batch_{batch_idx:04d}"
    return out_dir / f"{stem}.npy", out_dir / f"{stem}_ids.txt"


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize rows of a 2D float32 array."""
    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return arr / norms


def load_biomedclip_encoder(
    model_name: str = MODEL_NAME,
    device: str = "cpu",
) -> Callable[[Sequence[Path]], np.ndarray]:
    """Load BiomedCLIP image tower and return a batch encoder fn(paths) -> float32 ndarray."""
    import open_clip
    import torch

    model, _, preprocess = open_clip.create_model_and_transforms(model_name, device=device)
    model.eval()

    @torch.no_grad()
    def encode(paths: Sequence[Path]) -> np.ndarray:
        tensors = []
        for path in paths:
            with Image.open(path) as img:
                tensors.append(preprocess(img.convert("RGB")))
        batch_tensor = torch.stack(tensors).to(device)
        feats = model.encode_image(batch_tensor)
        feats = torch.nn.functional.normalize(feats, p=2, dim=-1)
        return feats.cpu().numpy().astype(np.float32)

    return encode


def embed_image_batches(
    image_ids: Sequence[str],
    image_paths: Sequence[Path],
    encode_fn: Callable[[Sequence[Path]], np.ndarray],
    out_dir: Path = DEFAULT_OUT_DIR,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_batches: int | None = None,
    model_name: str = MODEL_NAME,
) -> EmbedRunSummary:
    """Embed images in resumable batches, saving normalized .npy vectors and ID lists."""
    if len(image_ids) != len(image_paths):
        raise ValueError("image_ids and image_paths must have identical lengths")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    out_dir.mkdir(parents=True, exist_ok=True)
    total_images = len(image_ids)
    total_batches = (total_images + batch_size - 1) // batch_size

    batches_processed = 0
    batches_skipped = 0
    images_embedded = 0
    embedding_dim = 0
    t_start = time.perf_counter()

    for batch_idx in range(total_batches):
        if max_batches is not None and batches_processed >= max_batches:
            break

        vec_path, ids_path = batch_files(out_dir, batch_idx)
        if vec_path.is_file() and ids_path.is_file():
            if embedding_dim == 0:
                existing = np.load(vec_path, mmap_mode="r")
                embedding_dim = int(existing.shape[1])
            batches_skipped += 1
            continue

        start = batch_idx * batch_size
        end = min(start + batch_size, total_images)
        batch_ids = list(image_ids[start:end])
        batch_paths = list(image_paths[start:end])

        vectors = l2_normalize(encode_fn(batch_paths))
        embedding_dim = int(vectors.shape[1])

        # Write IDs first and vectors via temp file before rename so incomplete batches are never marked complete.
        tmp_vec = vec_path.with_suffix(".tmp.npy")
        ids_path.write_text("\n".join(batch_ids) + "\n", encoding="utf-8")
        np.save(tmp_vec, vectors)
        tmp_vec.replace(vec_path)

        batches_processed += 1
        images_embedded += len(batch_ids)

    elapsed = time.perf_counter() - t_start
    ips = (images_embedded / elapsed) if elapsed > 0 and images_embedded > 0 else 0.0
    est_total = (total_images / ips) if ips > 0 else 0.0

    return EmbedRunSummary(
        model_name=model_name,
        embedding_dim=embedding_dim,
        total_images=total_images,
        batches_processed=batches_processed,
        batches_skipped=batches_skipped,
        images_embedded=images_embedded,
        elapsed_seconds=elapsed,
        images_per_second=ips,
        estimated_total_seconds=est_total,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed CXR images with BiomedCLIP on CPU.")
    parser.add_argument("--images-parquet", type=Path, default=DEFAULT_IMAGES_PARQUET)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--model", type=str, default=MODEL_NAME)
    args = parser.parse_args()

    df = pd.read_parquet(args.images_parquet)
    if "file_exists" in df.columns:
        df = df[df["file_exists"]].reset_index(drop=True)

    image_ids = df["image_id"].astype(str).tolist()
    image_paths = [Path(p) for p in df["file_path"].astype(str).tolist()]

    t_load = time.perf_counter()
    encode_fn = load_biomedclip_encoder(model_name=args.model, device="cpu")
    load_secs = time.perf_counter() - t_load

    summary = embed_image_batches(
        image_ids=image_ids,
        image_paths=image_paths,
        encode_fn=encode_fn,
        out_dir=args.out_dir,
        batch_size=args.batch_size,
        max_batches=args.max_batches,
        model_name=args.model,
    )

    print(f"Model: {summary.model_name} (loaded in {load_secs:.2f}s)")
    print(f"Embedding dim: {summary.embedding_dim}")
    print(
        f"Batches processed: {summary.batches_processed}, skipped: {summary.batches_skipped} "
        f"({summary.images_embedded}/{summary.total_images} images in {summary.elapsed_seconds:.2f}s)"
    )
    print(f"Images/sec: {summary.images_per_second:.2f}")
    print(
        f"Estimated total time for {summary.total_images} images: "
        f"{summary.estimated_total_seconds:.1f}s ({summary.estimated_total_seconds / 60:.1f} min)"
    )


if __name__ == "__main__":
    main()

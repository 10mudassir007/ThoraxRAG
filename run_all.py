"""Run the full ThoraxRAG pipeline in order.

Each step shells out to its module with the project defaults, so it behaves the
same as running the module directly.  A step is skipped when all of its expected
artifacts already exist (or, for the Qdrant steps, when the required collections
are present).  Use ``--force`` to rerun everything, ``--from`` to resume from a
step, or ``--only`` to run one step.

Examples
--------
    uv run python run_all.py
    uv run python run_all.py --from run_fusion
    uv run python run_all.py --only run_projection
    uv run python run_all.py --force
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_BATCH_SIZE = 32  # src.embed.embed_images.DEFAULT_BATCH_SIZE
IMAGE_COLLECTIONS = ("images", "indication", "report")
PROJECTION_COLLECTION = "studies_proj"


@dataclass(frozen=True)
class Step:
    """One pipeline command and the artifacts that make it skippable."""

    name: str
    module: str
    description: str
    outputs: tuple[str, ...] = field(default_factory=tuple)


STEPS: tuple[Step, ...] = (
    Step(
        "parse_reports",
        "src.data.parse_reports",
        "Parse IU X-Ray reports and build study/image tables",
        ("data/processed/studies.parquet", "data/processed/images.parquet"),
    ),
    Step(
        "make_folds",
        "src.data.make_folds",
        "Create study-grouped, stratified folds",
        ("data/processed/folds.csv",),
    ),
    Step(
        "embed_images",
        "src.embed.embed_images",
        "Embed images with BiomedCLIP",
    ),
    Step(
        "embed_text",
        "src.embed.embed_text",
        "Embed indication and report text",
        (
            "data/embeddings/text/indication/embeddings.npy",
            "data/embeddings/text/indication/index.parquet",
            "data/embeddings/text/indication/meta.json",
            "data/embeddings/text/indication/has_indication.parquet",
            "data/embeddings/text/report/embeddings.npy",
            "data/embeddings/text/report/index.parquet",
            "data/embeddings/text/report/meta.json",
        ),
    ),
    Step(
        "classify_views",
        "src.embed.classify_views",
        "Classify frontal/lateral views and save the view model",
        (
            "data/processed/image_views.csv",
            "data/processed/image_views_zeroshot.csv",
            "models/view_classifier.joblib",
            "models/view_classifier.json",
        ),
    ),
    Step(
        "load_qdrant",
        "src.index.load_qdrant",
        "Load image, indication, and report vectors into Qdrant",
    ),
    Step(
        "build_final_index",
        "src.index.build_final_index",
        "Build the proj-v1 index, query models, and studies_proj collection",
        ("models/studies_proj.joblib", "models/studies_proj.json"),
    ),
    Step(
        "run_baselines",
        "src.eval.run_baselines",
        "Evaluate raw image and text baselines",
        ("results/baselines.csv",),
    ),
    Step(
        "diagnostics",
        "src.eval.diagnostics",
        "Evaluate centering, view matching, and linear probes",
        ("results/diagnostics.csv",),
    ),
    Step(
        "run_fusion",
        "src.eval.run_fusion",
        "Evaluate image + indication fusion and the oracle",
        ("results/fusion.csv",),
    ),
    Step(
        "run_projection",
        "src.eval.run_projection",
        "Evaluate whitening and the supervised projection",
        ("results/projection.csv",),
    ),
    Step(
        "failure_analysis",
        "src.eval.failure_analysis",
        "Run failure composition and robustness analyses",
        ("results/failure_analysis.csv",),
    ),
    Step(
        "indication_check",
        "src.analysis.indication_check",
        "Check label lift in the indication arm",
        ("results/indication_check.csv",),
    ),
)

STEP_BY_NAME = {step.name: step for step in STEPS}
STEP_NAMES = tuple(step.name for step in STEPS)


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _glob_has_match(pattern: str) -> bool:
    return any(_resolve(pattern).parent.glob(_resolve(pattern).name))


def _images_embedding_complete() -> bool:
    """True when the last default-size image batch and its ID list exist."""
    images_path = _resolve("data/processed/images.parquet")
    if not images_path.is_file():
        return False
    try:
        import pandas as pd

        images = pd.read_parquet(images_path)
        if "file_exists" in images.columns:
            images = images[images["file_exists"].astype(bool)]
        n_images = len(images)
    except Exception:
        return False
    if n_images == 0:
        return False
    total_batches = math.ceil(n_images / DEFAULT_BATCH_SIZE)
    last = total_batches - 1
    out_dir = _resolve("data/embeddings")
    return (out_dir / f"images_batch_{last:04d}.npy").is_file() and (
        out_dir / f"images_batch_{last:04d}_ids.txt"
    ).is_file()


def _qdrant_collections_present(names: tuple[str, ...]) -> bool:
    """Check the loader's resolved targets without writing to them.

    Embedded targets are checked on disk so this works while another process
    holds the local store.  Remote targets are queried read-only.
    """
    try:
        from src.index.load_qdrant import resolve_targets
    except Exception:
        return False

    for target in resolve_targets():
        if target.path is not None:
            collection_dir = target.path / "collection"
            if all((collection_dir / name).is_dir() for name in names):
                return True
            continue

        client = None
        try:
            from qdrant_client import QdrantClient

            client = QdrantClient(
                url=target.url, api_key=target.api_key, timeout=5, check_compatibility=False
            )
            available = {item.name for item in client.get_collections().collections}
            if all(name in available for name in names):
                return True
        except Exception:
            continue
        finally:
            if client is not None:
                try:
                    client.close()
                except Exception:
                    pass
    return False


def is_complete(step: Step) -> bool:
    """Return True when the step's expected outputs are already present."""
    if step.name == "embed_images":
        return _images_embedding_complete()
    if step.name == "load_qdrant":
        return _qdrant_collections_present(IMAGE_COLLECTIONS)
    if step.name == "build_final_index":
        files_exist = all(_resolve(path).is_file() for path in step.outputs)
        return files_exist and _qdrant_collections_present((PROJECTION_COLLECTION,))
    if not step.outputs:
        return False
    return all(_glob_has_match(pattern) for pattern in step.outputs)


def describe_qdrant_targets() -> list[str]:
    """Describe QDRANT_* targets using the loader's own resolution rules."""
    try:
        from src.index.load_qdrant import resolve_targets

        targets = resolve_targets()
    except Exception as exc:  # noqa: BLE001 - informational only
        return [f"unavailable ({exc})"]
    return [target.describe() for target in targets]


def select_steps(from_step: str | None, only_step: str | None) -> list[Step]:
    """Apply --from / --only selection."""
    if only_step is not None:
        return [STEP_BY_NAME[only_step]]
    start = STEP_NAMES.index(from_step) if from_step is not None else 0
    return list(STEPS[start:])


def _summary_details(step: Step) -> str:
    if step.name == "embed_images":
        return "data/embeddings/images_batch_*.npy"
    if step.name == "load_qdrant":
        return "Qdrant collections: " + ", ".join(IMAGE_COLLECTIONS)
    return step.outputs[0] if step.outputs else "Qdrant collection"


def run_step(step: Step, index: int, total: int) -> int:
    """Run one step and return its process exit code."""
    print(f"\n[{index}/{total}] {step.name}: {step.description}", flush=True)
    started = time.perf_counter()
    command = [sys.executable, "-m", step.module]
    try:
        completed = subprocess.run(  # noqa: S603 - fixed module list, no shell
            command,
            cwd=PROJECT_ROOT,
            env=os.environ.copy(),
            check=False,
        )
    except OSError as exc:
        elapsed = time.perf_counter() - started
        print(f"STEP FAILED: {step.name} could not start: {exc} ({elapsed:.1f}s)")
        return 1
    elapsed = time.perf_counter() - started
    if completed.returncode != 0:
        print(
            f"STEP FAILED: {step.name} exited with code {completed.returncode} "
            f"after {elapsed:.1f}s"
        )
        return completed.returncode
    print(f"[{index}/{total}] {step.name} finished in {elapsed:.1f}s")
    return 0


def print_summary(
    selected: list[Step],
    statuses: dict[str, str],
    elapsed: dict[str, float],
) -> None:
    """Print the final per-step table."""
    print("\nPipeline summary")
    print(f"{'Step':<20} {'Status':<9} {'Elapsed':>9}  Detail")
    print(f"{'-' * 20} {'-' * 9} {'-' * 9}  {'-' * 40}")
    for step in selected:
        status = statuses.get(step.name, "not run")
        seconds = elapsed.get(step.name, 0.0)
        print(f"{step.name:<20} {status:<9} {seconds:>8.1f}s  {_summary_details(step)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run the ThoraxRAG pipeline in order. Steps whose outputs already exist "
            "are skipped unless --force is passed."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "steps:\n  " + "\n  ".join(STEP_NAMES) + "\n\n"
            "examples:\n"
            "  uv run python run_all.py\n"
            "  uv run python run_all.py --from run_fusion\n"
            "  uv run python run_all.py --only run_projection\n"
            "  uv run python run_all.py --force"
        ),
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--from",
        dest="from_step",
        choices=STEP_NAMES,
        metavar="STEP",
        help="start at STEP and run through the end",
    )
    selection.add_argument(
        "--only",
        dest="only_step",
        choices=STEP_NAMES,
        metavar="STEP",
        help="run only STEP",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="rerun steps even when their output artifacts already exist",
    )
    args = parser.parse_args(argv)

    selected = select_steps(args.from_step, args.only_step)
    targets = describe_qdrant_targets()

    print("ThoraxRAG pipeline")
    print(f"Run from: {PROJECT_ROOT}")
    print(f"Steps: {len(selected)} / {len(STEPS)}")
    print("Qdrant target(s):")
    for line in targets:
        print(f"  {line}")
    print(f"Force: {args.force}")

    statuses: dict[str, str] = {}
    elapsed: dict[str, float] = {}
    failed = False

    for position, step in enumerate(selected, start=1):
        if not args.force and is_complete(step):
            print(f"\n[{position}/{len(selected)}] {step.name}: SKIP (outputs exist)")
            statuses[step.name] = "skipped"
            elapsed[step.name] = 0.0
            continue

        started = time.perf_counter()
        code = run_step(step, position, len(selected))
        elapsed[step.name] = time.perf_counter() - started
        if code != 0:
            statuses[step.name] = "FAILED"
            failed = True
            break
        statuses[step.name] = "ok"

    if failed:
        failed_step = next(
            step.name for step in selected if statuses.get(step.name) == "FAILED"
        )
        print(f"\nStopped at step '{failed_step}'; later steps were not run.")
        print_summary(selected, statuses, elapsed)
        return 1

    print_summary(selected, statuses, elapsed)
    print("\nPipeline complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

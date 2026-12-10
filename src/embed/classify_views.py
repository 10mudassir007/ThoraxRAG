"""Assign image views (frontal vs lateral) with zero-shot scores plus a trained head.

Zero-shot labels come from BiomedCLIP image-text similarity against a frontal and a
lateral prompt. A logistic regression is then trained on the 512-d image embeddings,
using only images where the zero-shot label agrees with the filename suffix
convention (-1001 frontal, -2001 lateral). Finally, studies with exactly two images
are constrained to contain one frontal and one lateral image.

The zero-shot table is kept at data/processed/image_views_zeroshot.csv and the
final, constrained table at data/processed/image_views.csv.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.embed.embed_images import DEFAULT_IMAGES_PARQUET, MODEL_NAME

DEFAULT_EMBEDDINGS_DIR = Path("data/embeddings")
DEFAULT_OUT_CSV = Path("data/processed/image_views.csv")
DEFAULT_ZEROSHOT_CSV = Path("data/processed/image_views_zeroshot.csv")
DEFAULT_MODEL_PATH = Path("models/view_classifier.joblib")
DEFAULT_META_PATH = Path("models/view_classifier.json")
DEFAULT_CV_FOLDS = 5
DEFAULT_SEED = 42
FRONTAL_PROMPT = "a frontal chest X-ray, PA or AP view"
LATERAL_PROMPT = "a lateral chest X-ray, side view"
VIEW_PROMPTS = {"frontal": FRONTAL_PROMPT, "lateral": LATERAL_PROMPT}
SUFFIX_VIEWS = {"1001": "frontal", "2001": "lateral"}


@dataclass(frozen=True)
class ViewSummary:
    """Image and study-level view counts."""

    total_images: int
    frontal: int
    lateral: int
    total_studies: int
    paired_one_each: int
    same_view_two_plus: int
    single_image_studies: int


@dataclass(frozen=True)
class TrainingSummary:
    """Cross-validated accuracy of the view classifier on the training subset."""

    n_train: int
    n_frontal: int
    n_lateral: int
    cv_folds: int
    cv_accuracy: float
    cv_std: float


def load_image_embeddings(emb_dir: Path) -> tuple[np.ndarray, list[str]]:
    """Load all batch vectors and IDs from emb_dir in batch order, validating shape and uniqueness."""
    vec_paths = sorted(emb_dir.glob("images_batch_*.npy"))
    if not vec_paths:
        raise FileNotFoundError(f"no images_batch_*.npy files found in {emb_dir}")

    vectors: list[np.ndarray] = []
    image_ids: list[str] = []
    for vec_path in vec_paths:
        ids_path = vec_path.with_name(f"{vec_path.stem}_ids.txt")
        if not ids_path.is_file():
            raise FileNotFoundError(f"missing ID list for {vec_path.name}: {ids_path}")

        batch_vectors = np.load(vec_path)
        batch_ids = ids_path.read_text(encoding="utf-8").splitlines()
        if batch_vectors.ndim != 2 or batch_vectors.shape[0] != len(batch_ids):
            raise ValueError(
                f"{vec_path.name} has shape {batch_vectors.shape} but {len(batch_ids)} IDs"
            )

        vectors.append(np.asarray(batch_vectors, dtype=np.float32))
        image_ids.extend(batch_ids)

    stacked = np.concatenate(vectors, axis=0)
    if len(set(image_ids)) != len(image_ids):
        raise ValueError("duplicate image IDs in embedding batches")

    return stacked, image_ids


def load_biomedclip_text_encoder(
    model_name: str = MODEL_NAME,
    device: str = "cpu",
) -> Callable[[Sequence[str]], np.ndarray]:
    """Load BiomedCLIP text tower and return a batch encoder fn(texts) -> float32 ndarray."""
    import open_clip
    import torch

    model, _, _ = open_clip.create_model_and_transforms(model_name, device=device)
    model.eval()
    tokenizer = open_clip.get_tokenizer(model_name)

    @torch.no_grad()
    def encode(texts: Sequence[str]) -> np.ndarray:
        tokens = tokenizer(list(texts), context_length=256).to(device)
        feats = model.encode_text(tokens)
        feats = torch.nn.functional.normalize(feats, p=2, dim=-1)
        return feats.cpu().numpy().astype(np.float32)

    return encode


def score_views(image_vectors: np.ndarray, text_vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (labels, margins) for rows of image_vectors against VIEW_PROMPTS order."""
    if text_vectors.shape[0] != len(VIEW_PROMPTS):
        raise ValueError("expected one text vector per view prompt")

    scores = np.asarray(image_vectors, dtype=np.float32) @ text_vectors.T
    frontal_score, lateral_score = scores[:, 0], scores[:, 1]
    is_frontal = frontal_score >= lateral_score
    labels = np.where(is_frontal, "frontal", "lateral")
    margins = np.abs(frontal_score - lateral_score)
    return labels, margins


def classify_images(
    image_ids: Sequence[str],
    labels: np.ndarray,
    margins: np.ndarray,
    images: pd.DataFrame,
) -> pd.DataFrame:
    """Build the image_id/study_id/view/margin table, failing on unknown image IDs."""
    study_ids = dict(
        zip(images["image_id"].astype(str), images["study_id"].astype(str), strict=False)
    )
    unknown = [iid for iid in image_ids if iid not in study_ids]
    if unknown:
        raise ValueError(f"{len(unknown)} embedded image IDs are absent from images parquet")

    return pd.DataFrame(
        {
            "image_id": list(image_ids),
            "study_id": [study_ids[iid] for iid in image_ids],
            "view": labels,
            "margin": np.asarray(margins, dtype=np.float32),
        }
    )


def suffix_view(image_ids: pd.Series) -> pd.Series:
    """Map the trailing -1001 / -2001 filename code to the expected view, else NaN."""
    codes = image_ids.astype(str).str.extract(r"-(\d{4})$")[0]
    return codes.map(SUFFIX_VIEWS)


def training_mask(zero_shot: pd.DataFrame) -> pd.Series:
    """Rows where the zero-shot label agrees with the filename suffix convention."""
    expected = suffix_view(zero_shot["image_id"])
    return expected.notna() & (expected == zero_shot["view"])


def train_view_classifier(
    features: np.ndarray,
    labels: np.ndarray,
    folds: int = DEFAULT_CV_FOLDS,
    seed: int = DEFAULT_SEED,
) -> tuple[object, TrainingSummary]:
    """Fit a standardized logistic regression and report stratified k-fold accuracy."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def new_model() -> object:
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=seed),
        )

    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    scores = cross_val_score(new_model(), features, labels, cv=cv, scoring="accuracy")
    model = new_model().fit(features, labels)

    summary = TrainingSummary(
        n_train=len(labels),
        n_frontal=int((labels == 1).sum()),
        n_lateral=int((labels == 0).sum()),
        cv_folds=folds,
        cv_accuracy=float(scores.mean()),
        cv_std=float(scores.std()),
    )
    return model, summary


def frontal_probabilities(model: object, features: np.ndarray) -> np.ndarray:
    """Return P(frontal) for each row, using the model's class order."""
    probabilities = model.predict_proba(features)
    frontal_col = list(model.classes_).index(1)
    return probabilities[:, frontal_col].astype(np.float32)


def save_view_classifier(
    model: object,
    training: TrainingSummary,
    embedding_model: str,
    model_path: Path = DEFAULT_MODEL_PATH,
    meta_path: Path = DEFAULT_META_PATH,
) -> dict[str, object]:
    """Persist the fitted model and a JSON sidecar describing how it was trained."""
    import joblib
    import sklearn

    model_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)

    class_names = {0: "lateral", 1: "frontal"}
    label_order = [class_names[int(cls)] for cls in model.classes_]
    meta: dict[str, object] = {
        "embedding_model": embedding_model,
        "sklearn_version": sklearn.__version__,
        "n_train": training.n_train,
        "label_order": label_order,
    }

    joblib.dump(model, model_path)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def predict_view(
    embedding: np.ndarray | Sequence[float],
    model_path: Path = DEFAULT_MODEL_PATH,
    meta_path: Path = DEFAULT_META_PATH,
) -> tuple[str, float]:
    """Load the saved classifier and return (predicted view, probability of that view)."""
    import joblib
    import sklearn

    if not meta_path.is_file():
        raise FileNotFoundError(f"model metadata not found: {meta_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"saved model not found: {model_path}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    saved_version = str(meta.get("sklearn_version", ""))
    if saved_version != sklearn.__version__:
        print(
            f"Warning: model was saved with scikit-learn {saved_version}, "
            f"but {sklearn.__version__} is installed"
        )

    model = joblib.load(model_path)
    vector = np.asarray(embedding, dtype=np.float32)
    if vector.ndim != 1:
        raise ValueError(f"expected a 1-D embedding, got shape {vector.shape}")

    probabilities = model.predict_proba(vector.reshape(1, -1))[0]
    best = int(np.argmax(probabilities))
    label_order = [str(label) for label in meta["label_order"]]
    return label_order[int(model.classes_[best])], float(probabilities[best])


def apply_view_threshold(probabilities: np.ndarray) -> np.ndarray:
    """Label rows frontal when P(frontal) >= 0.5, else lateral."""
    return np.where(probabilities >= 0.5, "frontal", "lateral")


def enforce_pair_views(labels: np.ndarray, study_ids: pd.Series, probabilities: np.ndarray) -> np.ndarray:
    """Force studies with exactly two images to have one frontal and one lateral image."""
    frame = pd.DataFrame(
        {"study_id": study_ids.to_numpy(), "probability": probabilities},
        index=np.arange(len(labels)),
    )
    sizes = frame.groupby("study_id")["study_id"].transform("size")

    result = labels.copy()
    for _, group in frame[sizes == 2].groupby("study_id"):
        ordered = group["probability"].sort_values(ascending=False, kind="stable").index
        result[ordered[0]] = "frontal"
        result[ordered[1]] = "lateral"
    return result


def summarize_views(views: pd.DataFrame) -> ViewSummary:
    """Count images per view and the study-level view compositions."""
    per_study = (
        views.pivot_table(
            index="study_id",
            columns="view",
            values="image_id",
            aggfunc="count",
            fill_value=0,
        )
        .reindex(columns=list(VIEW_PROMPTS), fill_value=0)
        .astype(int)
    )

    frontal = per_study["frontal"]
    lateral = per_study["lateral"]
    return ViewSummary(
        total_images=len(views),
        frontal=int((views["view"] == "frontal").sum()),
        lateral=int((views["view"] == "lateral").sum()),
        total_studies=len(per_study),
        paired_one_each=int(((frontal == 1) & (lateral == 1)).sum()),
        same_view_two_plus=int(((frontal >= 2) | (lateral >= 2)).sum()),
        single_image_studies=int(((frontal + lateral) == 1).sum()),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Assign frontal/lateral views with zero-shot scores and a logistic-regression head."
    )
    parser.add_argument("--images-parquet", type=Path, default=DEFAULT_IMAGES_PARQUET)
    parser.add_argument("--embeddings-dir", type=Path, default=DEFAULT_EMBEDDINGS_DIR)
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_OUT_CSV)
    parser.add_argument("--zeroshot-csv", type=Path, default=DEFAULT_ZEROSHOT_CSV)
    parser.add_argument("--cv-folds", type=int, default=DEFAULT_CV_FOLDS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--model", type=str, default=MODEL_NAME)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--meta-path", type=Path, default=DEFAULT_META_PATH)
    args = parser.parse_args()

    image_vectors, image_ids = load_image_embeddings(args.embeddings_dir)
    images = pd.read_parquet(args.images_parquet)

    text_vectors = load_biomedclip_text_encoder(model_name=args.model, device=args.device)(
        list(VIEW_PROMPTS.values())
    )
    zs_labels, zs_margins = score_views(image_vectors, text_vectors)
    zero_shot = classify_images(image_ids, zs_labels, zs_margins, images)

    args.zeroshot_csv.parent.mkdir(parents=True, exist_ok=True)
    zero_shot.to_csv(args.zeroshot_csv, index=False)

    mask = training_mask(zero_shot).to_numpy()
    train_features = image_vectors[mask]
    train_labels = (zero_shot.loc[mask, "view"] == "frontal").to_numpy(dtype=np.int8)
    model, training = train_view_classifier(
        train_features, train_labels, folds=args.cv_folds, seed=args.seed
    )
    save_view_classifier(
        model,
        training,
        embedding_model=args.model,
        model_path=args.model_path,
        meta_path=args.meta_path,
    )

    probabilities = frontal_probabilities(model, image_vectors)
    labels = apply_view_threshold(probabilities)
    labels = enforce_pair_views(labels, zero_shot["study_id"], probabilities)

    # Margin is the gap between class probabilities (|2p - 1|); pairing can override it.
    margins = np.abs(2.0 * probabilities - 1.0)
    views = classify_images(image_ids, labels, margins, images)
    views.to_csv(args.out_csv, index=False)

    summary = summarize_views(views)
    changed = int((views["view"] != zero_shot["view"]).sum())

    print(f"Wrote zero-shot labels to {args.zeroshot_csv}")
    print(
        f"Training set: {training.n_train} agreement images "
        f"(frontal={training.n_frontal}, lateral={training.n_lateral})"
    )
    print(
        f"{training.cv_folds}-fold CV accuracy: "
        f"{training.cv_accuracy:.4f} ± {training.cv_std:.4f}"
    )
    print(f"Wrote {summary.total_images} rows to {args.out_csv}")
    print(f"Saved model to {args.model_path} and metadata to {args.meta_path}")
    print(f"Frontal: {summary.frontal}, Lateral: {summary.lateral}")
    print(f"Studies: {summary.total_studies}")
    print(f"Studies with exactly 1 frontal and 1 lateral: {summary.paired_one_each}")
    print(f"Studies with 2+ images of the same view: {summary.same_view_two_plus}")
    print(f"Studies with only 1 image: {summary.single_image_studies}")
    print(f"Images changed from the zero-shot label: {changed}")
    print()
    print("10 smallest margins:")
    cols = ["image_id", "study_id", "view", "margin"]
    print(views.nsmallest(10, "margin")[cols].to_string(index=False, float_format="%.6f"))


if __name__ == "__main__":
    main()

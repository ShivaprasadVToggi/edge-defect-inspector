"""Reusable tf.data pipeline for NEU-DET surface defect inspection.

Always reads explicit image paths from ``data/manifests/*.csv`` rather than
scanning ``data/processed/`` directories (which may contain stale/unreferenced
files from earlier preprocessing runs).
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd
import tensorflow as tf

IMAGE_SIZE: Tuple[int, int] = (224, 224)
NUM_CLASSES: int = 6
CLASS_NAMES = (
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
)
DEFAULT_SEED: int = 42
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_DIR = PROJECT_ROOT / "data" / "manifests"


def resolve_image_path(row: pd.Series, root: Path = PROJECT_ROOT) -> str:
    """Resolve ``processed_file_path`` first, falling back to ``file_path``."""
    processed_rel = row.get("processed_file_path")
    if pd.notna(processed_rel) and str(processed_rel).strip():
        processed_path = root / str(processed_rel).strip()
        if processed_path.is_file():
            return str(processed_path)

    raw_rel = row.get("file_path")
    if pd.notna(raw_rel) and str(raw_rel).strip():
        raw_path = root / str(raw_rel).strip()
        if raw_path.is_file():
            return str(raw_path)

    raise FileNotFoundError(
        f"Image not found on disk for processed_file_path={processed_rel!r} "
        f"or file_path={raw_rel!r} (root={root})"
    )


def load_manifest(
    split: str,
    manifest_dir: Path = MANIFEST_DIR,
    root: Path = PROJECT_ROOT,
) -> pd.DataFrame:
    """Load a split CSV manifest and validate required columns."""
    manifest_path = manifest_dir / f"{split}.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    df = pd.read_csv(manifest_path)
    required = {"file_path", "class", "class_id", "processed_file_path"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"Manifest {manifest_path} is missing required columns: {sorted(missing_cols)}"
        )

    df = df.copy()
    df["resolved_path"] = df.apply(lambda row: resolve_image_path(row, root=root), axis=1)
    df["class_id"] = df["class_id"].astype("int32")
    return df


def verify_manifests(
    manifest_dir: Path = MANIFEST_DIR,
    root: Path = PROJECT_ROOT,
    require_processed: bool = True,
) -> dict:
    """Verify every manifest row exists on disk (and split integrity)."""
    expected_counts = {
        "train": 1259,
        "val": 270,
        "test": 270,
        "calibration": 150,
    }
    summary = {}
    dfs = {}

    for split, expected in expected_counts.items():
        manifest_path = manifest_dir / f"{split}.csv"
        df = pd.read_csv(manifest_path)
        dfs[split] = df

        missing_processed = []
        missing_fallback = []
        for idx, row in df.iterrows():
            proc_rel = str(row["processed_file_path"]).strip()
            raw_rel = str(row["file_path"]).strip()
            proc_exists = (root / proc_rel).is_file()
            raw_exists = (root / raw_rel).is_file()
            if not proc_exists:
                missing_processed.append((idx, proc_rel))
                if not raw_exists:
                    missing_fallback.append((idx, raw_rel))

        summary[split] = {
            "count": len(df),
            "expected": expected,
            "missing_processed": len(missing_processed),
            "missing_both": len(missing_fallback),
        }

        if len(df) != expected:
            raise ValueError(
                f"Split '{split}' has {len(df)} rows, expected {expected}."
            )
        if require_processed and missing_processed:
            raise FileNotFoundError(
                f"Split '{split}' has {len(missing_processed)} missing processed files; "
                f"first few: {missing_processed[:5]}"
            )
        if missing_fallback:
            raise FileNotFoundError(
                f"Split '{split}' has {len(missing_fallback)} missing images (both processed and raw); "
                f"first few: {missing_fallback[:5]}"
            )

    train_ids = set(dfs["train"]["file_path"])
    val_ids = set(dfs["val"]["file_path"])
    test_ids = set(dfs["test"]["file_path"])
    cal_ids = set(dfs["calibration"]["file_path"])

    if not train_ids.isdisjoint(val_ids):
        raise ValueError("Data leakage detected: train and val manifests overlap.")
    if not train_ids.isdisjoint(test_ids):
        raise ValueError("Data leakage detected: train and test manifests overlap.")
    if not val_ids.isdisjoint(test_ids):
        raise ValueError("Data leakage detected: val and test manifests overlap.")
    if not cal_ids.issubset(train_ids):
        raise ValueError("Data leakage detected: calibration is not a subset of train.")

    return summary


def _decode_and_resize(path: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    """Read and decode image to float32 tensor in [0.0, 255.0], resized to 224x224."""
    img_bytes = tf.io.read_file(path)
    img = tf.io.decode_image(img_bytes, channels=3, expand_animations=False)
    img = tf.ensure_shape(img, [None, None, 3])
    img = tf.image.resize(img, IMAGE_SIZE, method=tf.image.ResizeMethod.BILINEAR)
    img = tf.cast(img, tf.float32)
    img = tf.clip_by_value(img, 0.0, 255.0)
    return img, label


def _augment_defect_safe(image: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    """Defect-safe train-only augmentations operating strictly on [0.0, 255.0]."""
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_flip_up_down(image)
    image = tf.image.random_brightness(image, max_delta=12.0)
    image = tf.image.random_contrast(image, lower=0.9, upper=1.1)
    image = tf.clip_by_value(image, 0.0, 255.0)
    return image, label


def build_dataset(
    split: str,
    batch_size: int = 32,
    shuffle: bool | None = None,
    augment: bool | None = None,
    seed: int = DEFAULT_SEED,
    manifest_dir: Path = MANIFEST_DIR,
    root: Path = PROJECT_ROOT,
) -> tf.data.Dataset:
    """Build a tf.data.Dataset strictly from ``data/manifests/<split>.csv``.

    Returns ``(image, label)`` batches where ``image`` is ``float32`` in
    ``[0.0, 255.0]`` with shape ``(B, 224, 224, 3)`` and ``label`` is ``int32``.
    Validation, test, and calibration splits are never shuffled or augmented.
    """
    is_train = split == "train"
    if shuffle is None:
        shuffle = is_train
    if augment is None:
        augment = is_train

    if not is_train and (shuffle or augment):
        raise ValueError(
            f"Split '{split}' must never be shuffled or augmented "
            f"(got shuffle={shuffle}, augment={augment})."
        )

    df = load_manifest(split, manifest_dir=manifest_dir, root=root)
    paths = df["resolved_path"].tolist()
    labels = df["class_id"].to_numpy(dtype="int32")

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(_decode_and_resize, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.cache()

    if shuffle:
        ds = ds.shuffle(buffer_size=len(df), seed=seed, reshuffle_each_iteration=True)

    if augment:
        ds = ds.map(_augment_defect_safe, num_parallel_calls=tf.data.AUTOTUNE)

    ds = ds.batch(batch_size)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


if __name__ == "__main__":
    report = verify_manifests()
    print("Manifest verification PASSED:")
    for split_name, info in report.items():
        print(
            f"  {split_name}: {info['count']}/{info['expected']} rows, "
            f"missing_processed={info['missing_processed']}, missing_both={info['missing_both']}"
        )

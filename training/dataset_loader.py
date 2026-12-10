"""Deterministic stratified dataset loader, .npy disk cache, and tf.data pipeline.

Dataset layout expected under ``dataset_root``:
    Training/
        glioma/
        meningioma/
        notumor/
        pituitary/
    Testing/
        glioma/
        meningioma/
        notumor/
        pituitary/

Sampling policy (seed=42 by default):
  - Sample exactly ``samples_per_class`` (1,300) images per class from ``Training/`` -> 5,200 train images.
  - Assign all remaining ``Training/`` images -> validation split (zero overlap).
  - Load all ``Testing/`` images untouched -> test split.
  - Apply clinical augmentation exclusively to the training ``tf.data.Dataset``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import keras
import numpy as np
import tensorflow as tf

from preprocessing import TARGET_IMAGE_SIZE, preprocess_mri_image

CLASS_NAMES: Tuple[str, ...] = ("glioma", "meningioma", "notumor", "pituitary")
CLASS_TO_INDEX: Dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}
VALID_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"})

SAMPLES_PER_CLASS_TRAIN: int = 1300
DEFAULT_SEED: int = 42
DEFAULT_CACHE_DIR: Path = Path(__file__).resolve().parent / "cache"


@dataclass(frozen=True)
class DatasetManifest:
    """Deterministic split manifest and per-class image counts."""

    dataset_root: str
    class_names: Tuple[str, ...]
    seed: int
    samples_per_class_train: int
    train_paths: Tuple[str, ...]
    train_labels: Tuple[int, ...]
    val_paths: Tuple[str, ...]
    val_labels: Tuple[int, ...]
    test_paths: Tuple[str, ...]
    test_labels: Tuple[int, ...]
    counts: Dict[str, Dict[str, int]]


def _collect_class_images(split_dir: Path, class_name: str) -> List[Path]:
    """Return sorted image file paths inside ``split_dir / class_name``."""
    class_dir = split_dir / class_name
    if not class_dir.is_dir():
        raise FileNotFoundError(f"Expected class directory does not exist: {class_dir}")

    files = [
        p.resolve()
        for p in class_dir.iterdir()
        if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTENSIONS
    ]
    files.sort(key=lambda p: p.name.lower())
    return files


def build_stratified_splits(
    dataset_root: str | Path,
    samples_per_class: int = SAMPLES_PER_CLASS_TRAIN,
    seed: int = DEFAULT_SEED,
    class_names: Sequence[str] = CLASS_NAMES,
) -> DatasetManifest:
    """Create deterministic train/val/test file splits with zero overlap."""
    root = Path(dataset_root).resolve()
    training_dir = root / "Training"
    testing_dir = root / "Testing"

    if not training_dir.is_dir():
        raise FileNotFoundError(f"Training directory not found: {training_dir}")
    if not testing_dir.is_dir():
        raise FileNotFoundError(f"Testing directory not found: {testing_dir}")
    if samples_per_class <= 0:
        raise ValueError(f"samples_per_class must be positive, got {samples_per_class}")

    rng = np.random.default_rng(seed)

    train_paths: List[str] = []
    train_labels: List[int] = []
    val_paths: List[str] = []
    val_labels: List[int] = []
    test_paths: List[str] = []
    test_labels: List[int] = []

    counts: Dict[str, Dict[str, int]] = {
        "train": {},
        "val": {},
        "test": {},
    }

    for class_idx, class_name in enumerate(class_names):
        train_pool = _collect_class_images(training_dir, class_name)
        if len(train_pool) < samples_per_class:
            raise ValueError(
                f"Class '{class_name}' in {training_dir} has {len(train_pool)} images, "
                f"fewer than required {samples_per_class} training samples."
            )

        perm = rng.permutation(len(train_pool))
        chosen_indices = perm[:samples_per_class]
        remaining_indices = perm[samples_per_class:]

        for idx in chosen_indices:
            train_paths.append(str(train_pool[int(idx)]))
            train_labels.append(class_idx)

        for idx in remaining_indices:
            val_paths.append(str(train_pool[int(idx)]))
            val_labels.append(class_idx)

        test_pool = _collect_class_images(testing_dir, class_name)
        for p in test_pool:
            test_paths.append(str(p))
            test_labels.append(class_idx)

        counts["train"][class_name] = len(chosen_indices)
        counts["val"][class_name] = len(remaining_indices)
        counts["test"][class_name] = len(test_pool)

    # Strict zero-overlap verification across all three splits
    train_set = set(train_paths)
    val_set = set(val_paths)
    test_set = set(test_paths)
    if not train_set.isdisjoint(val_set):
        raise AssertionError("File overlap detected between train and validation splits.")
    if not train_set.isdisjoint(test_set):
        raise AssertionError("File overlap detected between train and test splits.")
    if not val_set.isdisjoint(test_set):
        raise AssertionError("File overlap detected between validation and test splits.")

    return DatasetManifest(
        dataset_root=str(root),
        class_names=tuple(class_names),
        seed=seed,
        samples_per_class_train=samples_per_class,
        train_paths=tuple(train_paths),
        train_labels=tuple(train_labels),
        val_paths=tuple(val_paths),
        val_labels=tuple(val_labels),
        test_paths=tuple(test_paths),
        test_labels=tuple(test_labels),
        counts=counts,
    )


def _manifest_cache_key(manifest: DatasetManifest) -> str:
    """Compute a stable SHA-256 fingerprint for a dataset manifest."""
    hasher = hashlib.sha256()
    payload = {
        "dataset_root": manifest.dataset_root,
        "class_names": list(manifest.class_names),
        "seed": manifest.seed,
        "samples_per_class_train": manifest.samples_per_class_train,
        "counts": manifest.counts,
        "train_head": list(manifest.train_paths[:5]),
        "val_head": list(manifest.val_paths[:5]),
        "test_head": list(manifest.test_paths[:5]),
    }
    hasher.update(json.dumps(payload, sort_keys=True).encode("utf-8"))
    return hasher.hexdigest()[:16]


def _preprocess_split_to_memory(
    paths: Sequence[str],
    labels: Sequence[int],
    target_size: Tuple[int, int] = TARGET_IMAGE_SIZE,
) -> Tuple[np.ndarray, np.ndarray]:
    """Preprocess a split directly into in-memory float32/int32 arrays."""
    n = len(paths)
    images = np.empty((n, target_size[0], target_size[1], 3), dtype=np.float32)
    y = np.asarray(labels, dtype=np.int32)
    for idx, path in enumerate(paths):
        images[idx] = preprocess_mri_image(path, target_size=target_size)
    return images, y


def _preprocess_split_to_cache(
    paths: Sequence[str],
    labels: Sequence[int],
    x_cache_path: Path,
    y_cache_path: Path,
    target_size: Tuple[int, int] = TARGET_IMAGE_SIZE,
) -> Tuple[np.ndarray, np.ndarray]:
    """Preprocess images into a memory-mapped .npy cache and return read-only memmap."""
    n = len(paths)
    x_tmp = x_cache_path.with_suffix(".tmp.npy")
    y_tmp = y_cache_path.with_suffix(".tmp.npy")

    x_mm = np.lib.format.open_memmap(
        str(x_tmp),
        mode="w+",
        dtype=np.float32,
        shape=(n, target_size[0], target_size[1], 3),
    )
    for idx, path in enumerate(paths):
        x_mm[idx] = preprocess_mri_image(path, target_size=target_size)
    x_mm.flush()
    del x_mm

    y_arr = np.asarray(labels, dtype=np.int32)
    with y_tmp.open("wb") as f:
        np.save(f, y_arr)

    x_tmp.replace(x_cache_path)
    y_tmp.replace(y_cache_path)

    return np.load(str(x_cache_path), mmap_mode="r"), np.load(str(y_cache_path))


def load_or_build_split_arrays(
    manifest: DatasetManifest,
    cache_dir: Optional[str | Path] = DEFAULT_CACHE_DIR,
    use_cache: bool = True,
    target_size: Tuple[int, int] = TARGET_IMAGE_SIZE,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Load preprocessed (X, y) arrays for train/val/test, caching as .npy on disk."""
    splits: Dict[str, Tuple[Sequence[str], Sequence[int]]] = {
        "train": (manifest.train_paths, manifest.train_labels),
        "val": (manifest.val_paths, manifest.val_labels),
        "test": (manifest.test_paths, manifest.test_labels),
    }

    if not use_cache or cache_dir is None:
        return {
            name: _preprocess_split_to_memory(paths, labels, target_size=target_size)
            for name, (paths, labels) in splits.items()
        }

    run_cache_dir = Path(cache_dir) / _manifest_cache_key(manifest)
    run_cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_file = run_cache_dir / "manifest.json"

    result: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    all_cached = manifest_file.is_file()
    if all_cached:
        for name in splits:
            x_file = run_cache_dir / f"X_{name}.npy"
            y_file = run_cache_dir / f"y_{name}.npy"
            if not (x_file.is_file() and y_file.is_file()):
                all_cached = False
                break

    if all_cached:
        for name in splits:
            x_file = run_cache_dir / f"X_{name}.npy"
            y_file = run_cache_dir / f"y_{name}.npy"
            result[name] = (np.load(str(x_file), mmap_mode="r"), np.load(str(y_file)))
        return result

    for name, (paths, labels) in splits.items():
        x_file = run_cache_dir / f"X_{name}.npy"
        y_file = run_cache_dir / f"y_{name}.npy"
        result[name] = _preprocess_split_to_cache(
            paths,
            labels,
            x_cache_path=x_file,
            y_cache_path=y_file,
            target_size=target_size,
        )

    manifest_file.write_text(json.dumps(asdict(manifest), indent=2), encoding="utf-8")
    return result


def build_clinical_augmentation(seed: int = DEFAULT_SEED) -> keras.Sequential:
    """Build the clinical MRI augmentation pipeline for training tensors in [0.0, 1.0]."""
    return keras.Sequential(
        [
            keras.layers.RandomFlip("horizontal", seed=seed),
            keras.layers.RandomRotation(0.08, seed=seed),
            keras.layers.RandomZoom(0.10, seed=seed),
            keras.layers.RandomTranslation(0.06, 0.06, seed=seed),
            keras.layers.RandomContrast(0.10, value_range=(0.0, 1.0), seed=seed),
        ],
        name="clinical_mri_augmentation",
    )


def _close_memmap(arr: np.ndarray) -> None:
    """Close underlying mmap file handle on Windows when array is a numpy memmap."""
    mmap_obj = getattr(arr, "_mmap", None)
    if mmap_obj is not None:
        mmap_obj.close()


def make_tf_dataset(
    images: np.ndarray,
    labels: np.ndarray,
    batch_size: int = 32,
    shuffle: bool = False,
    augment: bool = False,
    seed: int = DEFAULT_SEED,
    drop_remainder: bool = False,
) -> tf.data.Dataset:
    """Create a tf.data.Dataset from (memmap or in-memory) arrays without 2GB proto limits."""
    n_samples = len(images)
    if n_samples != len(labels):
        raise ValueError(f"Mismatched images ({n_samples}) and labels ({len(labels)}).")

    image_shape = tuple(images.shape[1:])
    labels_arr = np.asarray(labels, dtype=np.int32).copy()
    memmap_path = str(images.filename) if isinstance(images, np.memmap) and images.filename else None
    in_memory_images = None if memmap_path is not None else images
    rng = np.random.default_rng(seed)

    def sample_generator():
        indices = np.arange(n_samples, dtype=np.int64)
        if shuffle:
            rng.shuffle(indices)
        if memmap_path is not None:
            arr = np.load(memmap_path, mmap_mode="r")
            try:
                for idx in indices:
                    yield np.asarray(arr[int(idx)], dtype=np.float32), np.int32(labels_arr[int(idx)])
            finally:
                _close_memmap(arr)
        else:
            for idx in indices:
                yield np.asarray(in_memory_images[int(idx)], dtype=np.float32), np.int32(labels_arr[int(idx)])

    output_signature = (
        tf.TensorSpec(shape=image_shape, dtype=tf.float32),
        tf.TensorSpec(shape=(), dtype=tf.int32),
    )

    ds = tf.data.Dataset.from_generator(sample_generator, output_signature=output_signature)
    ds = ds.batch(batch_size, drop_remainder=drop_remainder)

    if augment:
        aug_layer = build_clinical_augmentation(seed=seed)

        def _apply_aug(batch_x: tf.Tensor, batch_y: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
            augmented = aug_layer(batch_x, training=True)
            augmented = tf.clip_by_value(augmented, 0.0, 1.0)
            return augmented, batch_y

        ds = ds.map(_apply_aug, num_parallel_calls=tf.data.AUTOTUNE)

    return ds.prefetch(tf.data.AUTOTUNE)


def create_tf_datasets(
    dataset_root: str | Path,
    batch_size: int = 32,
    samples_per_class: int = SAMPLES_PER_CLASS_TRAIN,
    seed: int = DEFAULT_SEED,
    cache_dir: Optional[str | Path] = DEFAULT_CACHE_DIR,
    use_cache: bool = True,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, DatasetManifest]:
    """Load stratified splits, cache preprocessed .npy tensors, and build tf.data pipelines.

    Clinical augmentation is applied strictly to ``train_ds`` only.
    """
    manifest = build_stratified_splits(
        dataset_root=dataset_root,
        samples_per_class=samples_per_class,
        seed=seed,
    )
    arrays = load_or_build_split_arrays(
        manifest=manifest,
        cache_dir=cache_dir,
        use_cache=use_cache,
    )

    train_x, train_y = arrays["train"]
    val_x, val_y = arrays["val"]
    test_x, test_y = arrays["test"]

    train_ds = make_tf_dataset(
        train_x,
        train_y,
        batch_size=batch_size,
        shuffle=True,
        augment=True,
        seed=seed,
    )
    val_ds = make_tf_dataset(
        val_x,
        val_y,
        batch_size=batch_size,
        shuffle=False,
        augment=False,
        seed=seed,
    )
    test_ds = make_tf_dataset(
        test_x,
        test_y,
        batch_size=batch_size,
        shuffle=False,
        augment=False,
        seed=seed,
    )
    for x_arr, _ in arrays.values():
        _close_memmap(x_arr)
    return train_ds, val_ds, test_ds, manifest

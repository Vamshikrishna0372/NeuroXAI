"""Automated Phase 1 verification for NeuroXAI preprocessing & data pipeline.

Usage:
    python training/verify_phase1.py
    python training/verify_phase1.py --dataset "C:/path/to/BrainTumorMRI"
"""

from __future__ import annotations

import argparse
import gc
import sys
import tempfile
from pathlib import Path
from typing import Dict

import cv2
import numpy as np
import tensorflow as tf

TRAINING_DIR = Path(__file__).resolve().parent
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from dataset_loader import (  # noqa: E402
    CLASS_NAMES,
    DEFAULT_SEED,
    SAMPLES_PER_CLASS_TRAIN,
    build_stratified_splits,
    create_tf_datasets,
    load_or_build_split_arrays,
)
from preprocessing import (  # noqa: E402
    apply_mri_artifact,
    preprocess_mri_image,
    preprocess_with_stages,
)

# Exact Kaggle Brain MRI dataset class counts
SYNTHETIC_TRAIN_COUNTS: Dict[str, int] = {
    "glioma": 1321,
    "meningioma": 1339,
    "notumor": 1595,
    "pituitary": 1457,
}
SYNTHETIC_TEST_COUNTS: Dict[str, int] = {
    "glioma": 300,
    "meningioma": 306,
    "notumor": 405,
    "pituitary": 300,
}


def _make_synthetic_mri_png_bytes(seed: int = 0) -> bytes:
    """Create a realistic synthetic grayscale MRI phantom encoded as PNG bytes."""
    rng = np.random.default_rng(seed)
    yy, xx = np.ogrid[:96, :96]
    center = (48, 48)
    skull = ((yy - center[0]) ** 2 + (xx - center[1]) ** 2) <= 36**2
    lesion = ((yy - 38) ** 2 + (xx - 54) ** 2) <= 9**2
    img = np.full((96, 96), 12, dtype=np.uint8)
    img[skull] = 115
    img[lesion] = 215
    noise = rng.integers(-10, 11, size=(96, 96), endpoint=True)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    ok, encoded = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("Failed to encode synthetic PNG image.")
    return encoded.tobytes()


def _populate_synthetic_dataset(
    root: Path,
    train_counts: Dict[str, int],
    test_counts: Dict[str, int],
) -> None:
    """Populate Training/ and Testing/ folders with synthetic MRI PNG images."""
    base_variants = [_make_synthetic_mri_png_bytes(seed=i) for i in range(4)]
    for split_name, counts in (("Training", train_counts), ("Testing", test_counts)):
        for cls_idx, cls_name in enumerate(CLASS_NAMES):
            cls_dir = root / split_name / cls_name
            cls_dir.mkdir(parents=True, exist_ok=True)
            payload = base_variants[cls_idx]
            for i in range(counts[cls_name]):
                (cls_dir / f"{cls_name}_{i:04d}.png").write_bytes(payload)


def verify_preprocessing() -> None:
    """Verify 4-stage preprocessing outputs, edge cases, and artifact perturbations."""
    rng = np.random.default_rng(DEFAULT_SEED)
    gray_sample = rng.integers(10, 240, size=(180, 210), dtype=np.uint8)
    rgb_sample = np.stack([gray_sample, gray_sample, gray_sample], axis=-1)
    flat_sample = np.full((128, 128), 42, dtype=np.uint8)

    for label, sample in (("gray", gray_sample), ("rgb", rgb_sample), ("flat", flat_sample)):
        stages = preprocess_with_stages(sample)
        expected_keys = {"original", "resized", "denoised", "clahe", "tensor"}
        assert set(stages.keys()) == expected_keys, f"Unexpected stage keys for {label}: {stages.keys()}"

        for stage_name in ("original", "resized", "denoised", "clahe"):
            stage_img = stages[stage_name]
            assert isinstance(stage_img, np.ndarray)
            assert stage_img.dtype == np.uint8, f"{stage_name} dtype was {stage_img.dtype}"
            assert stage_img.ndim == 2, f"{stage_name} ndim was {stage_img.ndim}"
            if stage_name != "original":
                assert stage_img.shape == (224, 224), f"{stage_name} shape was {stage_img.shape}"

        tensor = stages["tensor"]
        direct_tensor = preprocess_mri_image(sample)
        assert np.array_equal(tensor, direct_tensor), "preprocess_mri_image diverged from preprocess_with_stages"
        assert tensor.shape == (224, 224, 3), f"Tensor shape {tensor.shape} != (224, 224, 3)"
        assert tensor.dtype == np.float32, f"Tensor dtype {tensor.dtype} != float32"
        assert np.all(np.isfinite(tensor)), f"Non-finite values in tensor for {label}"
        assert float(tensor.min()) >= 0.0 and float(tensor.max()) <= 1.0, (
            f"Tensor range out of [0, 1] for {label}: [{tensor.min()}, {tensor.max()}]"
        )
        if label != "flat":
            assert np.isclose(float(tensor.min()), 0.0, atol=1e-6)
            assert np.isclose(float(tensor.max()), 1.0, atol=1e-6)

    # Verify artifact generator (2D uint8 and 3D uint8)
    base_2d = preprocess_with_stages(gray_sample)["clahe"]
    unchanged = apply_mri_artifact(base_2d, noise_level=0.0, blur_level=0.0, motion_level=0.0)
    assert np.array_equal(unchanged, base_2d), "Zero-artifact call altered input image"

    for name, kwargs in (
        ("noise", {"noise_level": 0.4, "seed": 42}),
        ("blur", {"blur_level": 0.6}),
        ("motion", {"motion_level": 0.7}),
        ("combined", {"noise_level": 0.3, "blur_level": 0.4, "motion_level": 0.5, "seed": 42}),
    ):
        degraded = apply_mri_artifact(base_2d, **kwargs)
        assert degraded.shape == base_2d.shape, f"{name} changed shape"
        assert degraded.dtype == np.uint8, f"{name} changed dtype to {degraded.dtype}"
        diff = float(np.mean(np.abs(degraded.astype(np.float32) - base_2d.astype(np.float32))))
        assert diff > 0.5, f"{name} perturbation produced negligible change (diff={diff})"

    print("[PASS] 4-stage MRI preprocessing and artifact perturbation assertions passed.")


def verify_splits_and_pipeline(
    dataset_root: Path,
    samples_per_class: int = SAMPLES_PER_CLASS_TRAIN,
    expected_val_total: int = 512,
    expected_test_total: int = 1311,
    run_cache_and_tf: bool = True,
) -> None:
    """Verify deterministic splits, zero overlap, .npy caching, and tf.data pipelines."""
    manifest_a = build_stratified_splits(
        dataset_root=dataset_root,
        samples_per_class=samples_per_class,
        seed=DEFAULT_SEED,
    )
    manifest_b = build_stratified_splits(
        dataset_root=dataset_root,
        samples_per_class=samples_per_class,
        seed=DEFAULT_SEED,
    )

    assert manifest_a.train_paths == manifest_b.train_paths, "Train split is not deterministic!"
    assert manifest_a.val_paths == manifest_b.val_paths, "Val split is not deterministic!"
    assert manifest_a.test_paths == manifest_b.test_paths, "Test split is not deterministic!"

    for cls_name in CLASS_NAMES:
        assert manifest_a.counts["train"][cls_name] == samples_per_class, (
            f"Expected {samples_per_class} train images for {cls_name}, got {manifest_a.counts['train'][cls_name]}"
        )

    assert len(manifest_a.train_paths) == samples_per_class * len(CLASS_NAMES)
    assert len(manifest_a.val_paths) == expected_val_total, (
        f"Expected {expected_val_total} val images, got {len(manifest_a.val_paths)}"
    )
    assert len(manifest_a.test_paths) == expected_test_total, (
        f"Expected {expected_test_total} test images, got {len(manifest_a.test_paths)}"
    )

    train_set = set(manifest_a.train_paths)
    val_set = set(manifest_a.val_paths)
    test_set = set(manifest_a.test_paths)
    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
    assert val_set.isdisjoint(test_set)

    print(
        f"[PASS] Stratified splits verified: train={len(manifest_a.train_paths)} "
        f"({samples_per_class}/class), val={len(manifest_a.val_paths)}, "
        f"test={len(manifest_a.test_paths)}, overlap=0."
    )

    if not run_cache_and_tf:
        return

    with tempfile.TemporaryDirectory(prefix="neuroxai_cache_") as cache_tmp:
        cache_dir = Path(cache_tmp)
        # First pass builds .npy cache; second pass reloads from cache
        arrays_first = load_or_build_split_arrays(manifest_a, cache_dir=cache_dir, use_cache=True)
        arrays_second = load_or_build_split_arrays(manifest_a, cache_dir=cache_dir, use_cache=True)

        for split_name in ("train", "val", "test"):
            x1, y1 = arrays_first[split_name]
            x2, y2 = arrays_second[split_name]
            assert x1.shape[1:] == (224, 224, 3) and x1.dtype == np.float32
            assert y1.dtype == np.int32 and len(x1) == len(y1)
            assert np.array_equal(x1[:2], x2[:2]), f"Cache reload mismatch for {split_name}"
            assert np.all(np.isfinite(x1[:4]))
            assert float(x1[:4].min()) >= 0.0 and float(x1[:4].max()) <= 1.0

        train_ds, val_ds, test_ds, _ = create_tf_datasets(
            dataset_root=dataset_root,
            batch_size=8,
            samples_per_class=samples_per_class,
            seed=DEFAULT_SEED,
            cache_dir=cache_dir,
            use_cache=True,
        )

        # Verify train_ds yields augmented valid float32 tensors in [0.0, 1.0]
        train_batches = list(train_ds)
        train_batch_x, train_batch_y = train_batches[0]
        assert train_batch_x.dtype == tf.float32
        assert tuple(train_batch_x.shape[1:]) == (224, 224, 3)
        assert float(tf.reduce_min(train_batch_x)) >= 0.0
        assert float(tf.reduce_max(train_batch_x)) <= 1.0
        assert train_batch_y.dtype == tf.int32

        # Verify val_ds and test_ds are unaugmented (exact match with cached arrays)
        val_batches = list(val_ds)
        val_batch_x, val_batch_y = val_batches[0]
        val_x_arr, val_y_arr = arrays_second["val"]
        n_val_check = int(val_batch_x.shape[0])
        assert np.allclose(val_batch_x.numpy(), val_x_arr[:n_val_check], atol=1e-6), (
            "Validation dataset appears augmented or altered!"
        )
        assert np.array_equal(val_batch_y.numpy(), val_y_arr[:n_val_check])

        test_batches = list(test_ds)
        test_batch_x, test_batch_y = test_batches[0]
        test_x_arr, test_y_arr = arrays_second["test"]
        n_test_check = int(test_batch_x.shape[0])
        assert np.allclose(test_batch_x.numpy(), test_x_arr[:n_test_check], atol=1e-6), (
            "Test dataset appears augmented or altered!"
        )
        assert np.array_equal(test_batch_y.numpy(), test_y_arr[:n_test_check])

        # Release memmap handles on Windows before TemporaryDirectory cleanup
        def _close_memmaps(mapping):
            for x_arr, _ in mapping.values():
                mmap_obj = getattr(x_arr, "_mmap", None)
                if mmap_obj is not None:
                    mmap_obj.close()

        del train_ds, val_ds, test_ds, train_batches, val_batches, test_batches
        del train_batch_x, train_batch_y, val_batch_x, val_batch_y, test_batch_x, test_batch_y
        _close_memmaps(arrays_first)
        _close_memmaps(arrays_second)
        del arrays_first, arrays_second, val_x_arr, val_y_arr, test_x_arr, test_y_arr
        gc.collect()

        print("[PASS] .npy disk caching and tf.data pipeline (train-only augmentation) verified.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify NeuroXAI Phase 1 data pipeline.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Optional path to real Brain MRI dataset root containing Training/ and Testing/.",
    )
    args = parser.parse_args()

    verify_preprocessing()

    # 1. Exact 7,023-file synthetic fixture (5,200 train = 1,300/class, 512 val, 1,311 test)
    with tempfile.TemporaryDirectory(prefix="neuroxai_full_fixture_") as tmp_dir:
        fixture_root = Path(tmp_dir)
        _populate_synthetic_dataset(
            fixture_root,
            train_counts=SYNTHETIC_TRAIN_COUNTS,
            test_counts=SYNTHETIC_TEST_COUNTS,
        )
        verify_splits_and_pipeline(
            dataset_root=fixture_root,
            samples_per_class=SAMPLES_PER_CLASS_TRAIN,
            expected_val_total=512,
            expected_test_total=1311,
            run_cache_and_tf=False,
        )

    # 2. End-to-end .npy caching + tf.data augmentation pipeline fixture
    with tempfile.TemporaryDirectory(prefix="neuroxai_tf_fixture_") as tmp_dir:
        small_root = Path(tmp_dir)
        _populate_synthetic_dataset(
            small_root,
            train_counts={c: 12 for c in CLASS_NAMES},
            test_counts={c: 4 for c in CLASS_NAMES},
        )
        verify_splits_and_pipeline(
            dataset_root=small_root,
            samples_per_class=8,
            expected_val_total=16,
            expected_test_total=16,
            run_cache_and_tf=True,
        )

    # 3. Optional real dataset path check if provided via --dataset
    if args.dataset is not None:
        verify_splits_and_pipeline(
            dataset_root=args.dataset,
            samples_per_class=SAMPLES_PER_CLASS_TRAIN,
            expected_val_total=512,
            expected_test_total=1311,
            run_cache_and_tf=True,
        )

    print("VERDICT: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

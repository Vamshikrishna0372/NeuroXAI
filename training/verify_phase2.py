"""Automated Phase 2 verification for NeuroXAI hybrid model, GWO, and artifact export.

Usage:
    python training/verify_phase2.py
"""

from __future__ import annotations

import gc
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict

import cv2
import keras
import numpy as np

TRAINING_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TRAINING_DIR.parent
BACKEND_ARTIFACTS_DIR = (PROJECT_ROOT / "backend" / "artifacts").resolve()

if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from dataset_loader import CLASS_NAMES  # noqa: E402
from gwo_selector import load_gwo_artifacts  # noqa: E402
from model import build_feature_extractor, extract_features_batched  # noqa: E402
from train import DEFAULT_OUTPUT_DIR  # noqa: E402


def _make_class_phantom(cls_idx: int, variant: int) -> bytes:
    """Create class-distinct synthetic MRI PNG phantoms for smoke training."""
    rng = np.random.default_rng(cls_idx * 100 + variant)
    yy, xx = np.ogrid[:96, :96]
    img = np.full((96, 96), 10, dtype=np.uint8)
    skull = ((yy - 48) ** 2 + (xx - 48) ** 2) <= 36**2
    img[skull] = 105

    centers = [(34, 34), (34, 62), (48, 48), (62, 48)]
    cy, cx = centers[cls_idx]
    if cls_idx != 2:  # notumor has no bright lesion
        lesion = ((yy - cy) ** 2 + (xx - cx) ** 2) <= 8**2
        img[lesion] = 220

    noise = rng.integers(-8, 9, size=(96, 96), endpoint=True)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("Failed to encode synthetic phantom PNG.")
    return buf.tobytes()


def _populate_synthetic_dataset(root: Path, train_total_per_class: int = 6, test_per_class: int = 3) -> None:
    for split_name, count in (("Training", train_total_per_class), ("Testing", test_per_class)):
        for cls_idx, cls_name in enumerate(CLASS_NAMES):
            cls_dir = root / split_name / cls_name
            cls_dir.mkdir(parents=True, exist_ok=True)
            for i in range(count):
                (cls_dir / f"{cls_name}_{i:03d}.png").write_bytes(_make_class_phantom(cls_idx, i))


def _assert_no_nonfinite(obj: Any, path: str = "root") -> None:
    """Recursively assert a decoded JSON structure contains zero NaNs or Infs."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nonfinite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            _assert_no_nonfinite(v, f"{path}[{idx}]")
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        assert math.isfinite(float(obj)), f"Non-finite number at {path}: {obj}"


def _validate_benchmarks_schema(benchmarks: Dict[str, Any], expected_gwo_iters: int) -> None:
    required_top_keys = {
        "model_name",
        "created_at",
        "seed",
        "class_names",
        "dataset_splits",
        "training_history",
        "gwo_optimization",
        "baseline_hybrid",
        "hybrid_gwo",
        "model_comparison",
        "artifact_robustness",
    }
    missing = required_top_keys - set(benchmarks.keys())
    assert not missing, f"Missing keys in benchmarks.json: {missing}"
    _assert_no_nonfinite(benchmarks)

    assert benchmarks["class_names"] == list(CLASS_NAMES)
    assert len(benchmarks["gwo_optimization"]["convergence_history"]) == expected_gwo_iters
    assert 1 <= benchmarks["gwo_optimization"]["selected_features"] < 512

    for branch_key in ("baseline_hybrid", "hybrid_gwo"):
        branch = benchmarks[branch_key]
        cm = branch["confusion_matrix"]
        assert len(cm) == 4 and all(len(row) == 4 for row in cm), f"Invalid 4x4 CM in {branch_key}"
        assert set(branch["per_class"].keys()) == set(CLASS_NAMES)
        assert 0.0 <= branch["test_accuracy"] <= 1.0
        assert 0.0 <= branch["macro_roc_auc"] <= 1.0

    assert len(benchmarks["model_comparison"]) == 2
    assert len(benchmarks["artifact_robustness"]) == 4


def main() -> int:
    # 1. Verify default export target resolves cleanly to NeuroXAI/backend/artifacts
    assert DEFAULT_OUTPUT_DIR.resolve() == BACKEND_ARTIFACTS_DIR, (
        f"Unexpected DEFAULT_OUTPUT_DIR: {DEFAULT_OUTPUT_DIR} != {BACKEND_ARTIFACTS_DIR}"
    )
    assert BACKEND_ARTIFACTS_DIR.is_dir(), f"Missing {BACKEND_ARTIFACTS_DIR}"
    probe_file = BACKEND_ARTIFACTS_DIR / ".write_probe"
    probe_file.write_text("ok", encoding="utf-8")
    probe_file.unlink()
    print(f"[PASS] Export pipeline target verified: {BACKEND_ARTIFACTS_DIR}")

    with tempfile.TemporaryDirectory(prefix="neuroxai_phase2_") as tmp:
        tmp_path = Path(tmp)
        dataset_dir = tmp_path / "dataset"
        out_dir = tmp_path / "artifacts"
        _populate_synthetic_dataset(dataset_dir, train_total_per_class=6, test_per_class=3)

        # 2. Execute training/train.py CLI end-to-end
        cmd = [
            sys.executable,
            str(TRAINING_DIR / "train.py"),
            "--dataset",
            str(dataset_dir),
            "--train-per-class",
            "4",
            "--epochs",
            "1",
            "--batch-size",
            "4",
            "--gwo-iters",
            "3",
            "--gwo-wolves",
            "4",
            "--weights",
            "none",
            "--no-cache",
            "--output-dir",
            str(out_dir),
        ]
        proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True)
        if proc.returncode != 0:
            print("STDOUT:\n", proc.stdout)
            print("STDERR:\n", proc.stderr)
            raise RuntimeError(f"train.py failed with exit code {proc.returncode}")
        print("[PASS] train.py CLI completed end-to-end.")

        # 3. Verify exported artifacts exist and reload cleanly
        keras_path = out_dir / "brain_hybrid_model.keras"
        mask_path = out_dir / "gwo_mask.npy"
        clf_path = out_dir / "gwo_classifier.pkl"
        bench_path = out_dir / "benchmarks.json"
        for artifact in (keras_path, mask_path, clf_path, bench_path):
            assert artifact.is_file() and artifact.stat().st_size > 0, f"Missing/empty artifact: {artifact}"

        reloaded_model = keras.models.load_model(str(keras_path))
        # Confirm Phase 3 Grad-CAM target layer is directly reachable
        top_act = reloaded_model.get_layer("top_activation")
        assert len(top_act.output.shape) == 4, f"Unexpected top_activation shape: {top_act.output.shape}"

        sample_batch = np.random.default_rng(42).uniform(0.0, 1.0, size=(5, 224, 224, 3)).astype(np.float32)
        probs = reloaded_model(sample_batch, training=False).numpy()
        assert probs.shape == (5, 4), f"Unexpected prediction shape: {probs.shape}"
        assert np.all(np.isfinite(probs))
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5), f"Probabilities do not sum to 1: {probs.sum(axis=1)}"
        print("[PASS] Reloaded brain_hybrid_model.keras predicts valid (N, 4) probabilities & exposes top_activation.")

        extractor = build_feature_extractor(reloaded_model)
        features = extract_features_batched(extractor, sample_batch, batch_size=2)
        assert features.shape == (5, 512) and features.dtype == np.float32
        assert np.all(np.isfinite(features))
        print("[PASS] Feature extractor produces finite (N, 512) fusion_features embeddings.")

        gwo_mask, gwo_clf = load_gwo_artifacts(out_dir)
        assert gwo_mask.shape == (512,) and gwo_mask.dtype == bool
        selected_count = int(gwo_mask.sum())
        assert 1 <= selected_count < 512, f"Expected compact subset in [1, 511], got {selected_count}"

        gwo_probs = gwo_clf.predict_proba(features[:, gwo_mask])
        assert gwo_probs.shape == (5, 4)
        assert np.all(np.isfinite(gwo_probs))
        assert np.allclose(gwo_probs.sum(axis=1), 1.0, atol=1e-5)
        print(f"[PASS] GWO mask ({selected_count}/512 features) & classifier predict valid probabilities.")

        benchmarks = json.loads(bench_path.read_text(encoding="utf-8"))
        _validate_benchmarks_schema(benchmarks, expected_gwo_iters=3)
        print("[PASS] benchmarks.json schema validated with zero NaNs/Infs.")

        # 4. Also verify standalone evaluate.py CLI on exported artifacts
        eval_cmd = [
            sys.executable,
            str(TRAINING_DIR / "evaluate.py"),
            "--dataset",
            str(dataset_dir),
            "--artifacts-dir",
            str(out_dir),
            "--train-per-class",
            "4",
            "--batch-size",
            "4",
            "--no-cache",
        ]
        eval_proc = subprocess.run(eval_cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True)
        if eval_proc.returncode != 0:
            print("EVAL STDOUT:\n", eval_proc.stdout)
            print("EVAL STDERR:\n", eval_proc.stderr)
            raise RuntimeError(f"evaluate.py failed with exit code {eval_proc.returncode}")
        print("[PASS] evaluate.py standalone CLI verified.")

        del reloaded_model, extractor
        keras.backend.clear_session()
        gc.collect()

    print("VERDICT: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

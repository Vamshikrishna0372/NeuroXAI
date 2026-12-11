"""Evaluation and benchmark exporter for NeuroXAI Baseline Hybrid vs. Hybrid + GWO.

Computes clean test accuracy, per-class Precision/Recall/F1, Macro ROC-AUC (OvR),
4x4 confusion matrix, and controlled MRI artifact robustness (Gaussian noise,
scanner blur, motion blur) and writes ``benchmarks.json`` to ``output_dir``.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import keras
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from dataset_loader import (
    CLASS_NAMES,
    DEFAULT_SEED,
    DatasetManifest,
    SAMPLES_PER_CLASS_TRAIN,
    build_stratified_splits,
    load_or_build_split_arrays,
)
from gwo_selector import GWOResult, load_gwo_artifacts
from model import build_feature_extractor, extract_features_batched
from preprocessing import apply_mri_artifact, preprocess_mri_image

STRESS_TEST_CONDITIONS: Tuple[Dict[str, Any], ...] = (
    {
        "key": "clean",
        "condition": "Clean MRI",
        "noise_level": 0.0,
        "blur_level": 0.0,
        "motion_level": 0.0,
    },
    {
        "key": "gaussian_noise",
        "condition": "Gaussian Noise (0.35)",
        "noise_level": 0.35,
        "blur_level": 0.0,
        "motion_level": 0.0,
    },
    {
        "key": "scanner_blur",
        "condition": "Scanner Blur (0.45)",
        "noise_level": 0.0,
        "blur_level": 0.45,
        "motion_level": 0.0,
    },
    {
        "key": "motion_blur",
        "condition": "Motion Blur (0.50)",
        "noise_level": 0.0,
        "blur_level": 0.0,
        "motion_level": 0.50,
    },
)


def _sanitize_json(value: Any) -> Any:
    """Recursively convert NumPy types and validate finite floats for JSON export."""
    if isinstance(value, dict):
        return {str(k): _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_sanitize_json(v) for v in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        num = float(value)
        if not math.isfinite(num):
            raise ValueError(f"Non-finite float encountered during JSON export: {num}")
        return num
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def _predict_hybrid_proba_batched(
    hybrid_model: keras.Model,
    images: np.ndarray,
    batch_size: int = 16,
) -> np.ndarray:
    """Predict (N, C) softmax probabilities batch-wise to keep memory bounded."""
    n_samples = len(images)
    num_classes = int(hybrid_model.output_shape[-1])
    probs = np.empty((n_samples, num_classes), dtype=np.float32)
    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        batch = np.asarray(images[start:end], dtype=np.float32)
        probs[start:end] = hybrid_model(batch, training=False).numpy().astype(np.float32)
    return probs


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: Sequence[str] = CLASS_NAMES,
) -> Dict[str, Any]:
    """Compute accuracy, macro/per-class PRF1, Macro OvR ROC-AUC, and confusion matrix."""
    y_true_arr = np.asarray(y_true, dtype=np.int32)
    y_prob_arr = np.asarray(y_prob, dtype=np.float64)
    y_pred = np.argmax(y_prob_arr, axis=1)
    labels = list(range(len(class_names)))

    acc = float(accuracy_score(y_true_arr, y_pred))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true_arr,
        y_pred,
        labels=labels,
        zero_division=0,
    )
    cm = confusion_matrix(y_true_arr, y_pred, labels=labels)

    # Normalize probabilities defensively before ROC-AUC
    row_sums = y_prob_arr.sum(axis=1, keepdims=True)
    safe_probs = np.where(row_sums > 0.0, y_prob_arr / np.maximum(row_sums, 1e-12), 1.0 / len(class_names))

    macro_roc_auc: Optional[float]
    if len(np.unique(y_true_arr)) == len(class_names):
        try:
            macro_roc_auc = float(
                roc_auc_score(
                    y_true_arr,
                    safe_probs,
                    multi_class="ovr",
                    average="macro",
                    labels=labels,
                )
            )
        except ValueError:
            macro_roc_auc = None
    else:
        macro_roc_auc = None

    cm_total = int(cm.sum())
    per_class: Dict[str, Dict[str, Any]] = {}
    for idx, cls_name in enumerate(class_names):
        tp = int(cm[idx, idx])
        fn = int(cm[idx, :].sum() - tp)
        fp = int(cm[:, idx].sum() - tp)
        tn = max(cm_total - tp - fn - fp, 0)
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

        cls_roc_auc: Optional[float] = None
        binary_true = (y_true_arr == idx).astype(np.int32)
        if np.unique(binary_true).size == 2:
            try:
                cls_roc_auc = float(roc_auc_score(binary_true, safe_probs[:, idx]))
            except ValueError:
                cls_roc_auc = None

        entry: Dict[str, Any] = {
            "precision": round(float(precision[idx]), 6),
            "recall": round(float(recall[idx]), 6),
            "specificity": round(float(specificity), 6),
            "f1_score": round(float(f1[idx]), 6),
            "support": int(support[idx]),
        }
        if cls_roc_auc is not None:
            entry["roc_auc"] = round(cls_roc_auc, 6)
        per_class[cls_name] = entry

    return {
        "test_accuracy": round(acc, 6),
        "macro_precision": round(float(np.mean(precision)), 6),
        "macro_recall": round(float(np.mean(recall)), 6),
        "macro_f1": round(float(np.mean(f1)), 6),
        "macro_roc_auc": round(macro_roc_auc, 6) if macro_roc_auc is not None else 0.0,
        "roc_auc_computed": macro_roc_auc is not None,
        "per_class": per_class,
        "confusion_matrix": cm.astype(int).tolist(),
    }


def _apply_stress_to_batch(
    batch_x: np.ndarray,
    noise_level: float,
    blur_level: float,
    motion_level: float,
    seed: int,
) -> np.ndarray:
    """Apply controlled artifact degradation and re-run 4-stage MRI preprocessing."""
    degraded_batch = np.empty_like(batch_x, dtype=np.float32)
    for idx in range(len(batch_x)):
        gray_u8 = np.clip(np.rint(batch_x[idx, :, :, 0] * 255.0), 0.0, 255.0).astype(np.uint8)
        corrupted_u8 = apply_mri_artifact(
            gray_u8,
            noise_level=noise_level,
            blur_level=blur_level,
            motion_level=motion_level,
            seed=seed + idx,
        )
        degraded_batch[idx] = preprocess_mri_image(corrupted_u8)
    return degraded_batch


def evaluate_artifact_robustness(
    hybrid_model: keras.Model,
    feature_extractor: keras.Model,
    gwo_mask: np.ndarray,
    gwo_classifier: Pipeline,
    test_x: np.ndarray,
    test_y: np.ndarray,
    batch_size: int = 16,
    seed: int = DEFAULT_SEED,
    baseline_clean_acc: Optional[float] = None,
    gwo_clean_acc: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Evaluate Baseline Hybrid and Hybrid + GWO under MRI artifact perturbations."""
    n_samples = len(test_x)
    y_true = np.asarray(test_y, dtype=np.int32)
    results: List[Dict[str, Any]] = []

    for cond in STRESS_TEST_CONDITIONS:
        if cond["key"] == "clean" and baseline_clean_acc is not None and gwo_clean_acc is not None:
            b_acc = float(baseline_clean_acc)
            g_acc = float(gwo_clean_acc)
        else:
            b_preds: List[int] = []
            g_preds: List[int] = []
            for start in range(0, n_samples, batch_size):
                end = min(start + batch_size, n_samples)
                clean_slice = np.asarray(test_x[start:end], dtype=np.float32)
                if cond["key"] == "clean":
                    eval_slice = clean_slice
                else:
                    eval_slice = _apply_stress_to_batch(
                        clean_slice,
                        noise_level=cond["noise_level"],
                        blur_level=cond["blur_level"],
                        motion_level=cond["motion_level"],
                        seed=seed + start,
                    )

                b_prob = hybrid_model(eval_slice, training=False).numpy()
                b_preds.extend(np.argmax(b_prob, axis=1).tolist())

                feats = feature_extractor(eval_slice, training=False).numpy()
                g_prob = gwo_classifier.predict_proba(feats[:, gwo_mask])
                g_preds.extend(np.argmax(g_prob, axis=1).tolist())

            b_acc = float(accuracy_score(y_true, np.asarray(b_preds, dtype=np.int32)))
            g_acc = float(accuracy_score(y_true, np.asarray(g_preds, dtype=np.int32)))

        results.append(
            {
                "key": cond["key"],
                "condition": cond["condition"],
                "noise_level": cond["noise_level"],
                "blur_level": cond["blur_level"],
                "motion_level": cond["motion_level"],
                "baseline_accuracy": round(b_acc, 6),
                "gwo_accuracy": round(g_acc, 6),
            }
        )

    return results


def evaluate_and_export_benchmarks(
    hybrid_model: keras.Model,
    feature_extractor: keras.Model,
    gwo_result: GWOResult,
    manifest: DatasetManifest,
    test_x: np.ndarray,
    test_y: np.ndarray,
    test_features: np.ndarray,
    training_history: Dict[str, List[float]],
    output_dir: str | Path,
    batch_size: int = 16,
    seed: int = DEFAULT_SEED,
    n_wolves: int = 12,
    max_iter: int = 20,
) -> Dict[str, Any]:
    """Compute all test metrics + robustness curves and save ``benchmarks.json``."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    baseline_probs = _predict_hybrid_proba_batched(hybrid_model, test_x, batch_size=batch_size)
    baseline_metrics = compute_classification_metrics(
        y_true=test_y,
        y_prob=baseline_probs,
        class_names=manifest.class_names,
    )

    gwo_probs = gwo_result.classifier.predict_proba(test_features[:, gwo_result.mask])
    gwo_metrics = compute_classification_metrics(
        y_true=test_y,
        y_prob=gwo_probs,
        class_names=manifest.class_names,
    )

    robustness = evaluate_artifact_robustness(
        hybrid_model=hybrid_model,
        feature_extractor=feature_extractor,
        gwo_mask=gwo_result.mask,
        gwo_classifier=gwo_result.classifier,
        test_x=test_x,
        test_y=test_y,
        batch_size=batch_size,
        seed=seed,
        baseline_clean_acc=baseline_metrics["test_accuracy"],
        gwo_clean_acc=gwo_metrics["test_accuracy"],
    )

    epochs_ran = len(training_history.get("loss", []))
    formatted_history = {
        "epochs": list(range(1, epochs_ran + 1)),
        "train_accuracy": [round(float(v), 6) for v in training_history.get("accuracy", [])],
        "val_accuracy": [round(float(v), 6) for v in training_history.get("val_accuracy", [])],
        "train_loss": [round(float(v), 6) for v in training_history.get("loss", [])],
        "val_loss": [round(float(v), 6) for v in training_history.get("val_loss", [])],
    }

    reduction_pct = (
        1.0 - (gwo_result.selected_count / float(gwo_result.total_features))
    ) * 100.0

    benchmarks: Dict[str, Any] = {
        "model_name": "NeuroXAI Hybrid EfficientNet-B0 + ViT + Attention Fusion + GWO",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "class_names": list(manifest.class_names),
        "dataset_splits": {
            "train": {
                "total": len(manifest.train_paths),
                "per_class": manifest.counts["train"],
                "samples_per_class_target": manifest.samples_per_class_train,
            },
            "val": {
                "total": len(manifest.val_paths),
                "per_class": manifest.counts["val"],
            },
            "test": {
                "total": len(manifest.test_paths),
                "per_class": manifest.counts["test"],
            },
        },
        "training_history": formatted_history,
        "gwo_optimization": {
            "n_wolves": n_wolves,
            "max_iter": max_iter,
            "total_features": gwo_result.total_features,
            "selected_features": gwo_result.selected_count,
            "reduction_percent": round(float(reduction_pct), 2),
            "best_fitness": round(float(gwo_result.best_fitness), 6),
            "val_accuracy": round(float(gwo_result.val_accuracy), 6),
            "convergence_history": gwo_result.convergence_history,
        },
        "baseline_hybrid": baseline_metrics,
        "hybrid_gwo": gwo_metrics,
        "model_comparison": [
            {
                "model": "Baseline Hybrid (512-D)",
                "feature_dim": gwo_result.total_features,
                "test_accuracy": baseline_metrics["test_accuracy"],
                "macro_f1": baseline_metrics["macro_f1"],
                "macro_roc_auc": baseline_metrics["macro_roc_auc"],
            },
            {
                "model": f"Hybrid + GWO ({gwo_result.selected_count}-D)",
                "feature_dim": gwo_result.selected_count,
                "test_accuracy": gwo_metrics["test_accuracy"],
                "macro_f1": gwo_metrics["macro_f1"],
                "macro_roc_auc": gwo_metrics["macro_roc_auc"],
            },
        ],
        "artifact_robustness": robustness,
    }

    sanitized = _sanitize_json(benchmarks)
    benchmarks_path = out_dir / "benchmarks.json"
    benchmarks_path.write_text(json.dumps(sanitized, indent=2), encoding="utf-8")
    return sanitized


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate exported NeuroXAI models on Testing/.")
    parser.add_argument("--dataset", type=Path, required=True, help="Dataset root containing Training/ and Testing/.")
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "backend" / "artifacts",
        help="Directory containing brain_hybrid_model.keras, gwo_mask.npy, gwo_classifier.pkl.",
    )
    parser.add_argument("--train-per-class", type=int, default=SAMPLES_PER_CLASS_TRAIN)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--no-cache", action="store_true", help="Disable .npy disk caching.")
    args = parser.parse_args()

    manifest = build_stratified_splits(
        dataset_root=args.dataset,
        samples_per_class=args.train_per_class,
        seed=args.seed,
    )
    arrays = load_or_build_split_arrays(manifest=manifest, use_cache=not args.no_cache)
    test_x, test_y = arrays["test"]

    hybrid_model = keras.models.load_model(str(args.artifacts_dir / "brain_hybrid_model.keras"))
    feature_extractor = build_feature_extractor(hybrid_model)
    gwo_mask, gwo_classifier = load_gwo_artifacts(args.artifacts_dir)
    test_features = extract_features_batched(feature_extractor, test_x, batch_size=args.batch_size)

    gwo_result = GWOResult(
        mask=gwo_mask,
        selected_count=int(gwo_mask.sum()),
        total_features=int(len(gwo_mask)),
        best_fitness=0.0,
        val_accuracy=0.0,
        classifier=gwo_classifier,
        convergence_history=[],
    )

    benchmarks = evaluate_and_export_benchmarks(
        hybrid_model=hybrid_model,
        feature_extractor=feature_extractor,
        gwo_result=gwo_result,
        manifest=manifest,
        test_x=test_x,
        test_y=test_y,
        test_features=test_features,
        training_history={},
        output_dir=args.artifacts_dir,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    print(
        f"Evaluated: Baseline Acc={benchmarks['baseline_hybrid']['test_accuracy']:.4f}, "
        f"GWO Acc={benchmarks['hybrid_gwo']['test_accuracy']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

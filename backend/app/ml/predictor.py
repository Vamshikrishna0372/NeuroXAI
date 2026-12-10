"""Thread-safe in-process AI predictor for NeuroXAI.

Loads ``brain_hybrid_model.keras``, ``gwo_mask.npy``, ``gwo_classifier.pkl``, and
optional ``benchmarks.json`` once into memory and executes:
  1. 4-stage clinical MRI preprocessing
  2. 512-D ``fusion_features`` extraction
  3. GWO binary mask selection + post-GWO probabilistic classification
  4. Grad-CAM spatial tumor localization overlay on the CLAHE-enhanced scan
"""

from __future__ import annotations

import json
import pickle
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import keras
import numpy as np

from app.config import get_settings
from app.ml.gradcam import build_gradcam_model, generate_gradcam_overlay
from app.ml.preprocessing import (
    apply_mri_artifact,
    extract_dicom_slice_and_metadata,
    is_dicom_bytes,
    preprocess_array_with_stages,
    preprocess_bytes_with_stages,
)

DEFAULT_RAW_CLASS_ORDER: Tuple[str, ...] = ("glioma", "meningioma", "notumor", "pituitary")
CLASS_DISPLAY_MAP: Dict[str, str] = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No-Tumor",
    "no-tumor": "No-Tumor",
    "no_tumor": "No-Tumor",
    "pituitary": "Pituitary",
}


def _to_display_class(raw_name: str) -> str:
    key = raw_name.strip().lower()
    return CLASS_DISPLAY_MAP.get(key, raw_name.strip().title())


class NeuroXAIPredictor:
    """Thread-safe singleton-compatible in-process MRI diagnostic predictor."""

    def __init__(self, artifacts_dir: Optional[str | Path] = None) -> None:
        self._lock = threading.RLock()
        self._artifacts_dir: Path = (
            Path(artifacts_dir).resolve() if artifacts_dir else get_settings().ARTIFACTS_DIR
        )
        self._model: Optional[keras.Model] = None
        self._feature_extractor: Optional[keras.Model] = None
        self._grad_model: Optional[keras.Model] = None
        self._gwo_mask: Optional[np.ndarray] = None
        self._gwo_classifier: Any = None
        self._benchmarks: Optional[Dict[str, Any]] = None
        self._display_classes: Tuple[str, ...] = tuple(
            _to_display_class(name) for name in DEFAULT_RAW_CLASS_ORDER
        )
        self._is_loaded: bool = False
        self._load_error: Optional[str] = None

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    @property
    def artifacts_dir(self) -> Path:
        return self._artifacts_dir

    @property
    def benchmarks(self) -> Optional[Dict[str, Any]]:
        return self._benchmarks

    @property
    def selected_features_count(self) -> int:
        if self._gwo_mask is None:
            return 0
        return int(self._gwo_mask.sum())

    @property
    def total_features_count(self) -> int:
        if self._gwo_mask is None:
            return 512
        return int(len(self._gwo_mask))

    def unload(self) -> None:
        """Release loaded models and reset predictor state."""
        with self._lock:
            self._model = None
            self._feature_extractor = None
            self._grad_model = None
            self._gwo_mask = None
            self._gwo_classifier = None
            self._benchmarks = None
            self._is_loaded = False
            self._load_error = None

    def load(self, artifacts_dir: Optional[str | Path] = None) -> bool:
        """Load trained Keras + GWO artifacts into memory.

        Returns ``True`` if all required artifacts loaded cleanly, ``False`` if
        artifacts are missing or invalid (populating ``load_error`` gracefully).
        """
        with self._lock:
            if artifacts_dir is not None:
                self._artifacts_dir = Path(artifacts_dir).resolve()

            keras_path = self._artifacts_dir / "brain_hybrid_model.keras"
            mask_path = self._artifacts_dir / "gwo_mask.npy"
            clf_path = self._artifacts_dir / "gwo_classifier.pkl"
            bench_path = self._artifacts_dir / "benchmarks.json"

            missing = [
                p.name for p in (keras_path, mask_path, clf_path) if not p.is_file()
            ]
            if missing:
                self._is_loaded = False
                self._load_error = (
                    f"Missing trained artifact(s) in {self._artifacts_dir}: {', '.join(missing)}"
                )
                return False

            try:
                model = keras.models.load_model(str(keras_path))
                fusion_layer = model.get_layer("fusion_features")
                model_input = model.inputs[0] if len(model.inputs) == 1 else model.inputs
                feature_extractor = keras.Model(
                    inputs=model_input,
                    outputs=fusion_layer.output,
                    name="runtime_fusion_extractor",
                )
                grad_model = build_gradcam_model(model)

                gwo_mask = np.load(str(mask_path)).astype(bool)
                if gwo_mask.ndim != 1 or int(gwo_mask.sum()) < 1:
                    raise ValueError(f"Invalid gwo_mask shape/count: {gwo_mask.shape}")

                fusion_dim = int(fusion_layer.output.shape[-1])
                if len(gwo_mask) != fusion_dim:
                    raise ValueError(
                        f"gwo_mask length ({len(gwo_mask)}) != fusion_features dim ({fusion_dim})"
                    )

                with clf_path.open("rb") as f:
                    gwo_classifier = pickle.load(f)

                benchmarks: Optional[Dict[str, Any]] = None
                display_classes = tuple(
                    _to_display_class(name) for name in DEFAULT_RAW_CLASS_ORDER
                )
                if bench_path.is_file():
                    benchmarks = json.loads(bench_path.read_text(encoding="utf-8"))
                    raw_names = benchmarks.get("class_names")
                    if isinstance(raw_names, list) and len(raw_names) == 4:
                        display_classes = tuple(_to_display_class(str(n)) for n in raw_names)

                self._model = model
                self._feature_extractor = feature_extractor
                self._grad_model = grad_model
                self._gwo_mask = gwo_mask
                self._gwo_classifier = gwo_classifier
                self._benchmarks = benchmarks
                self._display_classes = display_classes
                self._is_loaded = True
                self._load_error = None
                return True
            except Exception as exc:
                self.unload()
                self._load_error = f"Failed to load NeuroXAI artifacts: {exc}"
                return False

    def _ensure_loaded(self) -> None:
        if not self._is_loaded:
            if not self.load():
                raise RuntimeError(self._load_error or "NeuroXAI AI artifacts are not loaded.")

    def _predict_from_stages(
        self,
        stages: Dict[str, np.ndarray],
        start_time: float,
    ) -> Dict[str, Any]:
        """Run in-process Hybrid + GWO inference and Grad-CAM generation."""
        assert self._model is not None
        assert self._feature_extractor is not None
        assert self._grad_model is not None
        assert self._gwo_mask is not None
        assert self._gwo_classifier is not None

        batch = np.expand_dims(stages["tensor"], axis=0).astype(np.float32)

        with self._lock:
            features = self._feature_extractor(batch, training=False).numpy()
            masked_features = features[:, self._gwo_mask]
            raw_probs = self._gwo_classifier.predict_proba(masked_features)[0]

            num_classes = len(self._display_classes)
            probs_aligned = np.zeros(num_classes, dtype=np.float64)
            clf_classes = getattr(self._gwo_classifier, "classes_", list(range(num_classes)))
            for pos, cls_idx in enumerate(clf_classes):
                idx_int = int(cls_idx)
                if 0 <= idx_int < num_classes:
                    probs_aligned[idx_int] = float(raw_probs[pos])

            prob_sum = float(probs_aligned.sum())
            if prob_sum > 0.0:
                probs_aligned = probs_aligned / prob_sum
            else:
                probs_aligned[:] = 1.0 / float(num_classes)

            predicted_idx = int(np.argmax(probs_aligned))
            predicted_class = self._display_classes[predicted_idx]
            confidence = round(float(probs_aligned[predicted_idx]) * 100.0, 2)

            probabilities: Dict[str, float] = {
                self._display_classes[i]: round(float(probs_aligned[i]), 6)
                for i in range(num_classes)
            }

            gradcam_rgb, gradcam_metrics = generate_gradcam_overlay(
                model=self._model,
                input_batch=batch,
                clahe_uint8=stages["clahe"],
                class_index=predicted_idx,
                grad_model=self._grad_model,
            )

        elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
        return {
            "predicted_class": predicted_class,
            "confidence": confidence,
            "probabilities": probabilities,
            "selected_features": int(self._gwo_mask.sum()),
            "total_features": int(len(self._gwo_mask)),
            "inference_time_ms": elapsed_ms,
            "gradcam_metrics": gradcam_metrics,
            "stages": {
                "original": stages["original"],
                "resized": stages["resized"],
                "denoised": stages["denoised"],
                "clahe": stages["clahe"],
                "gradcam": gradcam_rgb,
            },
        }

    def predict_from_bytes(
        self,
        image_bytes: bytes,
        filename: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run full 4-stage preprocessing, Hybrid + GWO prediction, and Grad-CAM."""
        self._ensure_loaded()
        start_time = time.perf_counter()

        dicom_field_strength: Optional[str] = None
        if is_dicom_bytes(image_bytes, filename=filename):
            dicom_u8, meta = extract_dicom_slice_and_metadata(image_bytes)
            dicom_field_strength = meta.get("tesla_strength")
            stages = preprocess_array_with_stages(dicom_u8)
        else:
            stages = preprocess_bytes_with_stages(image_bytes, filename=filename)

        result = self._predict_from_stages(stages, start_time=start_time)
        result["dicom_field_strength"] = dicom_field_strength
        return result

    def predict_stress_test(
        self,
        raw_image_path: str | Path,
        noise_level: float = 0.0,
        blur_level: float = 0.0,
        motion_level: float = 0.0,
        seed: Optional[int] = 42,
    ) -> Dict[str, Any]:
        """Apply controlled MRI artifacts to a saved raw scan and re-run inference."""
        self._ensure_loaded()
        path = Path(raw_image_path)
        if not path.is_file():
            raise FileNotFoundError(f"Raw MRI scan not found on disk: {path}")

        raw_bytes = np.fromfile(str(path), dtype=np.uint8)
        raw_gray = cv2.imdecode(raw_bytes, cv2.IMREAD_GRAYSCALE)
        if raw_gray is None:
            raise ValueError(f"Unable to decode saved MRI scan: {path}")

        start_time = time.perf_counter()
        degraded = apply_mri_artifact(
            raw_gray,
            noise_level=noise_level,
            blur_level=blur_level,
            motion_level=motion_level,
            seed=seed,
        )
        stages = preprocess_array_with_stages(degraded)
        return self._predict_from_stages(stages, start_time=start_time)


_PREDICTOR_LOCK = threading.Lock()
_PREDICTOR_INSTANCE: Optional[NeuroXAIPredictor] = None


def get_predictor() -> NeuroXAIPredictor:
    """Return the process-wide singleton NeuroXAIPredictor instance."""
    global _PREDICTOR_INSTANCE
    with _PREDICTOR_LOCK:
        if _PREDICTOR_INSTANCE is None:
            _PREDICTOR_INSTANCE = NeuroXAIPredictor(artifacts_dir=get_settings().ARTIFACTS_DIR)
        return _PREDICTOR_INSTANCE

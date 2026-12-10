"""Automated Phase 3 tests for runtime ML preprocessing, Grad-CAM, predictor, storage, and PDF export."""

from __future__ import annotations

import io
import json
import pickle
import sys
from pathlib import Path

import cv2
import keras
import numpy as np
import pytest
from pypdf import PdfReader
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.ml.gradcam import generate_gradcam_overlay  # noqa: E402
from app.ml.predictor import NeuroXAIPredictor  # noqa: E402
from app.ml.preprocessing import (  # noqa: E402
    apply_mri_artifact,
    preprocess_array_with_stages,
    preprocess_bytes_with_stages,
)
from app.services.pdf_service import generate_scan_report_pdf  # noqa: E402
from app.services.storage_service import StorageService  # noqa: E402


def _make_synthetic_mri_png_bytes(seed: int = 7) -> bytes:
    """Create a realistic synthetic brain MRI PNG byte payload."""
    rng = np.random.default_rng(seed)
    yy, xx = np.ogrid[:160, :160]
    img = np.full((160, 160), 12, dtype=np.uint8)
    skull = ((yy - 80) ** 2 + (xx - 80) ** 2) <= 58**2
    lesion = ((yy - 62) ** 2 + (xx - 96) ** 2) <= 15**2
    img[skull] = 112
    img[lesion] = 228
    noise = rng.integers(-8, 9, size=(160, 160), endpoint=True)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


@pytest.fixture(scope="module")
def temp_artifacts_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create a lightweight real Keras + GWO artifact bundle in a temporary directory."""
    art_dir = tmp_path_factory.mktemp("neuroxai_phase3_artifacts")

    # Lightweight functional CNN exposing top_activation (4D) + fusion_features (512-D)
    inputs = keras.Input(shape=(224, 224, 3), name="mri_input")
    x = keras.layers.Conv2D(16, 3, strides=2, padding="same", activation="relu")(inputs)
    x = keras.layers.MaxPooling2D(4)(x)
    top_act = keras.layers.Conv2D(32, 3, padding="same", activation="relu", name="top_activation")(x)
    pooled = keras.layers.GlobalAveragePooling2D()(top_act)
    fusion = keras.layers.Dense(512, activation="relu", name="fusion_features")(pooled)
    outputs = keras.layers.Dense(4, activation="softmax", name="class_probabilities")(fusion)

    model = keras.Model(inputs=inputs, outputs=outputs, name="phase3_test_hybrid")
    model.save(str(art_dir / "brain_hybrid_model.keras"))

    # Create GWO binary mask (180 of 512) & fit real LogisticRegression classifier
    rng = np.random.default_rng(42)
    mask = np.zeros(512, dtype=bool)
    mask[:180] = True
    rng.shuffle(mask)
    np.save(str(art_dir / "gwo_mask.npy"), mask)

    x_train = rng.normal(0.0, 1.0, size=(40, int(mask.sum()))).astype(np.float32)
    y_train = np.tile(np.arange(4, dtype=np.int32), 10)
    # Give classes distinct offsets so predictions are non-trivial
    for c in range(4):
        x_train[y_train == c, c * 10 : (c + 1) * 10] += 2.5

    clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=300, random_state=42)),
        ]
    )
    clf.fit(x_train, y_train)
    with (art_dir / "gwo_classifier.pkl").open("wb") as f:
        pickle.dump(clf, f, protocol=pickle.HIGHEST_PROTOCOL)

    benchmarks = {
        "model_name": "Test Hybrid + GWO",
        "class_names": ["glioma", "meningioma", "notumor", "pituitary"],
        "gwo_optimization": {"total_features": 512, "selected_features": int(mask.sum())},
    }
    (art_dir / "benchmarks.json").write_text(json.dumps(benchmarks), encoding="utf-8")

    yield art_dir
    keras.backend.clear_session()


def test_runtime_preprocessing_and_artifacts() -> None:
    png_bytes = _make_synthetic_mri_png_bytes()
    stages = preprocess_bytes_with_stages(png_bytes)

    assert set(stages.keys()) == {"original", "resized", "denoised", "clahe", "tensor"}
    assert stages["original"].dtype == np.uint8 and stages["original"].shape == (160, 160)
    for key in ("resized", "denoised", "clahe"):
        assert stages[key].dtype == np.uint8 and stages[key].shape == (224, 224)

    tensor = stages["tensor"]
    assert tensor.shape == (224, 224, 3) and tensor.dtype == np.float32
    assert np.all(np.isfinite(tensor))
    assert float(tensor.min()) >= 0.0 and float(tensor.max()) <= 1.0

    # Flat constant image guard (no division-by-zero NaNs)
    flat = np.full((64, 64), 33, dtype=np.uint8)
    flat_stages = preprocess_array_with_stages(flat)
    assert np.all(np.isfinite(flat_stages["tensor"]))
    assert float(flat_stages["tensor"].max()) == 0.0

    # Controlled artifact degradation check
    degraded = apply_mri_artifact(
        stages["clahe"], noise_level=0.35, blur_level=0.4, motion_level=0.5, seed=42
    )
    assert degraded.shape == (224, 224) and degraded.dtype == np.uint8
    assert float(np.mean(np.abs(degraded.astype(np.float32) - stages["clahe"].astype(np.float32)))) > 1.0


def test_predictor_graceful_missing_artifacts(tmp_path: Path) -> None:
    empty_predictor = NeuroXAIPredictor(artifacts_dir=tmp_path)
    assert empty_predictor.load() is False
    assert empty_predictor.is_loaded is False
    assert empty_predictor.load_error is not None
    with pytest.raises(RuntimeError):
        empty_predictor.predict_from_bytes(_make_synthetic_mri_png_bytes())


def test_predictor_gradcam_storage_and_pdf(temp_artifacts_dir: Path, tmp_path: Path) -> None:
    predictor = NeuroXAIPredictor(artifacts_dir=temp_artifacts_dir)
    assert predictor.load() is True
    assert predictor.is_loaded is True
    assert predictor.selected_features_count == 180
    assert predictor.total_features_count == 512

    png_bytes = _make_synthetic_mri_png_bytes()
    result = predictor.predict_from_bytes(png_bytes)

    assert result["predicted_class"] in {"Glioma", "Meningioma", "Pituitary", "No-Tumor"}
    assert 0.0 <= result["confidence"] <= 100.0
    assert result["selected_features"] == 180
    assert result["total_features"] == 512
    assert result["inference_time_ms"] > 0.0

    probs = result["probabilities"]
    assert set(probs.keys()) == {"Glioma", "Meningioma", "No-Tumor", "Pituitary"}
    assert pytest.approx(sum(probs.values()), abs=1e-4) == 1.0

    gradcam = result["stages"]["gradcam"]
    assert gradcam.shape == (224, 224, 3) and gradcam.dtype == np.uint8
    gm = result["gradcam_metrics"]
    assert 0.0 <= gm["peak_activation"] <= 1.0
    assert 0.0 <= gm["hotspot_coverage_pct"] <= 100.0
    assert gm["primary_quadrant"] in {
        "Left Frontal / Anterior",
        "Right Frontal / Anterior",
        "Left Parieto-Occipital / Posterior",
        "Right Parieto-Occipital / Posterior",
        "Central / Sellar Midline",
    }

    # Test Grad-CAM fallback on zero-gradient uniform input
    uniform_batch = np.zeros((1, 224, 224, 3), dtype=np.float32)
    uniform_clahe = np.zeros((224, 224), dtype=np.uint8)
    fallback_cam, fallback_gm = generate_gradcam_overlay(
        model=predictor._model,
        input_batch=uniform_batch,
        clahe_uint8=uniform_clahe,
        class_index=0,
        grad_model=predictor._grad_model,
    )
    assert fallback_cam.shape == (224, 224, 3) and fallback_cam.dtype == np.uint8
    assert 0.0 <= fallback_gm["peak_activation"] <= 1.0

    # Persist images to temporary uploads/{raw,clahe,gradcam}/
    uploads_dir = tmp_path / "uploads"
    storage = StorageService(uploads_dir=uploads_dir)
    scan_id = "scan_phase3_001"
    saved = storage.save_scan_images(
        scan_id=scan_id,
        original_img=result["stages"]["original"],
        clahe_img=result["stages"]["clahe"],
        gradcam_img=result["stages"]["gradcam"],
    )
    assert saved["raw_url"] == "/uploads/raw/scan_phase3_001.png"
    assert saved["clahe_url"] == "/uploads/clahe/scan_phase3_001.png"
    assert saved["gradcam_url"] == "/uploads/gradcam/scan_phase3_001.png"
    assert Path(saved["raw_path"]).is_file()
    assert Path(saved["clahe_path"]).is_file()
    assert Path(saved["gradcam_path"]).is_file()

    # Run stress-test inference against saved raw MRI scan on disk
    stress_result = predictor.predict_stress_test(
        raw_image_path=saved["raw_path"],
        noise_level=0.40,
        blur_level=0.30,
        motion_level=0.50,
    )
    assert stress_result["predicted_class"] in {"Glioma", "Meningioma", "Pituitary", "No-Tumor"}
    assert stress_result["stages"]["gradcam"].shape == (224, 224, 3)
    assert pytest.approx(sum(stress_result["probabilities"].values()), abs=1e-4) == 1.0

    # Generate ReportLab single-page clinical diagnostic PDF embedding all 3 panels
    pdf_bytes = generate_scan_report_pdf(
        scan_data={
            "scan_id": scan_id,
            "patient_label": "NX-2026-0042",
            "mri_field_strength": "3.0T",
            "doctor_name": "Dr. A. Sharma",
            "predicted_class": result["predicted_class"],
            "confidence": result["confidence"],
            "selected_features": result["selected_features"],
            "total_features": result["total_features"],
            "probabilities": result["probabilities"],
            "gradcam_metrics": result["gradcam_metrics"],
            "clinical_notes": "Hyperintense lesion localized in right parietal lobe; recommend follow-up.",
            "raw_url": saved["raw_url"],
            "clahe_url": saved["clahe_url"],
            "gradcam_url": saved["gradcam_url"],
        },
        uploads_dir=uploads_dir,
    )
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 5000

    reader = PdfReader(io.BytesIO(pdf_bytes))
    assert len(reader.pages) == 1
    page_text = reader.pages[0].extract_text()
    assert "NEUROXAI DIAGNOSTIC REPORT" in page_text
    assert scan_id in page_text
    assert result["predicted_class"] in page_text
    assert "180 / 512" in page_text

    # Path traversal protection & cleanup verification
    with pytest.raises(ValueError):
        storage.resolve_upload_path("../../etc/passwd")
    assert storage.delete_scan_images(scan_id) == 3
    assert not Path(saved["raw_path"]).exists()

"""Phase 19 backend tests: DICOM (.dcm) 16-bit ingestion, Tesla tag extraction, Lesion Caliper API & PDF rendering."""

from __future__ import annotations

import io
import pickle
import socket
import sys
from pathlib import Path
from typing import Any

import httpx
import keras
import numpy as np
import pydicom
import pytest
import pytest_asyncio
from mongomock_motor import AsyncMongoMockClient
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid
from pypdf import PdfReader
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

import app.main as app_main  # noqa: E402
import app.ml.predictor as predictor_mod  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.database import (  # noqa: E402
    DEFAULT_ADMIN_EMAIL,
    DEFAULT_ADMIN_PASSWORD,
    close_mongo_connection,
    connect_to_mongo,
    ensure_indexes,
    seed_default_admin,
    set_database,
)
from app.services.cache_service import invalidate_all_caches  # noqa: E402


def _is_local_mongod_available(host: str = "127.0.0.1", port: int = 27017) -> bool:
    sock = socket.socket()
    sock.settimeout(0.5)
    try:
        return sock.connect_ex((host, port)) == 0
    finally:
        sock.close()


def _make_16bit_mri_dicom_bytes(field_strength: float = 1.5) -> bytes:
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = MRImageStorage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset("mri_test.dcm", {}, file_meta=file_meta, preamble=b"\x00" * 128)
    ds.is_little_endian = True
    ds.is_implicit_VR = False
    ds.Modality = "MR"
    ds.MagneticFieldStrength = field_strength
    ds.PhotometricInterpretation = "MONOCHROME2"

    yy, xx = np.ogrid[:160, :160]
    arr = np.full((160, 160), 120, dtype=np.uint16)
    skull = ((yy - 80) ** 2 + (xx - 80) ** 2) <= 56**2
    lesion = ((yy - 58) ** 2 + (xx - 92) ** 2) <= 13**2
    arr[skull] = 1850
    arr[lesion] = 3950

    ds.Rows, ds.Columns = arr.shape
    ds.SamplesPerPixel = 1
    ds.BitsAllocated = 16
    ds.BitsStored = 12
    ds.HighBit = 11
    ds.PixelRepresentation = 0
    ds.PixelData = arr.tobytes()

    buf = io.BytesIO()
    ds.save_as(buf, write_like_original=False)
    return buf.getvalue()


def _build_temp_artifacts(art_dir: Path) -> None:
    inputs = keras.Input(shape=(224, 224, 3), name="mri_input")
    x = keras.layers.Conv2D(12, 3, strides=2, padding="same", activation="relu")(inputs)
    x = keras.layers.MaxPooling2D(4)(x)
    top_act = keras.layers.Conv2D(24, 3, padding="same", activation="relu", name="top_activation")(x)
    pooled = keras.layers.GlobalAveragePooling2D()(top_act)
    fusion = keras.layers.Dense(512, activation="relu", name="fusion_features")(pooled)
    outputs = keras.layers.Dense(4, activation="softmax", name="class_probabilities")(fusion)
    model = keras.Model(inputs=inputs, outputs=outputs, name="phase19_dicom_hybrid")
    model.save(str(art_dir / "brain_hybrid_model.keras"))

    rng = np.random.default_rng(42)
    mask = np.zeros(512, dtype=bool)
    mask[:182] = True
    rng.shuffle(mask)
    np.save(str(art_dir / "gwo_mask.npy"), mask)

    x_train = rng.normal(0.0, 1.0, size=(32, int(mask.sum()))).astype(np.float32)
    y_train = np.tile(np.arange(4, dtype=np.int32), 8)
    for c in range(4):
        x_train[y_train == c, c * 8 : (c + 1) * 8] += 2.0
    clf = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=300, random_state=42))])
    clf.fit(x_train, y_train)
    with (art_dir / "gwo_classifier.pkl").open("wb") as f:
        pickle.dump(clf, f)


@pytest_asyncio.fixture
async def phase19_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    art_dir = tmp_path / "artifacts"
    uploads_dir = tmp_path / "uploads"
    art_dir.mkdir(parents=True, exist_ok=True)
    uploads_dir.mkdir(parents=True, exist_ok=True)
    _build_temp_artifacts(art_dir)

    monkeypatch.setenv("ARTIFACTS_DIR", str(art_dir))
    monkeypatch.setenv("UPLOADS_DIR", str(uploads_dir))
    get_settings.cache_clear()
    invalidate_all_caches()
    predictor_mod._predictor = None

    use_real = _is_local_mongod_available()
    if use_real:
        db = await connect_to_mongo("mongodb://127.0.0.1:27017", "neuroxai_phase19_test")
        await db.client.drop_database("neuroxai_phase19_test")
        await ensure_indexes(db)
        await seed_default_admin(db)
    else:
        mock_client: Any = AsyncMongoMockClient()
        db = mock_client["neuroxai_phase19_test"]
        await ensure_indexes(db)
        await seed_default_admin(db)
        set_database(db)

    app = app_main.create_app()
    predictor = predictor_mod.get_predictor()
    assert predictor.load(art_dir) is True

    async def fake_connect(*args, **kwargs):
        return db

    async def fake_close():
        return None

    monkeypatch.setattr(app_main, "connect_to_mongo", fake_connect)
    monkeypatch.setattr(app_main, "close_mongo_connection", fake_close)

    yield app, db

    invalidate_all_caches()
    set_database(None)
    await close_mongo_connection()
    predictor_mod._predictor = None
    get_settings.cache_clear()


@pytest.mark.asyncio
async def test_dicom_upload_lesion_caliper_annotations_and_pdf(phase19_env):
    app, _db = phase19_env
    dcm_bytes = _make_16bit_mri_dicom_bytes(field_strength=1.5)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        login = await client.post(
            "/api/auth/login",
            json={"email": DEFAULT_ADMIN_EMAIL, "password": DEFAULT_ADMIN_PASSWORD},
        )
        assert login.status_code == 200
        headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

        # 1. Analyze 16-bit .dcm DICOM upload
        analyze_res = await client.post(
            "/api/analyze",
            headers=headers,
            files={"file": ("axial_t1c_slice.dcm", dcm_bytes, "application/dicom")},
            data={"scan_code": "DCM-19-TEST", "patient_label": "PT-DICOM-19"},
        )
        assert analyze_res.status_code == 201
        payload = analyze_res.json()
        scan_id = payload["scan_id"]
        assert payload["tesla_strength"] == "1.5T"
        assert payload["lesion_annotations"] == []

        # 2. Save Lesion Caliper ROI measurement via PATCH /api/scans/{scan_id}/annotations
        ann_payload = {
            "annotations": [
                {
                    "id": "caliper-1",
                    "x1_norm": 0.30,
                    "y1_norm": 0.35,
                    "x2_norm": 0.52,
                    "y2_norm": 0.44,
                    "length_px": 53.2,
                    "length_mm": 57.0,
                    "label": "Enhancing Ring Major Axis",
                }
            ]
        }
        ann_res = await client.patch(
            f"/api/scans/{scan_id}/annotations",
            headers=headers,
            json=ann_payload,
        )
        assert ann_res.status_code == 200
        updated = ann_res.json()
        assert len(updated["lesion_annotations"]) == 1
        assert updated["lesion_annotations"][0]["label"] == "Enhancing Ring Major Axis"
        assert updated["lesion_annotations"][0]["length_mm"] == 57.0

        # 3. Verify ReportLab PDF embeds the saved Lesion Caliper ROI measurement
        pdf_res = await client.get(f"/api/scans/{scan_id}/pdf", headers=headers)
        assert pdf_res.status_code == 200
        reader = PdfReader(io.BytesIO(pdf_res.content))
        pdf_text = "\n".join(page.extract_text() or "" for page in reader.pages)
        assert "Measured Lesion Caliper ROIs" in pdf_text
        assert "Enhancing Ring Major Axis: 57.0 mm" in pdf_text

        # 4. Cross-doctor 403 RBAC isolation check on PATCH /annotations
        reg_doc = await client.post(
            "/api/auth/register",
            json={
                "full_name": "Dr. Isolated Clinician",
                "email": "isolated19@neuroxai.local",
                "password": "SafePassword123!",
                "specialization": "Neuroradiology",
            },
        )
        assert reg_doc.status_code == 201
        doc_headers = {"Authorization": f"Bearer {reg_doc.json()['access_token']}"}
        forbidden_res = await client.patch(
            f"/api/scans/{scan_id}/annotations",
            headers=doc_headers,
            json=ann_payload,
        )
        assert forbidden_res.status_code == 403

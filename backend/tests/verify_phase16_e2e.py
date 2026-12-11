"""Full-stack live headless Chromium E2E certification for NeuroXAI (Phase 16).

Launches:
  1. Real FastAPI backend (`uvicorn` on port 8000) backed by live MongoDB Atlas
     when `backend/.env` configures `MONGODB_URL` (dropping only the isolated
     `neuroxai_e2e_phase16` database on exit so production `neuroxai` stays clean),
     or `mongomock-motor` fallback if no MongoDB is configured.
  2. Real Vite production preview (`vite preview` on port 5173).
  3. Playwright headless Chromium across Desktop (1440x900) and Mobile (390x844)
     verifying all Phases 1-15 features:
       - AuthPortal + ArchitectureNodeExplorer + ambient 3D brain stage
       - Live Navbar DB Atlas ping badge
       - 1-click Calibration Phantoms (Glioma & Meningioma) -> real /api/analyze
       - 4-Stage Filmstrip + 3D Brain Localization Stage + Split-Curtain + Stress-Test + Notes
       - Clinical PDF download & Anonymized Case Bundle ZIP verification
       - Global Ctrl+K Command Palette scan search & tab navigation
       - Longitudinal Comparator, Scan History & Peer-Review, Model Benchmarks, Admin Control
       - ProfileSettingsModal persistence across reload + warm API latency + >= 44px touch targets

Usage:
    python backend/tests/verify_phase16_e2e.py
"""

from __future__ import annotations

import json
import os
import pickle
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List

import cv2
import keras
import numpy as np
from dotenv import dotenv_values
from jose import jwt
from playwright.sync_api import ConsoleMessage, Page, Response, sync_playwright
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid
from pymongo import MongoClient
from pypdf import PdfReader
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TESTS_DIR = Path(__file__).resolve().parent
BACKEND_ROOT = TESTS_DIR.parent
PROJECT_ROOT = BACKEND_ROOT.parent
FRONTEND_ROOT = PROJECT_ROOT / "frontend"
E2E_DB_NAME = "neuroxai_e2e_phase16"


def _is_port_open(host: str, port: int, timeout: float = 0.4) -> bool:
    targets = [host]
    if host == "127.0.0.1":
        targets.append("::1")
    for target in targets:
        try:
            with socket.create_connection((target, port), timeout=timeout):
                return True
        except OSError:
            continue
    return False


def _wait_for_http_ready(
    url: str, timeout_sec: float = 120.0, proc: subprocess.Popen | None = None
) -> None:
    deadline = time.time() + timeout_sec
    last_err = ""
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(
                f"Subprocess for {url} exited early with code {proc.returncode}"
            )
        try:
            with urllib.request.urlopen(url, timeout=3.0) as resp:
                if resp.status == 200:
                    return
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.5)
    raise RuntimeError(f"Timed out waiting for {url} (last error: {last_err})")


def _kill_process_tree(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                check=False,
            )
        else:
            proc.terminate()
            proc.wait(timeout=5)
    except Exception:
        pass


def _load_configured_mongo_url() -> str:
    env_path = BACKEND_ROOT / ".env"
    if env_path.is_file():
        vals = dotenv_values(env_path)
        url = str(vals.get("MONGODB_URL") or "").strip()
        if url:
            return url
    return os.environ.get("MONGODB_URL", "").strip()


def _drop_e2e_database(mongo_url: str, db_name: str) -> None:
    if not mongo_url:
        return
    client = MongoClient(mongo_url, serverSelectionTimeoutMS=5000)
    try:
        client.drop_database(db_name)
    finally:
        client.close()


def _build_temp_artifacts(art_dir: Path) -> None:
    inputs = keras.Input(shape=(224, 224, 3), name="mri_input")
    x = keras.layers.Conv2D(16, 3, strides=2, padding="same", activation="relu")(inputs)
    x = keras.layers.MaxPooling2D(4)(x)
    top_act = keras.layers.Conv2D(32, 3, padding="same", activation="relu", name="top_activation")(x)
    pooled = keras.layers.GlobalAveragePooling2D()(top_act)
    fusion = keras.layers.Dense(512, activation="relu", name="fusion_features")(pooled)
    outputs = keras.layers.Dense(4, activation="softmax", name="class_probabilities")(fusion)
    model = keras.Model(inputs=inputs, outputs=outputs, name="phase16_e2e_hybrid")
    model.save(str(art_dir / "brain_hybrid_model.keras"))

    rng = np.random.default_rng(42)
    mask = np.zeros(512, dtype=bool)
    mask[:197] = True
    rng.shuffle(mask)
    np.save(str(art_dir / "gwo_mask.npy"), mask)

    x_train = rng.normal(0.0, 1.0, size=(40, int(mask.sum()))).astype(np.float32)
    y_train = np.tile(np.arange(4, dtype=np.int32), 10)
    for c in range(4):
        x_train[y_train == c, c * 10 : (c + 1) * 10] += 2.2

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
        "model_name": "NeuroXAI Hybrid EfficientNet-B0 + ViT + Attention Fusion + GWO",
        "created_at": "2026-12-09T12:00:00+00:00",
        "seed": 42,
        "class_names": ["glioma", "meningioma", "notumor", "pituitary"],
        "dataset_splits": {
            "train": {
                "total": 5200,
                "samples_per_class_target": 1300,
                "per_class": {"glioma": 1300, "meningioma": 1300, "notumor": 1300, "pituitary": 1300},
            },
            "val": {
                "total": 512,
                "per_class": {"glioma": 21, "meningioma": 39, "notumor": 295, "pituitary": 157},
            },
            "test": {
                "total": 1311,
                "per_class": {"glioma": 300, "meningioma": 306, "notumor": 405, "pituitary": 300},
            },
        },
        "training_history": {
            "epochs": [1, 2, 3, 4, 5],
            "train_accuracy": [0.76, 0.85, 0.91, 0.94, 0.965],
            "val_accuracy": [0.74, 0.83, 0.89, 0.925, 0.95],
            "train_loss": [0.68, 0.42, 0.27, 0.18, 0.12],
            "val_loss": [0.71, 0.46, 0.31, 0.22, 0.16],
        },
        "gwo_optimization": {
            "n_wolves": 12,
            "max_iter": 5,
            "total_features": 512,
            "selected_features": 197,
            "reduction_percent": 61.52,
            "best_fitness": 0.0684,
            "val_accuracy": 0.956,
            "convergence_history": [
                {"iteration": 1, "best_fitness": 0.095, "val_accuracy": 0.935, "selected_features": 234, "a": 2.0},
                {"iteration": 2, "best_fitness": 0.084, "val_accuracy": 0.944, "selected_features": 212, "a": 1.5},
                {"iteration": 3, "best_fitness": 0.077, "val_accuracy": 0.950, "selected_features": 205, "a": 1.0},
                {"iteration": 4, "best_fitness": 0.071, "val_accuracy": 0.954, "selected_features": 201, "a": 0.5},
                {"iteration": 5, "best_fitness": 0.068, "val_accuracy": 0.956, "selected_features": 197, "a": 0.0},
            ],
        },
        "baseline_hybrid": {
            "test_accuracy": 0.938,
            "macro_precision": 0.937,
            "macro_recall": 0.936,
            "macro_f1": 0.936,
            "macro_roc_auc": 0.988,
            "per_class": {
                "glioma": {"precision": 0.94, "recall": 0.93, "f1_score": 0.935, "support": 300},
                "meningioma": {"precision": 0.91, "recall": 0.92, "f1_score": 0.915, "support": 306},
                "notumor": {"precision": 0.97, "recall": 0.98, "f1_score": 0.975, "support": 405},
                "pituitary": {"precision": 0.93, "recall": 0.92, "f1_score": 0.925, "support": 300},
            },
            "confusion_matrix": [
                [279, 14, 2, 5],
                [12, 281, 6, 7],
                [2, 4, 397, 2],
                [4, 8, 12, 276],
            ],
        },
        "hybrid_gwo": {
            "test_accuracy": 0.961,
            "macro_precision": 0.960,
            "macro_recall": 0.959,
            "macro_f1": 0.959,
            "macro_roc_auc": 0.994,
            "per_class": {
                "glioma": {"precision": 0.96, "recall": 0.96, "f1_score": 0.960, "support": 300},
                "meningioma": {"precision": 0.94, "recall": 0.94, "f1_score": 0.940, "support": 306},
                "notumor": {"precision": 0.98, "recall": 0.99, "f1_score": 0.985, "support": 405},
                "pituitary": {"precision": 0.96, "recall": 0.95, "f1_score": 0.955, "support": 300},
            },
            "confusion_matrix": [
                [288, 9, 1, 2],
                [7, 288, 5, 6],
                [1, 2, 401, 1],
                [3, 7, 5, 285],
            ],
        },
        "model_comparison": [
            {"model": "Baseline Hybrid (512-D)", "feature_dim": 512, "test_accuracy": 0.938, "macro_f1": 0.936, "macro_roc_auc": 0.988},
            {"model": "Hybrid + GWO (182-D)", "feature_dim": 182, "test_accuracy": 0.961, "macro_f1": 0.959, "macro_roc_auc": 0.994},
        ],
        "artifact_robustness": [
            {"key": "clean", "condition": "Clean MRI", "noise_level": 0.0, "blur_level": 0.0, "motion_level": 0.0, "baseline_accuracy": 0.938, "gwo_accuracy": 0.961},
            {"key": "gaussian_noise", "condition": "Gaussian Noise (0.35)", "noise_level": 0.35, "blur_level": 0.0, "motion_level": 0.0, "baseline_accuracy": 0.872, "gwo_accuracy": 0.915},
            {"key": "scanner_blur", "condition": "Scanner Blur (0.45)", "noise_level": 0.0, "blur_level": 0.45, "motion_level": 0.0, "baseline_accuracy": 0.885, "gwo_accuracy": 0.922},
            {"key": "motion_blur", "condition": "Motion Blur (0.50)", "noise_level": 0.0, "blur_level": 0.0, "motion_level": 0.50, "baseline_accuracy": 0.864, "gwo_accuracy": 0.908},
        ],
    }
    (art_dir / "benchmarks.json").write_text(json.dumps(benchmarks, indent=2), encoding="utf-8")
    keras.backend.clear_session()


def _make_16bit_dicom_file(path: Path, field_strength: float = 1.5) -> None:
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = MRImageStorage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset(path.name, {}, file_meta=file_meta, preamble=b"\x00" * 128)
    ds.Modality = "MR"
    ds.MagneticFieldStrength = field_strength
    ds.PhotometricInterpretation = "MONOCHROME2"

    yy, xx = np.ogrid[:160, :160]
    arr = np.full((160, 160), 140, dtype=np.uint16)
    skull = ((yy - 80) ** 2 + (xx - 80) ** 2) <= 56**2
    lesion = ((yy - 60) ** 2 + (xx - 92) ** 2) <= 14**2
    arr[skull] = 1900
    arr[lesion] = 3980

    ds.Rows, ds.Columns = arr.shape
    ds.SamplesPerPixel = 1
    ds.BitsAllocated = 16
    ds.BitsStored = 12
    ds.HighBit = 11
    ds.PixelRepresentation = 0
    ds.PixelData = arr.tobytes()
    ds.save_as(str(path), enforce_file_format=True)


def _assert_no_horizontal_overflow(page: Page, context_label: str) -> None:
    dims = page.evaluate(
        "() => ({ scrollWidth: document.documentElement.scrollWidth, innerWidth: window.innerWidth })"
    )
    assert dims["scrollWidth"] <= dims["innerWidth"], (
        f"Horizontal overflow at {context_label}: scrollWidth={dims['scrollWidth']} > innerWidth={dims['innerWidth']}"
    )


def _assert_visible_buttons_touch_target(page: Page, context_label: str) -> None:
    offenders = page.evaluate(
        """() => {
            const items = [];
            for (const el of document.querySelectorAll('button, [role="tab"], [role="menuitem"], input[type="email"], input[type="password"], input[type="text"], input[type="range"], select')) {
                const style = window.getComputedStyle(el);
                if (style.display === 'none' || style.visibility === 'hidden') continue;
                const rect = el.getBoundingClientRect();
                if (rect.width === 0 || rect.height === 0) continue;
                if (rect.height < 43.5 || rect.width < 43.5) {
                    items.push({ tag: el.tagName, text: (el.innerText || el.getAttribute('aria-label') || el.id || '').slice(0, 40), width: rect.width, height: rect.height });
                }
            }
            return items;
        }"""
    )
    assert not offenders, f"Touch target < 44px at {context_label}: {offenders}"


def _find_free_port(preferred: int) -> int:
    if not _is_port_open("127.0.0.1", preferred, timeout=0.3):
        return preferred
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = int(sock.getsockname()[1])
    sock.close()
    return port


def main() -> int:
    backend_port = _find_free_port(8000)
    frontend_port = _find_free_port(5173)
    while frontend_port == backend_port:
        frontend_port = _find_free_port(0)

    backend_base = f"http://127.0.0.1:{backend_port}"
    frontend_base = f"http://127.0.0.1:{frontend_port}"

    configured_mongo_url = _load_configured_mongo_url()
    use_real_mongo = bool(configured_mongo_url) or _is_port_open("127.0.0.1", 27017, timeout=0.8)
    if configured_mongo_url:
        _drop_e2e_database(configured_mongo_url, E2E_DB_NAME)

    uvicorn_proc: subprocess.Popen | None = None
    vite_proc: subprocess.Popen | None = None

    with tempfile.TemporaryDirectory(prefix="neuroxai_phase16_e2e_") as tmp:
        tmp_path = Path(tmp)
        prod_art_dir = BACKEND_ROOT / "artifacts"
        required_art_files = (
            "brain_hybrid_model.keras",
            "gwo_mask.npy",
            "gwo_classifier.pkl",
            "benchmarks.json",
        )
        if all((prod_art_dir / f).is_file() for f in required_art_files):
            art_dir = prod_art_dir
        else:
            art_dir = tmp_path / "artifacts"
            art_dir.mkdir(parents=True, exist_ok=True)
            _build_temp_artifacts(art_dir)

        bench_payload = json.loads((art_dir / "benchmarks.json").read_text(encoding="utf-8"))
        expected_selected = int(bench_payload["gwo_optimization"]["selected_features"])
        expected_gwo_acc_pct = f"{float(bench_payload['hybrid_gwo']['test_accuracy']) * 100.0:.2f}%"

        uploads_dir = tmp_path / "uploads"
        uploads_dir.mkdir(parents=True, exist_ok=True)
        dcm_path = tmp_path / "e2e_axial_15t.dcm"
        _make_16bit_dicom_file(dcm_path, field_strength=1.5)
        sample_png_path = tmp_path / "e2e_preview_160.png"
        cv2.imwrite(str(sample_png_path), np.full((160, 160), 140, dtype=np.uint8))

        runner_script = tmp_path / "run_uvicorn_phase16.py"
        runner_script.write_text(
            f"""import sys
from pathlib import Path
sys.path.insert(0, r"{BACKEND_ROOT}")
import uvicorn

if not {use_real_mongo!r}:
    import app.database as db_mod
    from mongomock_motor import AsyncMongoMockClient
    _mock_client = AsyncMongoMockClient()
    async def _mock_connect(mongodb_url=None, db_name=None):
        db = _mock_client[db_name or "{E2E_DB_NAME}"]
        db_mod.set_database(db)
        await db_mod.ensure_indexes(db)
        await db_mod.seed_default_admin(db)
        return db
    async def _mock_close():
        _mock_client.close()
        db_mod.set_database(None)
    db_mod.connect_to_mongo = _mock_connect
    db_mod.close_mongo_connection = _mock_close
    import app.main as main_mod
    main_mod.connect_to_mongo = _mock_connect
    main_mod.close_mongo_connection = _mock_close

uvicorn.run("app.main:app", host="127.0.0.1", port={backend_port}, log_level="warning")
""",
            encoding="utf-8",
        )

        backend_env = os.environ.copy()
        backend_env["ARTIFACTS_DIR"] = str(art_dir)
        backend_env["UPLOADS_DIR"] = str(uploads_dir)
        backend_env["MONGODB_DB_NAME"] = E2E_DB_NAME
        backend_env["CORS_ORIGINS"] = f"{frontend_base},http://localhost:{frontend_port},http://localhost:5173,http://127.0.0.1:5173"

        try:
            uvicorn_proc = subprocess.Popen(
                [sys.executable, str(runner_script)],
                cwd=str(BACKEND_ROOT),
                env=backend_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            _wait_for_http_ready(f"{backend_base}/api/health", timeout_sec=150.0, proc=uvicorn_proc)
            health_data = json.loads(
                urllib.request.urlopen(f"{backend_base}/api/health", timeout=5.0)
                .read()
                .decode("utf-8")
            )
            assert health_data["database_connected"] is True
            assert health_data["model_ready"] is True
            assert health_data["model_loaded"] is True
            print(
                f"[PASS] Live uvicorn backend ready on :{backend_port} (storage_mode={health_data.get('storage_mode')}, ping={health_data.get('db_ping_ms')}ms)"
            )

            npm_cmd = "npm.cmd" if os.name == "nt" else "npm"
            frontend_env = os.environ.copy()
            frontend_env["VITE_PROXY_TARGET"] = backend_base
            vite_proc = subprocess.Popen(
                [npm_cmd, "run", "preview", "--", "--port", str(frontend_port), "--host", "127.0.0.1"],
                cwd=str(FRONTEND_ROOT),
                env=frontend_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            _wait_for_http_ready(f"{frontend_base}/", timeout_sec=30.0)
            print(f"[PASS] Vite preview frontend ready on :{frontend_port}")

            page_errors: List[str] = []
            console_errors: List[str] = []
            server_500s: List[str] = []

            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                context = browser.new_context(
                    viewport={"width": 1440, "height": 900},
                    accept_downloads=True,
                )
                page = context.new_page()
                page.on("pageerror", lambda err: page_errors.append(str(err)))

                def _on_console(msg: ConsoleMessage) -> None:
                    if msg.type == "error":
                        txt = msg.text
                        loc_url = str((msg.location or {}).get("url") or "")
                        # Ignore third-party Google GSI origin-status notice when running on an ephemeral non-5173 port
                        if frontend_port != 5173 and (
                            "GSI_LOGGER" in txt
                            or "accounts.google.com" in txt
                            or "accounts.google.com" in loc_url
                        ):
                            return
                        console_errors.append(f"{txt} ({loc_url})" if loc_url else txt)

                def _on_response(resp: Response) -> None:
                    if resp.status >= 400:
                        if frontend_port != 5173 and "accounts.google.com" in resp.url:
                            return
                        server_500s.append(f"{resp.status} {resp.url}")

                page.on("console", _on_console)
                page.on("response", _on_response)

                # 1. Executive Landing Page (1440x900, 390x844, 360x800) & Mobile-First Auth Portal
                page.goto(f"{frontend_base}/", wait_until="networkidle")
                landing_h1 = page.locator("h1").first
                landing_h1.wait_for(timeout=8000)
                landing_title_text = (landing_h1.inner_text() or "").strip()
                assert landing_title_text == "Precision Brain MRI Tumor Classification", (
                    f"Unexpected Landing h1 title: {landing_title_text!r}"
                )
                assert "3D Lesion Localization" not in page.content(), "Legacy title suffix still present"
                _assert_no_horizontal_overflow(page, "Landing Desktop 1440x900")
                _assert_visible_buttons_touch_target(page, "Landing Desktop 1440x900")
                landing_scroll = page.evaluate("() => ({ sh: document.documentElement.scrollHeight, ih: window.innerHeight })")
                assert landing_scroll["sh"] > landing_scroll["ih"], (
                    f"LandingExperience must scroll cleanly on desktop 1440x900: {landing_scroll}"
                )
                page.get_by_text("6-Stage Hybrid Deep Learning & Binary GWO Architecture").wait_for(timeout=5000)
                page.get_by_text("Built for Multi-Slice Radiology Review & Longitudinal Tracking").wait_for(timeout=5000)
                page.get_by_role("group", name="Landing 3D Lesion Focus Presets").get_by_role(
                    "button", name="Meningioma"
                ).click()
                page.get_by_text("Meningioma • 16.2% COV").wait_for(timeout=5000)

                for mob_label, mob_vp in [("390x844", {"width": 390, "height": 844}), ("360x800", {"width": 360, "height": 800})]:
                    page.set_viewport_size(mob_vp)
                    page.wait_for_timeout(150)
                    _assert_no_horizontal_overflow(page, f"Landing Mobile {mob_label}")
                    _assert_visible_buttons_touch_target(page, f"Landing Mobile {mob_label}")

                # Enter Auth Portal via header Sign In button and verify above-the-fold order-1 mobile Auth card
                page.get_by_role("button", name="Sign In", exact=True).click()
                page.locator("#auth-email").wait_for(timeout=5000)

                frontend_env = dotenv_values(FRONTEND_ROOT / ".env")
                has_google_cid = bool(str(frontend_env.get("VITE_GOOGLE_CLIENT_ID") or "").strip())

                for mob_label, mob_vp in [("390x844", {"width": 390, "height": 844}), ("360x800", {"width": 360, "height": 800})]:
                    page.set_viewport_size(mob_vp)
                    page.wait_for_timeout(220)
                    _assert_no_horizontal_overflow(page, f"AuthPortal Mobile {mob_label}")
                    _assert_visible_buttons_touch_target(page, f"AuthPortal Mobile {mob_label}")
                    if has_google_cid:
                        g_btn = page.get_by_role("button", name="Continue with Google")
                        g_btn.wait_for(timeout=5000)
                        g_box = g_btn.bounding_box()
                        assert g_box and g_box["height"] >= 48 and (g_box["x"] + g_box["width"]) <= mob_vp["width"], (
                            f"Mobile Google redirect button clipped or undersized on {mob_label}: {g_box}"
                        )
                    mob_auth_pos = page.evaluate(
                        """() => {
                            const ih = window.innerHeight;
                            const authSec = document.querySelector("section[aria-label='Clinician Authentication']");
                            const ovSec = document.querySelector("section[aria-label='NeuroXAI Architecture Overview']");
                            const emailEl = document.querySelector("#auth-email");
                            const passEl = document.querySelector("#auth-password");
                            const submitBtn = document.querySelector("section[aria-label='Clinician Authentication'] button[type='submit']");
                            return {
                                ih,
                                authFirst: Boolean(authSec && ovSec && authSec.getBoundingClientRect().top < ovSec.getBoundingClientRect().top),
                                emailAbove: Boolean(emailEl && emailEl.getBoundingClientRect().bottom <= ih),
                                passAbove: Boolean(passEl && passEl.getBoundingClientRect().bottom <= ih),
                                submitBottom: submitBtn ? Math.round(submitBtn.getBoundingClientRect().bottom) : -1,
                                submitAbove: Boolean(submitBtn && submitBtn.getBoundingClientRect().bottom <= ih),
                            };
                        }"""
                    )
                    assert mob_auth_pos["authFirst"], f"Auth card must render first on mobile {mob_label}: {mob_auth_pos}"
                    assert mob_auth_pos["emailAbove"] and mob_auth_pos["passAbove"] and mob_auth_pos["submitAbove"], (
                        f"Auth form must fit 100% above fold on mobile {mob_label}: {mob_auth_pos}"
                    )

                # Admin Login on Desktop & Verify SidebarRail + TopContextHeader + 3D Pre-Scan Stage
                page.set_viewport_size({"width": 1440, "height": 900})
                _assert_no_horizontal_overflow(page, "AuthPortal Desktop 1440x900")
                _assert_visible_buttons_touch_target(page, "AuthPortal Desktop 1440x900")
                page.get_by_role("button", name="2 EfficientNet-B0").click()
                page.get_by_text("Branch A: Local Spatial CNN Extractor").wait_for(timeout=5000)

                page.fill("#auth-email", "admin@neuroxai.local")
                page.fill("#auth-password", "Admin@NeuroXAI2026")
                page.get_by_role("button", name="Sign In to NeuroXAI").click()
                page.get_by_text("3D Pre-Scan Command Stage").wait_for(timeout=15000)
                page.get_by_text(f"GWO 512→{expected_selected}", exact=True).wait_for(timeout=8000)
                if configured_mongo_url and ".mongodb.net" in configured_mongo_url:
                    page.get_by_text("(Atlas)").wait_for(timeout=10000)
                _assert_no_horizontal_overflow(page, "Workbench Pre-Scan Stage Desktop")

                # Verify Zero-Scroll Desktop Fit (scrollHeight <= 920px & above-fold elements)
                prescan_layout = page.evaluate(
                    """() => {
                        const sh = document.documentElement.scrollHeight;
                        const ih = window.innerHeight;
                        const sels = [
                            "button[type='submit']",
                            "section[aria-label='Interactive 3D Pre-Scan Command Stage']",
                            "section[aria-label='Instant Calibration Phantom Launchpad']",
                            "section[aria-label='Hybrid Diagnostic Pipeline Overview']",
                        ];
                        const allAbove = sels.every((s) => {
                            const el = document.querySelector(s);
                            return el && el.getBoundingClientRect().bottom <= ih;
                        });
                        return { sh, ih, allAbove };
                    }"""
                )
                assert prescan_layout["sh"] <= 920, f"Pre-Scan desktop scrollHeight {prescan_layout['sh']} > 920px"
                assert prescan_layout["allAbove"], f"Pre-Scan sections clipped below fold: {prescan_layout}"

                # Verify SidebarRail collapse (248px -> 76px) & localStorage persistence across reload
                sidebar = page.get_by_role("complementary", name="Primary Clinical Sidebar")
                expanded_box = sidebar.bounding_box()
                assert expanded_box and expanded_box["width"] >= 230, f"Unexpected expanded sidebar width: {expanded_box}"
                page.get_by_role("button", name="Collapse sidebar navigation").click()
                page.wait_for_timeout(280)
                collapsed_box = sidebar.bounding_box()
                assert collapsed_box and collapsed_box["width"] <= 90, f"Unexpected collapsed sidebar width: {collapsed_box}"
                page.reload(wait_until="networkidle")
                page.get_by_text("3D Pre-Scan Command Stage").wait_for(timeout=10000)
                reloaded_box = sidebar.bounding_box()
                assert reloaded_box and reloaded_box["width"] <= 90, "Collapsed sidebar width did not persist across reload"
                page.get_by_role("button", name="Expand sidebar navigation").click()
                page.wait_for_timeout(280)
                print("[PASS] AuthPortal, Atlas pill, SidebarRail collapse/expand persistence verified.")

                # 2. 3D Pre-Scan Command Stage + Axial/Coronal Scrubber + Calibration Launchpad + DICOM (.dcm) Upload
                focus_group = page.get_by_role("group", name="Preview 3D Anatomical Focus Presets")
                focus_group.get_by_role("button", name="Meningioma").click()

                # Test 3D Volumetric Axial / Coronal Slice-Plane Scrubber
                page.get_by_role("button", name="coronal", exact=True).click()
                page.locator("#brain-3d-slice-scrubber").fill("15")
                page.get_by_text("CORONAL +15mm").wait_for(timeout=5000)

                launchpad = page.get_by_role("region", name="Instant Calibration Phantom Launchpad")
                launchpad.get_by_role("button", name="Glioma Phantom").click()
                page.get_by_text("PHM-GLI-01", exact=True).wait_for(timeout=25000)
                page.get_by_text("3D GRAD-CAM BEACON").wait_for(timeout=10000)

                # Verify Rich Dark-Room MRI Intake Preview + Multi-Slice Thumbnail Filmstrip + Clear
                page.locator('input[type="file"]').set_input_files([str(sample_png_path), str(dcm_path)])
                preview_card = page.locator("div[aria-label='Dark-Room MRI Intake Preview']")
                preview_card.wait_for(timeout=5000)
                preview_card.get_by_text("PNG", exact=True).wait_for(timeout=5000)
                preview_card.get_by_text("160×160px", exact=True).wait_for(timeout=5000)
                filmstrip = preview_card.get_by_role("listbox", name="Queued MRI Slice Filmstrip")
                filmstrip.wait_for(timeout=5000)
                filmstrip.get_by_role("option").nth(1).click()
                preview_card.get_by_text("DICOM (.DCM) SLICE QUEUED").wait_for(timeout=5000)
                preview_card.get_by_role("button", name="Clear All (2)").click()
                preview_card.wait_for(state="hidden", timeout=5000)

                # Upload 16-bit .dcm DICOM slice -> verify Dark-Room DCM preview + auto-extracted 1.5T badge
                page.fill("#intake-patient-label", "PT-DICOM-E2E")
                page.fill("#intake-scan-code", "DCM-AX-15T")
                page.locator('input[type="file"]').set_input_files(str(dcm_path))
                preview_card.wait_for(timeout=5000)
                preview_card.get_by_text("DCM", exact=True).wait_for(timeout=5000)
                page.get_by_role("button", name="Run MRI Diagnosis").click()
                page.get_by_text("DCM-AX-15T", exact=True).wait_for(timeout=25000)
                assert page.get_by_text("DCM-AX-15T", exact=True).count() == 1, (
                    "Duplicate scan_code badge found in active scan header"
                )
                page.get_by_text("1.5T", exact=True).first.wait_for(timeout=8000)
                page.get_by_text("URGENCY RANKED (2)").wait_for(timeout=10000)
                _assert_no_horizontal_overflow(page, "Workbench Active DICOM Desktop")
                print("[PASS] Zero-scroll fold, 3D Slice Scrubber, Phantoms & DICOM 1.5T upload verified.")

                # 3. Split-Curtain + Interactive Lesion Caliper ROI + Stress-Test + Notes + PDF + ZIP
                page.get_by_role("tab", name="Split-Curtain & Opacity").click()
                slider = page.get_by_role("slider", name="Split curtain comparator divider")
                slider.wait_for(timeout=5000)
                slider.focus()
                page.keyboard.press("ArrowRight")
                page.get_by_role("tab", name="Quad-View Sync").click()
                page.get_by_text("Synchronized 4-Panel Clinical Comparison").wait_for(timeout=5000)

                # Interactive Lesion Measurement Caliper ROI & MongoDB + PDF persistence
                page.get_by_role("tab", name="Lesion Caliper").click()
                caliper_canvas = page.get_by_label("Interactive lesion measurement caliper canvas — drag to measure")
                caliper_canvas.wait_for(timeout=5000)
                page.fill("#caliper-roi-label", "E2E Caliper Major Axis")
                cbox = caliper_canvas.bounding_box()
                assert cbox and cbox["width"] > 50 and cbox["height"] > 50
                page.mouse.move(cbox["x"] + cbox["width"] * 0.30, cbox["y"] + cbox["height"] * 0.35)
                page.mouse.down()
                page.mouse.move(cbox["x"] + cbox["width"] * 0.56, cbox["y"] + cbox["height"] * 0.48, steps=6)
                page.mouse.up()
                page.get_by_text("1 ROI(s) recorded").wait_for(timeout=5000)
                page.get_by_role("button", name="Save Caliper ROI").click()
                page.get_by_text("Saved 1 caliper ROI(s) to MongoDB & PDF.").wait_for(timeout=10000)

                page.get_by_role("tab", name="Optical Loupe").click()

                page.get_by_role("button", name="Low-Field Thermal Drift").click()
                page.get_by_role("button", name="Run Artifact Stress-Test").click()
                page.get_by_text("Degraded Grad-CAM").wait_for(timeout=20000)

                page.fill("#workbench-clinical-notes", "Phase 20 E2E certification: verified DICOM & caliper ROI.")
                page.get_by_role("button", name="Save Clinical Notes").click()
                page.get_by_text("Clinical remarks saved to MongoDB.").wait_for(timeout=10000)

                # Verify active scan snapshot + localStorage persistence before/after reload
                cached_scan_raw = page.evaluate("() => window.localStorage.getItem('neuroxai_active_scan_cache') || ''")
                assert "predicted_class" in cached_scan_raw and "gradcam_url" in cached_scan_raw, (
                    f"Expected cached active scan snapshot in localStorage, got: {cached_scan_raw!r}"
                )

                # Verify reload retains saved Caliper ROI on active scan
                page.reload(wait_until="networkidle")
                page.get_by_role("tab", name="Lesion Caliper").click()
                page.get_by_text("1 ROI(s) recorded").wait_for(timeout=8000)

                # PDF Report -> confirm Measured Lesion Caliper ROIs & label appear inside PDF
                with page.expect_download(timeout=15000) as pdf_dl_info:
                    page.get_by_role("button", name="Download Clinical PDF Report").click()
                pdf_dl = pdf_dl_info.value
                pdf_path = tmp_path / pdf_dl.suggested_filename
                pdf_dl.save_as(str(pdf_path))
                assert pdf_path.stat().st_size > 5000
                pdf_reader = PdfReader(str(pdf_path))
                pdf_text = "\n".join(pg.extract_text() or "" for pg in pdf_reader.pages)
                assert "Measured Lesion Caliper ROIs" in pdf_text
                assert "E2E Caliper Major Axis" in pdf_text

                # Anonymized ZIP Case Bundle
                with page.expect_download(timeout=15000) as zip_dl_info:
                    page.get_by_role("button", name="Export Anonymized ZIP (Raw + CLAHE + Grad-CAM + JSON)").click()
                zip_dl = zip_dl_info.value
                assert zip_dl.suggested_filename.startswith("NeuroXAI_CaseBundle_SCN-")
                zip_path = tmp_path / zip_dl.suggested_filename
                zip_dl.save_as(str(zip_path))

                with zipfile.ZipFile(zip_path, "r") as zf:
                    names = set(zf.namelist())
                    assert {
                        "raw_mri.png",
                        "clahe_enhanced.png",
                        "gradcam_overlay.png",
                        "telemetry.json",
                    }.issubset(names)
                    telemetry = json.loads(zf.read("telemetry.json").decode("utf-8"))
                    assert telemetry.get("anonymized") is True
                    assert "patient_label" not in telemetry
                    assert "doctor_email" not in telemetry
                    assert "doctor_name" not in telemetry
                    assert "PT-DICOM-E2E" not in json.dumps(telemetry)
                print("[PASS] Split-Curtain, Lesion Caliper ROI (MongoDB+PDF), Stress-Test & ZIP verified.")

                # 4. Global Ctrl+K Command Palette search & tab jumps
                page.keyboard.press("Control+k")
                cmd_dialog = page.get_by_role("dialog", name="NeuroXAI Clinical Command Palette")
                cmd_dialog.wait_for(timeout=5000)
                page.fill("#command-palette-search", "PHM-GLI-01")
                cmd_dialog.get_by_text("CALIBRATION-GLIOMA").first.wait_for(timeout=8000)
                cmd_dialog.get_by_text("CALIBRATION-GLIOMA").first.click()
                cmd_dialog.wait_for(state="hidden", timeout=5000)
                page.get_by_text("PHM-GLI-01", exact=True).wait_for(timeout=10000)

                page.keyboard.press("Control+k")
                cmd_dialog.wait_for(timeout=5000)
                cmd_dialog.get_by_role("button", name="Longitudinal Follow-Up Compare").click()
                page.get_by_text("Longitudinal Follow-Up Scan Comparator").wait_for(timeout=15000)
                page.get_by_text("4-Class Differential Probability Shift").wait_for(timeout=8000)
                # Verify Volumetric Hotspot Delta Badge (Stable / progression / regression)
                delta_badge = page.locator("section[aria-label='Longitudinal Progression Telemetry']").get_by_text(
                    "Stable", exact=False
                ).or_(
                    page.locator("section[aria-label='Longitudinal Progression Telemetry']").get_by_text(
                        "progression", exact=False
                    )
                ).or_(
                    page.locator("section[aria-label='Longitudinal Progression Telemetry']").get_by_text(
                        "regression", exact=False
                    )
                )
                delta_badge.first.wait_for(timeout=5000)
                _assert_no_horizontal_overflow(page, "Longitudinal Desktop")
                print("[PASS] Global Ctrl+K Command Palette & Longitudinal Volumetric Delta verified.")

                # 5. Scan History + Peer-Review Flag + Mobile Check + Benchmarks + Admin Control
                page.get_by_role("button", name="Scan History").click()
                page.get_by_text("Scan History & Peer-Review Queue").wait_for(timeout=15000)
                page.get_by_role("button", name="Flag Review").first.click()
                page.get_by_role("button", name="Escalated").first.wait_for(timeout=8000)
                page.set_viewport_size({"width": 390, "height": 844})
                page.wait_for_timeout(200)
                _assert_no_horizontal_overflow(page, "Scan History Mobile 390x844")
                _assert_visible_buttons_touch_target(page, "Scan History Mobile 390x844")
                page.set_viewport_size({"width": 1440, "height": 900})

                # Verify real Scan History delete (MongoDB + disk removal via DELETE /api/scans/{id})
                page.fill("#history-search-input", "PHM-GLI-01")
                page.get_by_text("1 RECORD • LIVE SYNC").wait_for(timeout=8000)
                hist_del = page.locator("button[aria-label^='Delete scan SCN-']:visible").first
                hist_del.wait_for(timeout=8000)
                hist_del.click()
                hist_confirm = page.locator("button[aria-label^='Confirm delete scan SCN-']:visible").first
                hist_confirm.wait_for(timeout=5000)
                hist_confirm.click()
                page.get_by_text("0 RECORDS • LIVE SYNC").wait_for(timeout=10000)
                page.fill("#history-search-input", "")
                page.get_by_text("1 RECORD • LIVE SYNC").wait_for(timeout=10000)

                page.get_by_role("button", name="Model Benchmarks").click()
                page.get_by_text("4×4 Test Split Confusion Matrix").wait_for(timeout=15000)
                page.get_by_text("Architecture Ablation & GWO Comparison").wait_for(timeout=8000)
                page.get_by_text(f"GWO (512 → {expected_selected})", exact=True).wait_for(timeout=8000)
                page.get_by_text(expected_gwo_acc_pct, exact=False).first.wait_for(timeout=8000)
                page.get_by_text("Per-Class Diagnostic Sensitivity, Specificity & ROC-AUC").wait_for(timeout=8000)
                page.get_by_text("Rel Drop:", exact=False).first.wait_for(timeout=8000)
                assert "GWO (512 → 182)" not in page.content(), "Hardcoded 182 leaked into Benchmarks"
                chart_count = page.locator(".recharts-wrapper").count()
                assert chart_count >= 4, f"Expected >=4 Recharts charts, got {chart_count}"
                _assert_no_horizontal_overflow(page, "Benchmarks Desktop")

                for mob_label, mob_vp in [("390x844", {"width": 390, "height": 844}), ("360x800", {"width": 360, "height": 800})]:
                    page.set_viewport_size(mob_vp)
                    page.wait_for_timeout(200)
                    _assert_no_horizontal_overflow(page, f"Benchmarks Mobile {mob_label}")
                    _assert_visible_buttons_touch_target(page, f"Benchmarks Mobile {mob_label}")
                    cm_fits = page.evaluate(
                        """() => {
                            const tbl = document.querySelector("section[aria-label='4x4 Confusion Matrix'] table");
                            if (!tbl) return { ok: false };
                            const r = tbl.getBoundingClientRect();
                            return { ok: r.right <= window.innerWidth + 1, width: Math.round(r.width), vw: window.innerWidth };
                        }"""
                    )
                    assert cm_fits["ok"], f"Confusion Matrix overflowed mobile {mob_label}: {cm_fits}"
                page.set_viewport_size({"width": 1440, "height": 900})
                page.wait_for_timeout(150)

                page.get_by_role("button", name="Admin Control").click()
                page.get_by_text("Admin Control Center & Clinical Audit").wait_for(timeout=15000)
                page.get_by_text("Model Artifacts & In-Process Runtime Status").wait_for(timeout=8000)
                page.get_by_role("button", name="Reload Model Artifacts").click()
                page.get_by_text("Model artifacts reloaded in-process").wait_for(timeout=10000)
                page.fill("#admin-user-search", "admin@neuroxai.local")
                page.get_by_text("System Administrator").first.wait_for(timeout=5000)
                page.fill("#admin-user-search", "")
                page.fill("#admin-scan-search", "PT-DICOM-E2E")
                page.locator("section[aria-label='Global Scan Audit Ledger'] >> text=PT-DICOM-E2E >> visible=true").first.wait_for(timeout=5000)
                _assert_no_horizontal_overflow(page, "Admin Control Desktop")
                _assert_visible_buttons_touch_target(page, "Admin Control Desktop")

                # Verify Admin Control Center on Mobile 390x844 & 360x800 stacked cards
                for mob_label, mob_vp in [("390x844", {"width": 390, "height": 844}), ("360x800", {"width": 360, "height": 800})]:
                    page.set_viewport_size(mob_vp)
                    page.wait_for_timeout(150)
                    _assert_no_horizontal_overflow(page, f"Admin Control Mobile {mob_label}")
                    _assert_visible_buttons_touch_target(page, f"Admin Control Mobile {mob_label}")
                page.set_viewport_size({"width": 1440, "height": 900})
                page.fill("#admin-scan-search", "PT-DICOM-E2E")
                del_btn = page.locator("button[aria-label^='Delete scan SCN-']:visible").first
                del_btn.wait_for(timeout=5000)
                del_btn.click()
                confirm_btn = page.locator("button[aria-label^='Confirm delete scan SCN-']:visible").first
                confirm_btn.wait_for(timeout=5000)
                confirm_btn.click()
                page.get_by_text("cleaned 3 disk artifact(s)").wait_for(timeout=10000)
                page.fill("#admin-scan-search", "")
                print(f"[PASS] History mobile audit, Benchmarks ({chart_count} charts) & Full Admin Control Center verified.")

                # 6. Warm cached API latency measurement (< 150ms on cached route)
                warm_overview_ms = page.evaluate(
                    """async () => {
                        const token = window.localStorage.getItem('neuroxai_token');
                        await fetch('/api/admin/overview', { headers: { Authorization: 'Bearer ' + token } });
                        const t0 = performance.now();
                        const res = await fetch('/api/admin/overview', { headers: { Authorization: 'Bearer ' + token } });
                        const t1 = performance.now();
                        if (!res.ok) throw new Error('Overview latency probe failed: ' + res.status);
                        return t1 - t0;
                    }"""
                )
                assert warm_overview_ms < 150.0, f"Warm cached /api/admin/overview exceeded 150ms: {warm_overview_ms:.2f}ms"
                print(f"[PASS] Warm cached /api/admin/overview latency = {warm_overview_ms:.2f}ms (< 150ms).")

                # 7. Interactive Top-Right Clinician Dropdown + Dedicated Full-Page ProfileWorkspace + Reload Persistence
                page.get_by_role("button", name="Open clinician account menu").click()
                account_menu = page.get_by_role("menu", name="Clinician Account Menu")
                account_menu.wait_for(timeout=5000)
                page.wait_for_timeout(220)
                menu_box = account_menu.bounding_box()
                assert menu_box and menu_box["x"] >= 0 and (menu_box["x"] + menu_box["width"]) <= 1440, (
                    f"Account dropdown clipped on Desktop 1440x900: {menu_box}"
                )
                _assert_visible_buttons_touch_target(page, "Clinician Account Menu Desktop 1440x900")
                account_menu.get_by_role("menuitem", name="Admin Control Center").wait_for(timeout=3000)
                account_menu.get_by_role("menuitem", name="Profile & Security").click()

                page.get_by_text("Personal Clinical Activity Telemetry").wait_for(timeout=10000)
                page.get_by_text("Clinical Attribution Profile").wait_for(timeout=5000)
                _assert_no_horizontal_overflow(page, "ProfileWorkspace Desktop 1440x900")
                _assert_visible_buttons_touch_target(page, "ProfileWorkspace Desktop 1440x900")

                page.fill("#profile-specialization", "Director of Neuroradiology QA")
                page.get_by_role("button", name="Save Profile Changes").click()
                page.get_by_text("Clinician profile updated in MongoDB.").wait_for(timeout=10000)

                page.reload(wait_until="networkidle")
                page.get_by_text("Personal Clinical Activity Telemetry").wait_for(timeout=10000)
                page.get_by_role("region", name="Clinician Identity and Credentials").get_by_text(
                    "Director of Neuroradiology QA"
                ).wait_for(timeout=8000)
                stored_user = page.evaluate("() => window.localStorage.getItem('neuroxai_user') || ''")
                assert "Director of Neuroradiology QA" in stored_user
                print("[PASS] Top-Right Clinician Dropdown & ProfileWorkspace persistence verified.")

                # Mobile 390x844 & Compact 360x800 Top-Right Dropdown + ProfileWorkspace + SidebarRail Drawer Audit
                for mob_label, mob_vp in [("390x844", {"width": 390, "height": 844}), ("360x800", {"width": 360, "height": 800})]:
                    page.set_viewport_size(mob_vp)
                    page.wait_for_timeout(200)
                    _assert_no_horizontal_overflow(page, f"ProfileWorkspace Mobile {mob_label}")
                    _assert_visible_buttons_touch_target(page, f"ProfileWorkspace Mobile {mob_label}")

                    page.get_by_role("button", name="Open clinician account menu").click()
                    account_menu.wait_for(timeout=5000)
                    page.wait_for_timeout(220)
                    mobile_menu_box = account_menu.bounding_box()
                    assert mobile_menu_box and mobile_menu_box["x"] >= 0 and (mobile_menu_box["x"] + mobile_menu_box["width"]) <= mob_vp["width"], (
                        f"Account dropdown clipped on Mobile {mob_label}: {mobile_menu_box}"
                    )
                    _assert_visible_buttons_touch_target(page, f"Clinician Account Menu Mobile {mob_label}")
                    page.keyboard.press("Escape")
                    account_menu.wait_for(state="hidden", timeout=5000)

                page.set_viewport_size({"width": 390, "height": 844})
                page.wait_for_timeout(150)
                page.get_by_role("button", name="Open navigation sidebar").click()
                mobile_drawer = page.get_by_role("dialog", name="Mobile Navigation Drawer")
                mobile_drawer.wait_for(timeout=5000)
                _assert_visible_buttons_touch_target(page, "Mobile Navigation Drawer 390x844")
                page.keyboard.press("Escape")
                mobile_drawer.wait_for(state="hidden", timeout=5000)

                page.get_by_role("button", name="Open navigation sidebar").click()
                mobile_drawer.wait_for(timeout=5000)
                mobile_drawer.get_by_role("button", name="Diagnosis Workbench").click()
                mobile_drawer.wait_for(state="hidden", timeout=5000)
                # Both prior scans were deleted cleanly in History & Admin -> authentic empty Pre-Scan stage
                page.get_by_text("3D Pre-Scan Command Stage").wait_for(timeout=10000)
                page.get_by_role("button", name="Meningioma Phantom").click()
                page.get_by_text("3D GRAD-CAM BEACON").wait_for(timeout=20000)
                _assert_no_horizontal_overflow(page, "Workbench Mobile 390x844")
                _assert_visible_buttons_touch_target(page, "Workbench Mobile 390x844")

                # Verify sticky Mobile Quick-Action Dock (< 1024px) & Phantoms action at 360x800 too
                page.set_viewport_size({"width": 360, "height": 800})
                page.wait_for_timeout(150)
                _assert_no_horizontal_overflow(page, "Workbench Mobile 360x800")
                _assert_visible_buttons_touch_target(page, "Workbench Mobile 360x800")
                mobile_dock = page.get_by_role("navigation", name="Mobile Quick-Action Dock")
                mobile_dock.wait_for(timeout=5000)
                mobile_dock.get_by_role("button", name="Phantoms").click()
                page.get_by_text("3D Pre-Scan Command Stage").wait_for(timeout=8000)
                _assert_no_horizontal_overflow(page, "Workbench Mobile Quick-Dock PreScan 360x800")
                print("[PASS] Mobile 390x844 & 360x800 Dropdown, SidebarRail drawer, Quick-Dock & Workbench verified.")

                # 8. Red Animated Sign Out (Dropdown) & Google OAuth Managed Security Card Verification
                page.set_viewport_size({"width": 1440, "height": 900})
                page.get_by_role("button", name="Open clinician account menu").click()
                account_menu.wait_for(timeout=5000)
                account_menu.get_by_role("menuitem", name="Sign Out").click()
                page.get_by_role("button", name="Sign In to NeuroXAI").wait_for(timeout=10000)
                assert page.evaluate("() => window.localStorage.getItem('neuroxai_token')") is None

                if configured_mongo_url:
                    env_vals = dotenv_values(BACKEND_ROOT / ".env")
                    jwt_secret = str(env_vals.get("JWT_SECRET") or "").strip()
                    if jwt_secret:
                        mclient = MongoClient(configured_mongo_url, serverSelectionTimeoutMS=5000)
                        try:
                            now_utc = datetime.now(timezone.utc)
                            g_res = mclient[E2E_DB_NAME]["users"].insert_one(
                                {
                                    "full_name": "Dr. Google Clinician",
                                    "email": "google.clinician@neuroxai.local",
                                    "hashed_password": "",
                                    "role": "doctor",
                                    "auth_provider": "google",
                                    "google_sub": "e2e-google-sub-20",
                                    "specialization": "Google OAuth Neuroradiology",
                                    "is_active": True,
                                    "created_at": now_utc,
                                }
                            )
                            g_uid = str(g_res.inserted_id)
                        finally:
                            mclient.close()

                        g_token = jwt.encode(
                            {
                                "sub": g_uid,
                                "email": "google.clinician@neuroxai.local",
                                "role": "doctor",
                                "iat": int(now_utc.timestamp()),
                                "exp": int((now_utc + timedelta(minutes=60)).timestamp()),
                            },
                            jwt_secret,
                            algorithm="HS256",
                        )
                        page.evaluate(
                            "(tok) => { window.localStorage.setItem('neuroxai_token', tok); window.localStorage.setItem('neuroxai_active_tab', 'profile'); }",
                            g_token,
                        )
                        page.reload(wait_until="networkidle")
                        page.get_by_text("Google Workspace / OAuth Managed Security").wait_for(timeout=10000)
                        page.get_by_text("Authenticated via Google OAuth 2.0").wait_for(timeout=5000)
                        sec_link = page.get_by_role("link", name="Open Google Account Security")
                        sec_link.wait_for(timeout=5000)
                        assert sec_link.get_attribute("rel") == "noopener noreferrer"
                        assert page.locator("#profile-current-password").count() == 0, (
                            "Local Change Password form must not render for Google OAuth users"
                        )
                        assert page.get_by_role("button", name="Update Password").count() == 0

                        page.get_by_role("button", name="Open clinician account menu").click()
                        account_menu.wait_for(timeout=5000)
                        assert account_menu.get_by_role("menuitem", name="Admin Control Center").count() == 0
                        page.keyboard.press("Escape")
                        account_menu.wait_for(state="hidden", timeout=5000)

                        page.get_by_role("complementary", name="Primary Clinical Sidebar").get_by_role(
                            "button", name="Sign Out"
                        ).click()
                        page.get_by_role("button", name="Sign In to NeuroXAI").wait_for(timeout=10000)
                        print("[PASS] Google OAuth Managed Security Card & Red Sign-Out verified.")

                browser.close()

            assert not page_errors, f"Uncaught page errors: {page_errors}"
            assert not console_errors, f"Console errors: {console_errors}"
            assert not server_500s, f"Failed HTTP >=400 responses on valid flows: {server_500s}"
            print("[PASS] Zero pageerrors, zero console errors, zero HTTP >=400 responses.")
            print("VERDICT: PASS")
            return 0
        finally:
            _kill_process_tree(vite_proc)
            _kill_process_tree(uvicorn_proc)
            if configured_mongo_url:
                try:
                    _drop_e2e_database(configured_mongo_url, E2E_DB_NAME)
                except Exception:
                    pass


if __name__ == "__main__":
    raise SystemExit(main())

"""Full-stack live headless Chromium E2E audit for NeuroXAI (Phase 12).

Launches:
  1. Real FastAPI backend (`uvicorn` on port 8000) with isolated temp artifacts/uploads
  2. Real Vite production preview (`vite preview` on port 5173)
  3. Playwright headless Chromium exercising Desktop (1440x900) and Mobile (390x844)
     across AuthPortal, DiagnosisWorkbench, SplitCurtainComparator, ArtifactStressTestLab,
     LongitudinalComparator, ScanHistoryBrowser, ModelBenchmarksDashboard, and AdminControlCenter.

Usage:
    python backend/tests/verify_phase12_e2e.py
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
import urllib.error
import urllib.request
from pathlib import Path
from typing import List

import cv2
import keras
import numpy as np
from playwright.sync_api import ConsoleMessage, Page, Response, sync_playwright
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TESTS_DIR = Path(__file__).resolve().parent
BACKEND_ROOT = TESTS_DIR.parent
PROJECT_ROOT = BACKEND_ROOT.parent
FRONTEND_ROOT = PROJECT_ROOT / "frontend"


def _is_port_open(host: str, port: int, timeout: float = 0.8) -> bool:
    sock = socket.socket()
    sock.settimeout(timeout)
    try:
        return sock.connect_ex((host, port)) == 0
    finally:
        sock.close()


def _wait_for_http_ready(url: str, timeout_sec: float = 60.0) -> None:
    deadline = time.time() + timeout_sec
    last_err = ""
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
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


def _make_mri_png_file(path: Path, seed: int) -> None:
    rng = np.random.default_rng(seed)
    yy, xx = np.ogrid[:160, :160]
    img = np.full((160, 160), 14, dtype=np.uint8)
    skull = ((yy - 80) ** 2 + (xx - 80) ** 2) <= 58**2
    lesion = ((yy - 60) ** 2 + (xx - 92) ** 2) <= 14**2
    img[skull] = 118
    img[lesion] = 228
    noise = rng.integers(-8, 9, size=(160, 160), endpoint=True)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    ok = cv2.imwrite(str(path), img)
    if not ok:
        raise RuntimeError(f"Failed to write synthetic MRI PNG: {path}")


def _build_temp_artifacts(art_dir: Path) -> None:
    inputs = keras.Input(shape=(224, 224, 3), name="mri_input")
    x = keras.layers.Conv2D(16, 3, strides=2, padding="same", activation="relu")(inputs)
    x = keras.layers.MaxPooling2D(4)(x)
    top_act = keras.layers.Conv2D(32, 3, padding="same", activation="relu", name="top_activation")(x)
    pooled = keras.layers.GlobalAveragePooling2D()(top_act)
    fusion = keras.layers.Dense(512, activation="relu", name="fusion_features")(pooled)
    outputs = keras.layers.Dense(4, activation="softmax", name="class_probabilities")(fusion)
    model = keras.Model(inputs=inputs, outputs=outputs, name="phase12_e2e_hybrid")
    model.save(str(art_dir / "brain_hybrid_model.keras"))

    rng = np.random.default_rng(42)
    mask = np.zeros(512, dtype=bool)
    mask[:182] = True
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
            "selected_features": 182,
            "reduction_percent": 64.45,
            "best_fitness": 0.0684,
            "val_accuracy": 0.956,
            "convergence_history": [
                {"iteration": 1, "best_fitness": 0.095, "val_accuracy": 0.935, "selected_features": 234, "a": 2.0},
                {"iteration": 2, "best_fitness": 0.084, "val_accuracy": 0.944, "selected_features": 212, "a": 1.5},
                {"iteration": 3, "best_fitness": 0.077, "val_accuracy": 0.950, "selected_features": 196, "a": 1.0},
                {"iteration": 4, "best_fitness": 0.071, "val_accuracy": 0.954, "selected_features": 188, "a": 0.5},
                {"iteration": 5, "best_fitness": 0.068, "val_accuracy": 0.956, "selected_features": 182, "a": 0.0},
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
            for (const el of document.querySelectorAll('button, [role="tab"], input[type="email"], input[type="password"], input[type="text"], select')) {
                const style = window.getComputedStyle(el);
                if (style.display === 'none' || style.visibility === 'hidden') continue;
                const rect = el.getBoundingClientRect();
                if (rect.width === 0 || rect.height === 0) continue;
                if (rect.height < 43.5) {
                    items.push({ tag: el.tagName, text: (el.innerText || el.getAttribute('aria-label') || '').slice(0, 40), height: rect.height });
                }
            }
            return items;
        }"""
    )
    assert not offenders, f"Touch target < 44px at {context_label}: {offenders}"


def main() -> int:
    if _is_port_open("127.0.0.1", 8000):
        raise RuntimeError("Port 8000 is already in use; stop existing server before running E2E audit.")
    if _is_port_open("127.0.0.1", 5173):
        raise RuntimeError("Port 5173 is already in use; stop existing preview server before running E2E audit.")

    use_real_mongo = _is_port_open("127.0.0.1", 27017, timeout=0.8)
    uvicorn_proc: subprocess.Popen | None = None
    vite_proc: subprocess.Popen | None = None

    with tempfile.TemporaryDirectory(prefix="neuroxai_e2e_") as tmp:
        tmp_path = Path(tmp)
        art_dir = tmp_path / "artifacts"
        uploads_dir = tmp_path / "uploads"
        art_dir.mkdir(parents=True, exist_ok=True)
        uploads_dir.mkdir(parents=True, exist_ok=True)
        _build_temp_artifacts(art_dir)

        mri_1 = tmp_path / "patient_baseline.png"
        mri_2 = tmp_path / "patient_followup.png"
        _make_mri_png_file(mri_1, seed=101)
        _make_mri_png_file(mri_2, seed=202)

        runner_script = tmp_path / "run_uvicorn_e2e.py"
        runner_script.write_text(
            f"""import sys
from pathlib import Path
sys.path.insert(0, r"{BACKEND_ROOT}")
import app.database as db_mod
from mongomock_motor import AsyncMongoMockClient
import uvicorn

if not {use_real_mongo!r}:
    _mock_client = AsyncMongoMockClient()
    async def _mock_connect(mongodb_url=None, db_name=None):
        db = _mock_client[db_name or "neuroxai_e2e"]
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

uvicorn.run("app.main:app", host="127.0.0.1", port=8000, log_level="warning")
""",
            encoding="utf-8",
        )

        backend_env = os.environ.copy()
        backend_env["ARTIFACTS_DIR"] = str(art_dir)
        backend_env["UPLOADS_DIR"] = str(uploads_dir)
        backend_env["MONGODB_DB_NAME"] = "neuroxai_e2e"

        try:
            uvicorn_proc = subprocess.Popen(
                [sys.executable, str(runner_script)],
                cwd=str(BACKEND_ROOT),
                env=backend_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            _wait_for_http_ready("http://127.0.0.1:8000/api/health", timeout_sec=60.0)
            print("[PASS] Live uvicorn backend ready on :8000")

            npm_cmd = "npm.cmd" if os.name == "nt" else "npm"
            vite_proc = subprocess.Popen(
                [npm_cmd, "run", "preview", "--", "--port", "5173", "--host", "127.0.0.1"],
                cwd=str(FRONTEND_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            _wait_for_http_ready("http://127.0.0.1:5173/", timeout_sec=30.0)
            print("[PASS] Vite preview frontend ready on :5173")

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
                        console_errors.append(msg.text)

                def _on_response(resp: Response) -> None:
                    if resp.status >= 500:
                        server_500s.append(f"{resp.status} {resp.url}")

                page.on("console", _on_console)
                page.on("response", _on_response)

                # 1. Auth Portal (Desktop 1440x900)
                page.goto("http://127.0.0.1:5173/", wait_until="networkidle")
                _assert_no_horizontal_overflow(page, "AuthPortal Desktop 1440x900")
                _assert_visible_buttons_touch_target(page, "AuthPortal Desktop 1440x900")

                # Interactive ArchitectureNodeExplorer click
                page.get_by_role("button", name="2 EfficientNet-B0").click()
                page.get_by_text("Branch A: Local Spatial CNN Extractor").wait_for(timeout=5000)
                page.get_by_text("Continue with Google").wait_for(timeout=5000)

                # Mobile 390x844 check on AuthPortal
                page.set_viewport_size({"width": 390, "height": 844})
                _assert_no_horizontal_overflow(page, "AuthPortal Mobile 390x844")
                _assert_visible_buttons_touch_target(page, "AuthPortal Mobile 390x844")

                # Back to Desktop & Admin Login
                page.set_viewport_size({"width": 1440, "height": 900})
                page.fill("#auth-email", "admin@neuroxai.local")
                page.fill("#auth-password", "Admin@NeuroXAI2026")
                page.get_by_role("button", name="Sign In to NeuroXAI").click()
                page.get_by_text("MRI Diagnosis Workbench Ready").wait_for(timeout=10000)
                _assert_no_horizontal_overflow(page, "Workbench Empty Desktop")
                print("[PASS] AuthPortal desktop/mobile audit & Admin login verified.")

                # 2. Diagnosis Workbench: Upload MRI #1 + 4-stage filmstrip + Split-Curtain + Stress-Test + Notes + PDF
                page.fill("#intake-patient-label", "CASE-E2E-01")
                page.fill("#intake-scan-code", "AX-T1-01")
                page.locator('input[type="file"]').set_input_files(str(mri_1))
                page.get_by_role("button", name="Run MRI Diagnosis").click()

                page.get_by_text("Grad-CAM Spatial Hotspot Telemetry").wait_for(timeout=20000)
                page.get_by_text("4-Stage OpenCV Preprocessing Filmstrip").wait_for(timeout=5000)
                _assert_no_horizontal_overflow(page, "Workbench Active Scan Desktop")

                # Verify 4-stage images loaded cleanly
                img_count = page.evaluate(
                    "() => Array.from(document.querySelectorAll('img')).filter(i => i.complete && i.naturalWidth > 0).length"
                )
                assert img_count >= 5, f"Expected >=5 loaded MRI stage images, got {img_count}"

                # Switch SplitCurtainComparator modes
                page.get_by_role("tab", name="Split-Curtain & Opacity").click()
                slider = page.get_by_role("slider", name="Split curtain comparator divider")
                slider.wait_for(timeout=5000)
                slider.focus()
                page.keyboard.press("ArrowRight")

                page.get_by_role("tab", name="Quad-View Sync").click()
                page.get_by_text("Synchronized 4-Panel Clinical Comparison").wait_for(timeout=5000)

                page.get_by_role("tab", name="Optical Loupe").click()

                # Run Artifact Stress-Test Lab
                page.get_by_role("button", name="Low-Field Thermal Drift").click()
                page.get_by_role("button", name="Run Artifact Stress-Test").click()
                page.get_by_text("Degraded Grad-CAM").wait_for(timeout=20000)

                # Save clinical notes
                page.fill("#workbench-clinical-notes", "E2E audit: lesion margin localized cleanly.")
                page.get_by_role("button", name="Save Clinical Notes").click()
                page.get_by_text("Clinical remarks saved to MongoDB.").wait_for(timeout=10000)

                # Download Clinical PDF Report
                with page.expect_download(timeout=15000) as download_info:
                    page.get_by_role("button", name="Download Clinical PDF Report").click()
                download = download_info.value
                assert download.suggested_filename.startswith("NeuroXAI_Report_SCN-")
                pdf_tmp = tmp_path / download.suggested_filename
                download.save_as(str(pdf_tmp))
                assert pdf_tmp.stat().st_size > 5000
                print("[PASS] Workbench upload, 4-stage filmstrip, Split-Curtain, Stress-Test, Notes & PDF verified.")

                # 3. Upload MRI #2 -> Multi-Slice Triage Queue + Longitudinal Comparator
                page.fill("#intake-patient-label", "CASE-E2E-01")
                page.fill("#intake-scan-code", "AX-T1-02")
                page.locator('input[type="file"]').set_input_files(str(mri_2))
                page.get_by_role("button", name="Run MRI Diagnosis").click()
                page.get_by_text("URGENCY RANKED (2)").wait_for(timeout=20000)

                page.get_by_role("button", name="Compare Longitudinal").click()
                page.get_by_text("Longitudinal Follow-Up Scan Comparator").wait_for(timeout=10000)
                page.get_by_text("4-Class Differential Probability Shift").wait_for(timeout=5000)
                _assert_no_horizontal_overflow(page, "Longitudinal Desktop")
                print("[PASS] Multi-slice triage queue & Longitudinal Comparator verified.")

                # 4. Scan History Browser + Peer-Review Flagging + Mobile Viewport Check
                page.get_by_role("button", name="Scan History").click()
                page.get_by_text("Scan History & Peer-Review Queue").wait_for(timeout=10000)
                page.get_by_role("button", name="Flag Review").first.click()
                page.get_by_role("button", name="Escalated").first.wait_for(timeout=5000)
                _assert_no_horizontal_overflow(page, "Scan History Desktop")

                page.set_viewport_size({"width": 390, "height": 844})
                page.wait_for_timeout(200)
                _assert_no_horizontal_overflow(page, "Scan History Mobile 390x844")
                _assert_visible_buttons_touch_target(page, "Scan History Mobile 390x844")
                page.set_viewport_size({"width": 1440, "height": 900})
                print("[PASS] Scan History & Peer-Review desktop/mobile audit verified.")

                # 5. Model Benchmarks Dashboard (Recharts + 4x4 Confusion Matrix)
                page.get_by_role("button", name="Model Benchmarks").click()
                page.get_by_text("4×4 Test Split Confusion Matrix").wait_for(timeout=10000)
                chart_count = page.locator(".recharts-wrapper").count()
                assert chart_count >= 4, f"Expected >=4 Recharts charts, got {chart_count}"
                _assert_no_horizontal_overflow(page, "Benchmarks Desktop")
                print(f"[PASS] Model Benchmarks Dashboard verified ({chart_count} Recharts charts).")

                # 6. Admin Control Center + Reload Session Persistence
                page.get_by_role("button", name="Admin Control").click()
                page.get_by_text("Admin Control Center & Clinical Audit").wait_for(timeout=10000)
                page.get_by_text("Escalated Peer-Review Queue").wait_for(timeout=5000)
                page.get_by_text("User & Role Governance").wait_for(timeout=5000)
                _assert_no_horizontal_overflow(page, "Admin Control Desktop")

                # Browser reload persists localStorage JWT & active tab
                page.reload(wait_until="networkidle")
                page.get_by_text("Admin Control Center & Clinical Audit").wait_for(timeout=10000)
                print("[PASS] Admin Control Center & localStorage reload persistence verified.")

                browser.close()

            assert not page_errors, f"Uncaught page errors: {page_errors}"
            assert not console_errors, f"Console errors: {console_errors}"
            assert not server_500s, f"HTTP >=500 responses: {server_500s}"
            print("[PASS] Zero pageerrors, zero console errors, zero HTTP 500 responses.")
            print("VERDICT: PASS")
            return 0
        finally:
            _kill_process_tree(vite_proc)
            _kill_process_tree(uvicorn_proc)


if __name__ == "__main__":
    raise SystemExit(main())

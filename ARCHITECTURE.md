# NeuroXAI — System Architecture

## 1. End-to-End Architecture Overview

```mermaid
flowchart LR
    subgraph Offline["Offline Training Pipeline (training/)"]
        DS["Brain MRI Dataset (1300/Class = 5200 Train)"] --> PREP_TR["4-Stage OpenCV Preprocessing + .npy Cache"]
        PREP_TR --> HYBRID_TR["EfficientNet-B0 + ViT + SE Fusion"]
        HYBRID_TR --> GWO["Binary Grey Wolf Optimizer (512 -> Selected Mask)"]
        GWO --> EXPORT["Export Artifacts (backend/artifacts/)"]
    end

    subgraph Runtime["Single-Terminal Backend (uvicorn :8000)"]
        API["FastAPI App (app/main.py)"] --> AUTH["JWT + Bcrypt + Google OAuth"]
        API --> PRED["In-Process NeuroXAIPredictor"]
        PRED --> CAM["Grad-CAM + Spatial Telemetry"]
        API --> DISK["Local Disk (/uploads/{raw,clahe,gradcam})"]
        API --> MONGO["MongoDB (neuroxai: users, scans)"]
        API --> PDF["ReportLab 1-Page Clinical PDF"]
    end

    subgraph Client["React + Vite Frontend (:5173)"]
        UI["SidebarRail + TopContextHeader Shell"] --> PAGES["Workbench / Longitudinal / History / Benchmarks / Admin / Profile"]
        PAGES --> LS["localStorage Session, Active Scan & Sidebar Sync"]
        PAGES --> API
    end

    EXPORT --> PRED
```

---

## 2. 4-Stage Clinical MRI Preprocessing Specification

Implemented identically in `training/preprocessing.py` (offline) and `backend/app/ml/preprocessing.py` (runtime, zero cross-package imports), with additional `pydicom` `.dcm` 12/16-bit slice normalization + `MagneticFieldStrength` extraction at runtime:

1. **Grayscale Conversion & Bilinear Resize:** Decodes uploaded bytes/files to 2D `uint8` grayscale and scales via `cv2.INTER_LINEAR` to `(224, 224)`.
2. **Gaussian Denoising:** Applies `cv2.GaussianBlur(..., (5, 5), sigmaX=1.0)` to suppress high-frequency thermal coil speckle.
3. **CLAHE Contrast Enhancement:** Applies `cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))` to normalize local tumor boundary contrast.
4. **Min–Max Normalization & 3-Channel Stack:** Scales pixel intensities strictly to `[0.0, 1.0]` with a constant-image divide-by-zero guard and stacks into `(224, 224, 3)` `float32`.

---

## 3. Dual-Branch Hybrid Model & Grey Wolf Optimization

- **Branch A — Local Spatial CNN (`training/model.py`):** Rescales `[0.0, 1.0]` inputs to `[0, 255]` (`Rescaling(255.0)`) for `EfficientNetB0(include_top=False, pooling="avg")` (`input_tensor` flattened directly into the functional graph so `top_activation` `(7, 7, 1280)` remains directly accessible), projected via `Dense(256)` + `BatchNormalization` + `Dropout(0.30)`.
- **Branch B — Global Patch ViT (`training/model.py`):** Splits input into `16×16` patches (`Conv2D(128, 16, strides=16)` → `196` tokens of dim `128`), adds learnable positional embeddings (`Embedding(196, 128)`), processes through 2 pre-norm Transformer encoder blocks (`4` attention heads, `GELU` MLP, residual connections), and pools via `GlobalAveragePooling1D` → `256-D`.
- **Attention Fusion & GWO (`training/gwo_selector.py`):** Concatenates Branch A and Branch B (`512-D`), gates channels via Squeeze-and-Excitation (`fusion_features` `512-D`), and runs binary GWO (`n_wolves=12`, `max_iter=20`, `seed=42`) optimizing:
  $$\text{Fitness} = 0.92 \times (1 - \text{ValAccuracy}) + 0.08 \times \left(\frac{\text{SelectedFeatures}}{512}\right)$$
  fitting a regularized `StandardScaler` + `LogisticRegression` classifier persisted as `gwo_mask.npy` and `gwo_classifier.pkl`.

---

## 4. Grad-CAM Telemetry & ReportLab PDF Pipeline

- **Grad-CAM (`backend/app/ml/gradcam.py`):** Computes channel-pooled `tf.GradientTape` gradients w.r.t. `top_activation` (falling back to spatial activation energy if gradients vanish), blends `COLORMAP_JET` (`alpha=0.42`) onto the `224×224` CLAHE image, and extracts `gradcam_metrics`:
  - `peak_activation`: Maximum normalized attention intensity (`0.0–1.0`).
  - `hotspot_coverage_pct`: Percentage of foreground brain tissue pixels (`clahe > 10`) exceeding `0.55`.
  - `primary_quadrant`: Center-of-mass anatomical localization (`Left/Right Frontal/Anterior`, `Left/Right Parieto-Occipital/Posterior`, or `Central / Sellar Midline`).
- **Clinical PDF & Anonymized ZIP Case Bundles (`backend/app/services/pdf_service.py`, `scan_routes.py`):** Renders single-page A4 ReportLab clinical PDFs (including **Measured Lesion Caliper ROIs**) and streams anonymized `ZIP_DEFLATED` research bundles (`GET /api/scans/{scan_id}/bundle` containing `raw_mri.png`, `clahe_enhanced.png`, `gradcam_overlay.png`, and `telemetry.json` stripped of `patient_label` and clinician identifiers).
- **Interactive 3D Slice Scrubber, Lesion Caliper, Executive Landing & Mobile-First Shell (`frontend/src/`):** Renders `LandingExperience.tsx` (scrollable split hero, 6-stage pipeline explorer, live `/api/benchmarks` evaluation telemetry strip, radiologist workflow overview & interactive 3D preset explorer), `AuthPortal.tsx` (`order-1` above-the-fold mobile authentication below a `56px` brand bar, desktop `SingleInitGoogleButton` ID-token popup + mobile `< 768px` full-page OAuth2 redirect with `access_token` hash exchange in `AuthContext.tsx` and backend `/api/auth/google` dual `id_token`/`access_token` verification, `Cross-Origin-Opener-Policy: same-origin-allow-popups` in `vite.config.ts` & `vercel.json`), `SidebarRail.tsx` (`248px`/`76px` desktop + mobile drawer + institutional crimson animated `Sign Out`), slim `TopContextHeader.tsx` with interactive top-right clinician dropdown (`Profile & Security`, `Ctrl+K` Command Palette, `Admin Control Center`, and matching crimson `Sign Out`), dedicated full-page `ProfileWorkspace.tsx` (`PATCH /api/auth/{profile,password}` plus Google OAuth Managed Security Card when `auth_provider === "google"`), `ModelBenchmarksDashboard.tsx` (responsive ablation comparison grid, `240px`/`300px` Recharts panels, perturbation relative accuracy degradation strip, Per-Class Precision/Sensitivity/Specificity/F1/ROC-AUC table, and compact mobile-safe 4×4 Confusion Matrix), `Brain3DLocalizationStage.tsx` (Three.js cortical hemisphere + Axial/Coronal `-45mm..+45mm` slice-plane scrubber + quadrant-mapped beacon), `TiltCard.tsx` (GPU spring tilt + specular sheen across Profile, Benchmarks, Longitudinal, History, and Admin KPIs), `SplitCurtainComparator.tsx` drag-to-measure Lesion Caliper (`PATCH /api/scans/{scan_id}/annotations`), sticky Mobile Quick-Action Dock, `CommandPalette.tsx` (`Ctrl+K`), and 1-click `<canvas>` T1-contrast Calibration Phantoms (`mriPhantoms.ts`).

---

## 5. Hybrid Storage & 2-Role RBAC Security

- **Hybrid Local + Cloud Routing (`config.py`, `main.py`, `frontend/src/lib/api.ts`, `vercel.json`):** `Settings.cors_origins` merges `FRONTEND_ORIGINS` (`https://neuro-xai-five.vercel.app,http://localhost:5173,http://127.0.0.1:5173`) + `CORS_ORIGINS` alongside `allow_origin_regex=r"https://neuro-xai-.*\.vercel\.app"`. Frontend `API_BASE_URL` uses Vite `/api` + `/uploads` proxying on `localhost` / `127.0.0.1` and routes non-localhost origins cleanly to `VITE_API_BASE_URL` (defaulting safely to `https://neuroxai-v0vt.onrender.com`), with `resolveMediaUrl()` prefixing `/uploads/...` assets and automatic cold-start wake-up retries (`502`/`503`/`504`).
- **Local Disk (`/uploads`):** `StorageService` (`backend/app/services/storage_service.py`) writes PNGs atomically to `backend/uploads/{raw,clahe,gradcam}/<scan_id>.png` with path-traversal protection, served statically via `CachedUploadsStaticFiles` (`/uploads`, `Cache-Control: public, max-age=31536000, immutable`).
- **MongoDB (`neuroxai`) & TTL Caching:** Pooled `AsyncIOMotorClient` (`maxPoolSize=30`, `minPoolSize=2`), strictly 3 collections (`users`, `scans`, and `audit_logs`) with indexes `users.email` (unique), `scans` `(user_id, created_at: -1)`, and `audit_logs` `(created_at: -1)`, plus thread-safe `TTLCache` (`backend/app/services/cache_service.py`) caching `benchmarks` (`60s`) and `admin/overview` + `admin/users` (`15s`) with automatic mutation invalidation and `GZipMiddleware`.
- **Browser `localStorage`:** Persists `neuroxai_token`, `neuroxai_user`, `neuroxai_active_scan_id`, `neuroxai_active_scan_cache` (metadata + `112×112` compressed JPEG thumbnail snapshot guarded against `QuotaExceededError`), `neuroxai_active_tab`, and `neuroxai_sidebar_collapsed` (`frontend/src/lib/storage.ts`).
- **2-Role RBAC (`backend/app/security.py` & `admin_routes.py`):**
  - `doctor`: Restricted strictly to scans where `scan.user_id == current_user.id` across history, detail, stress-test, notes, peer-review, and PDF export (`403` on all `/api/admin/*` endpoints).
  - `admin`: Global visibility across all scans, user filtering, role promote/demote governance (`PATCH /api/admin/users/{id}/role`, self-demotion blocked), user activation/deactivation (`PATCH /api/admin/users/{id}/toggle`, self-deactivation blocked), scan deletion with MongoDB + local `/uploads/` PNG cleanup (`DELETE /api/admin/scans/{scan_id}`), and in-process model artifacts inspection/reload (`GET/POST /api/admin/artifacts`).

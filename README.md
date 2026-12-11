# NeuroXAI — Explainable Hybrid Deep Learning Platform for Brain MRI Tumor Classification

**NeuroXAI** is a standalone clinical decision-support system for 4-class brain MRI tumor classification (**Glioma**, **Meningioma**, **Pituitary**, and **No-Tumor**). It pairs a dual-branch **EfficientNet-B0 + Vision Transformer (ViT)** network, **Squeeze-and-Excitation Attention Fusion**, and **Grey Wolf Optimization (GWO)** feature selection with **Grad-CAM** spatial localization telemetry, live artifact stress-testing, longitudinal follow-up comparison, and single-page clinical PDF reporting.

---

## Key Clinical Capabilities

- **4-Stage OpenCV MRI Preprocessing:** Grayscale bilinear resize (`224×224`) → Gaussian denoising (`5×5`, `σ = 1.0`) → CLAHE contrast enhancement (`clipLimit = 2.0`, `8×8` grid) → Min–Max normalization (`[0.0, 1.0]`, `float32`).
- **Executive Landing Experience & Above-the-Fold Mobile-First Auth (`LandingExperience.tsx`, `AuthPortal.tsx`):** Unauthenticated visitors arrive at an institutional neuro-oncology entry portal with a sticky glassmorphic top bar (`Sign In` & `Launch Workstation` CTAs), interactive Three.js 3D anatomical preview presets, scrollable 6-stage pipeline breakdown, live `/api/benchmarks` evaluation strip, radiologist workflow overview, and Render cold-start wake telemetry, while `< 1024px` mobile viewports place the Sign-In / Doctor Registration / Google OAuth card `order-1` cleanly above the fold (`390×844` & `360×800`).
- **Collapsible Left-Rail Workstation, Slim Context Header & Executive Clinician Controls:** Responsive desktop collapsible sidebar (`248px` ↔ `76px` with persistent `localStorage` state) and mobile slide-over drawer (`SidebarRail.tsx`), slim context header (`TopContextHeader.tsx`) with `Ctrl+K` command trigger, `Phantoms` shortcut, frosted-glass top-right clinician account dropdown (`Profile & Security`, `Command Palette`, `Admin Control Center`, and institutional crimson animated `Sign Out` synchronized with `SidebarRail`), plus an interactive **3D Pre-Scan Command Stage** inside the Workbench.
- **Multi-Slice Batch Triage, DICOM (`.dcm`) Ingestion, Calibration Phantoms & Lesion Caliper:** Upload up to 10 PNG/JPG/WEBP/BMP images or 12/16-bit `.dcm` DICOM slices (`pydicom`, auto-extracting `MagneticFieldStrength`), or launch 1-click synthetic 256×256 T1-contrast **Calibration Phantoms** (*Glioma*, *Meningioma*, *Pituitary*, *Healthy Cortex*) via `/api/analyze` (`POST /api/predict` alias), inspected with a `2.5×` `MagneticLoupeViewer`, Split-Curtain & Opacity Mixer, synchronized Quad-View, interactive drag-to-measure **Lesion Caliper ROI** tool (`PATCH /api/scans/{scan_id}/annotations`), and real MongoDB + local disk deletion (`DELETE /api/scans/{scan_id}`).
- **3D Volumetric Brain Localization & Axial/Coronal Slice Scrubber:** Renders an interactive Three.js cortical hemisphere + pulsing tumor beacon (`TiltCard` spring physics + specular sheen across Workbench, Profile, Longitudinal, History, and Benchmarks KPIs + `-45mm..+45mm` slice-plane scrubber) alongside `peak_activation`, tissue-masked `hotspot_coverage_pct` (`> 0.55`), and `primary_quadrant`, embedded with saved caliper ROIs into single-page ReportLab clinical PDF reports.
- **Sticky Mobile Quick-Action Dock & Responsive Ergonomics:** Desktop (`1440×900`) fits the Pre-Scan 3D Command Stage, Launchpad, Pipeline Strip, and Upload CTA cleanly above the fold (`scrollHeight <= 900px`), while Mobile (`< 1024px`) adds a sticky bottom Quick-Action Dock (`Upload`, `Phantoms`, `3D Brain`, `PDF`).
- **Dedicated Profile & Google OAuth Managed Security Workspace, Case Bundle ZIP & `Ctrl+K` Command Palette:** Full-page **Profile & Security Workspace** (`ProfileWorkspace.tsx`) with live personal scan activity telemetry, conditional **Google Workspace / OAuth Managed Security Card** (`auth_provider === "google"`, hiding local password forms and linking to `https://myaccount.google.com/security`), MongoDB profile/password updates (`PATCH /api/auth/profile`, `PATCH /api/auth/password`), de-identified ZIP exports (`GET /api/scans/{scan_id}/bundle`), and global `Ctrl+K` workspace/scan navigation.
- **MongoDB Pooling, TTL Caching & Compression:** Tuned Motor connection pooling, compound query indexes, thread-safe backend/frontend TTL caching (`cache_service.py`), GZip compression, immutable `/uploads` cache headers, and route code-splitting.
- **Artifact Robustness Stress-Test Lab:** Simulates Gaussian sensor noise, scanner optical blur, and directional patient motion against stored raw scans via `POST /api/scans/{scan_id}/stress-test`.
- **Longitudinal Follow-Up Comparator:** Side-by-side `Scan A` (Baseline) vs. `Scan B` (Follow-Up) comparison with synchronized pointer reticles, confidence deltas, and volumetric hotspot progression/regression delta badges.
- **Role-Based Clinical Governance & Google OAuth (`COOP` + Identity Security):** Supports email/password (`bcrypt` + `HS256` JWT) and Google ID Token login (`Continue with Google` wired via matching `GOOGLE_CLIENT_ID` / `VITE_GOOGLE_CLIENT_ID`, `Cross-Origin-Opener-Policy: same-origin-allow-popups` in Vite & `frontend/vercel.json`, `clock_skew_in_seconds=10`, and origin diagnostics in `AuthPortal.tsx`), enforcing strict `doctor` own-scan isolation vs. full **Admin Control Center** (`admin_routes.py` & `AdminControlCenter.tsx`: KPIs, user filter, `doctor` ↔ `admin` role promote/demote with self-protection, account toggle, scan audit search + MongoDB & disk deletion `DELETE /api/admin/scans/{id}`, and runtime model artifacts inspection/reload).

---

## Quickstart Setup

### 1. Environment Configuration
Create `backend/.env` from `backend/.env.example`:
```env
MONGODB_URL=mongodb://localhost:27017
MONGODB_DB_NAME=neuroxai
JWT_SECRET=replace-with-a-long-random-secret-key
JWT_ALGORITHM=HS256
ACCESS_TOKEN_EXPIRE_MINUTES=720
GOOGLE_CLIENT_ID=
ARTIFACTS_DIR=./artifacts
UPLOADS_DIR=./uploads
CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173
```

*(Optional for Google Sign-In)* Create `frontend/.env` from `frontend/.env.example`:
```env
VITE_API_BASE_URL=http://localhost:8000
VITE_GOOGLE_CLIENT_ID=
```

### 2. Offline Model Training & Exported Production Artifacts
`backend/artifacts/` ships with the trained production artifacts (`brain_hybrid_model.keras`, `gwo_mask.npy`, `gwo_classifier.pkl`, `benchmarks.json`) trained on the balanced 5,200-image training split (`1,300/class`, EarlyStopping converged at **Epoch 20** with `Baseline Hybrid Test Acc = 94.88%`, **`Hybrid + GWO Test Acc = 95.19%`**, **`Macro ROC-AUC = 99.18%`**, and **`136 / 512` GWO features**). To re-train from scratch:

```powershell
pip install -r training/requirements.txt
python training/train.py --dataset "<PATH_TO_BRAIN_MRI_DATASET>" --train-per-class 1300 --epochs 30 --batch-size 16 --gwo-iters 20 --gwo-wolves 12 --output-dir backend/artifacts
```

### 3. Single-Terminal Backend + In-Process AI Runtime
```powershell
cd backend
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```
The FastAPI server starts on `http://localhost:8000`, connects to MongoDB (`neuroxai`), seeds the default administrator if absent, mounts `/uploads` statically, and loads `backend/artifacts/` in-process.

### 4. Frontend Development Server
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`.

### Default Administrator Credentials
- **Email:** `admin@neuroxai.local`
- **Password:** `Admin@NeuroXAI2026`
- **Doctor Accounts:** Register directly on the `Doctor Registration` tab or sign in via `Continue with Google` (when `GOOGLE_CLIENT_ID` / `VITE_GOOGLE_CLIENT_ID` are configured with your origin in Google Cloud Console Authorised JavaScript Origins, e.g. `http://localhost:5173`).

---

## Live & Local Deployment Architecture
- **Live Frontend (Vercel):** https://neuro-xai-five.vercel.app
- **Live Backend + AI API (Render):** https://neuroxai-v0vt.onrender.com (Health check: `GET /api/health`)
- **Local Development:** Frontend `http://localhost:5173` + Backend `http://127.0.0.1:8000` (environment-aware resolution in `frontend/src/lib/api.ts` works seamlessly in both environments with zero code edits).

### Deployment Environment Variables (Render + Vercel)
- **Backend (Render Web Service):**
  - Root directory: `backend/` | Build: `pip install -r requirements.txt` | Start: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
  - Environment variables:
    - `MONGODB_URL` = Atlas connection string
    - `MONGODB_DB_NAME` = `neuroxai`
    - `JWT_SECRET` = cryptographic secret
    - `GOOGLE_CLIENT_ID` = Web OAuth 2.0 Client ID
    - `FRONTEND_ORIGINS` = `https://neuro-xai-five.vercel.app,http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173`
- **Frontend (Vercel):**
  - Root directory: `frontend/` | Configured with `frontend/vercel.json` (`Cross-Origin-Opener-Policy: same-origin-allow-popups`, `Referrer-Policy: strict-origin-when-cross-origin`, SPA fallback rewrite)
  - Environment variables:
    - `VITE_API_BASE_URL` = `https://neuroxai-v0vt.onrender.com`
    - `VITE_GOOGLE_CLIENT_ID` = same Web OAuth 2.0 Client ID as `GOOGLE_CLIENT_ID`
- **Google Cloud Console — Authorised JavaScript Origins & Redirect URIs:**
  - `https://neuro-xai-five.vercel.app`
  - `http://localhost:5173`
  - `http://127.0.0.1:5173`
  - *(Mobile viewports `< 768px` use full-page OAuth2 redirect returning to `window.location.origin` to prevent `/gsi/transform` popup breaks, so list each origin in both Authorised JavaScript Origins and Authorised Redirect URIs.)*

---

## Verification Commands
```powershell
# Backend unit & API integration tests
python -m pytest backend/tests -v

# Live full-stack Playwright Chromium E2E audit
python backend/tests/verify_phase16_e2e.py

# Frontend typecheck & production bundle
cd frontend
npx tsc --noEmit
npm run build
```

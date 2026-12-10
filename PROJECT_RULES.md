# NeuroXAI — Project Rules & Architectural Governance

## 1. Standalone Isolation
- `NeuroXAI` is completely separate from `CliniXAI` and any other project on the machine.
- Dedicated workspace root: `C:\Users\Vamshikrishna\Desktop\NeuroXAI`.
- Dedicated Git repository, dedicated MongoDB database (`neuroxai`), dedicated backend port (`8000`), and dedicated frontend dev port (`5173`).
- Zero shared runtime state, zero cross-project imports, and zero modifications to `CliniXAI`.

## 2. Zero Mocks / Real Execution
- Every authentication flow, 4-stage MRI preprocessing pipeline, hybrid EfficientNet-B0 + ViT + Attention Fusion + GWO inference, Grad-CAM heatmap overlay, artifact stress-test slider, and ReportLab PDF export must execute real computation and real persistence.
- No hardcoded predictions, no fake latency timers, no stubbed API responses, and no placeholder ML outputs.

## 3. Training vs. Single-Terminal Runtime Separation
- Offline model training, dataset preprocessing/caching, and GWO optimization live strictly inside `NeuroXAI/training/`.
- Training exports frozen production artifacts (`brain_hybrid_model.keras`, `gwo_mask.npy`, `gwo_classifier.pkl`, `benchmarks.json`) to `NeuroXAI/backend/artifacts/`.
- At runtime, **one single backend terminal** (`uvicorn app.main:app --reload --port 8000`) runs both the FastAPI server and the in-process AI model, while **one single frontend terminal** (`npm run dev`) runs the React UI.

## 4. Hybrid Storage Architecture
- **Local Disk (`/uploads`):** Uploaded raw MRI scans, CLAHE-enhanced images, and Grad-CAM PNG overlays are automatically persisted on local disk under:
  - `backend/uploads/raw/`
  - `backend/uploads/clahe/`
  - `backend/uploads/gradcam/`
  and served statically by FastAPI via `/uploads`.
- **MongoDB (`neuroxai`):** Structured user profiles, scan metadata, class probability distributions, Grad-CAM/artifact paths, and clinical notes persist in MongoDB database `neuroxai`.
- **Browser `localStorage`:** Active JWT session token and last-opened scan ID persist in browser `localStorage` for seamless reload continuity.

## 5. Strict 2-Role RBAC
- **`doctor`**: Views, analyzes, stress-tests, annotates, and exports **only their own** uploaded scans.
- **`admin`**: Full system-wide visibility across all scans uploaded by every user, user account governance (activate/deactivate), and real model benchmark dashboards.
- Enforced server-side via JWT claims and FastAPI dependency guards on every protected endpoint.

## 6. Minimal Markdown Policy & Skill Discipline
- Keep Markdown documentation minimal and structured: ONLY `PROJECT_RULES.md` and `PHASE_PLAN.md` in the root during build phases (plus final `README.md` / `ARCHITECTURE.md` in Phase 10). Never create a `phases/` folder or per-phase `.md` files.
- Enforce `Gravitas` engineering reliability standards (ground before mutating, stay in scope, evidence-backed verification, zero exact-retries) across all backend, ML, and verification phases.
- Enforce `UI/UX Pro Max` and spatial motion discipline across all frontend phases.

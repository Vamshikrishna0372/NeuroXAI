import { useEffect, useState } from "react";
import {
  AlertCircle,
  ArrowRight,
  Brain,
  Calendar,
  Cpu,
  Download,
  FlaskConical,
  GitCompareArrows,
  Layers,
  Loader2,
  Sparkles,
  Stethoscope,
  UploadCloud,
} from "lucide-react";
import { ApiError, apiClient, resolveAssetUrl } from "../lib/api";
import { formatClinicalTimestamp } from "../lib/clinical";
import {
  MRI_CALIBRATION_PHANTOMS,
  type MriPhantomPreset,
  generateMriPhantomFile,
} from "../lib/mriPhantoms";
import { type ActiveScanCacheSnapshot, sessionStorageSync } from "../lib/storage";
import type { ScanRecord } from "../types/api";
import { Brain3DLocalizationStage } from "./ui/Brain3DLocalizationStage";
import { SpatialTiltStage } from "./ui/SpatialTiltStage";
import { TiltCard } from "./ui/TiltCard";
import { ArtifactStressTestLab } from "./workbench/ArtifactStressTestLab";
import { DiagnosisTelemetryPanel } from "./workbench/DiagnosisTelemetryPanel";
import { MultiSliceTriageQueue } from "./workbench/MultiSliceTriageQueue";
import {
  type FilmstripStageKey,
  PreprocessingFilmstrip,
} from "./workbench/PreprocessingFilmstrip";

interface DiagnosisWorkbenchProps {
  activeScanId: string | null;
  phantomStageSignal?: number;
  onActiveScanChange: (scanId: string | null) => void;
  onCompareLongitudinal?: (scanId: string) => void;
}

const PREVIEW_QUADRANTS = [
  {
    id: "glioma",
    label: "Left Frontal / Anterior",
    cls: "Glioma",
    coverage: 18.5,
  },
  {
    id: "meningioma",
    label: "Right Parieto-Occipital / Posterior",
    cls: "Meningioma",
    coverage: 16.2,
  },
  {
    id: "pituitary",
    label: "Central / Sellar Midline",
    cls: "Pituitary",
    coverage: 11.4,
  },
  {
    id: "notumor",
    label: "Central / Sellar Midline",
    cls: "No-Tumor",
    coverage: 3.0,
  },
] as const;

function buildPipelineSteps(selectedFeatures?: number, totalFeatures?: number) {
  const total = totalFeatures && totalFeatures > 0 ? totalFeatures : 512;
  const gwoTitle =
    selectedFeatures && selectedFeatures > 0
      ? `GWO ${total}→${selectedFeatures}`
      : "GWO Swarm Mask";
  return [
    {
      step: "01",
      title: "OpenCV 4-Stage CLAHE",
      detail: "224×224 resize, 5×5 Gaussian, CLAHE clip=2.0",
      icon: Layers,
    },
    {
      step: "02",
      title: "EfficientNet-B0 + ViT",
      detail: "Local CNN (256-D) + Global Patch Attention (256-D)",
      icon: Cpu,
    },
    {
      step: "03",
      title: gwoTitle,
      detail: "Binary Grey Wolf swarm compaction & SE gating",
      icon: Sparkles,
    },
    {
      step: "04",
      title: "Grad-CAM & PDF",
      detail: "Anatomical quadrant telemetry & ReportLab export",
      icon: FlaskConical,
    },
  ] as const;
}

function buildOptimisticScanFromCache(snap: ActiveScanCacheSnapshot): ScanRecord {
  const thumbFallback = snap.thumbnail_data_url
    ? {
        original: snap.thumbnail_data_url,
        gradcam: snap.thumbnail_data_url,
      }
    : undefined;
  return {
    id: snap.scan_id,
    scan_id: snap.scan_id,
    scan_code: snap.scan_code,
    user_id: "",
    doctor_name: snap.doctor_name,
    doctor_email: "",
    patient_label: snap.patient_label,
    tesla_strength: snap.tesla_strength,
    original_filename: snap.filename,
    predicted_class: snap.predicted_class,
    confidence: snap.confidence,
    probabilities: snap.probabilities,
    selected_features: snap.selected_features,
    total_features: snap.total_features,
    inference_time_ms: snap.inference_time_ms,
    raw_image_url: snap.image_url,
    clahe_image_url: snap.clahe_url,
    gradcam_image_url: snap.gradcam_url,
    stages_data_urls: thumbFallback,
    clinical_notes: "",
    created_at: snap.created_at,
  };
}

export function DiagnosisWorkbench({
  activeScanId,
  phantomStageSignal = 0,
  onActiveScanChange,
  onCompareLongitudinal,
}: DiagnosisWorkbenchProps) {
  const [activeScan, setActiveScan] = useState<ScanRecord | null>(() => {
    const cached = sessionStorageSync.getActiveScanCache();
    if (cached && (!activeScanId || cached.scan_id === activeScanId)) {
      return buildOptimisticScanFromCache(cached);
    }
    return null;
  });
  const [triageBatch, setTriageBatch] = useState<ScanRecord[]>([]);
  const [selectedStage, setSelectedStage] = useState<FilmstripStageKey>("gradcam");
  const [isHydrating, setIsHydrating] = useState<boolean>(() => {
    const cached = sessionStorageSync.getActiveScanCache();
    return !(cached && (!activeScanId || cached.scan_id === activeScanId));
  });
  const [hydrateError, setHydrateError] = useState<string | null>(null);
  const [previewIdx, setPreviewIdx] = useState<number>(0);
  const [runningStagePhantomId, setRunningStagePhantomId] = useState<string | null>(null);
  const [phantomError, setPhantomError] = useState<string | null>(null);
  const [dockExportingPdf, setDockExportingPdf] = useState(false);
  const [gwoDims, setGwoDims] = useState<{ selected: number; total: number }>({
    selected: 0,
    total: 512,
  });

  useEffect(() => {
    let active = true;
    apiClient
      .getHealth()
      .then((res) => {
        if (!active) return;
        setGwoDims({
          selected: res.selected_features || 0,
          total: res.total_features || 512,
        });
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, []);

  const pipelineSteps = buildPipelineSteps(gwoDims.selected, gwoDims.total);

  useEffect(() => {
    if (phantomStageSignal > 0) {
      setActiveScan(null);
      setIsHydrating(false);
    }
  }, [phantomStageSignal]);

  // Hydrate active scan from localStorage scan_id or fall back to newest scan in history
  useEffect(() => {
    let mounted = true;

    const hydrate = async () => {
      if (
        activeScan &&
        activeScan.scan_id === activeScanId &&
        activeScan.stages_data_urls?.clahe
      ) {
        setIsHydrating(false);
        return;
      }

      if (!activeScan) {
        setIsHydrating(true);
      }
      setHydrateError(null);

      try {
        if (activeScanId) {
          try {
            const restored = await apiClient.getScanDetail(activeScanId);
            if (!mounted) return;
            setActiveScan(restored);
            void sessionStorageSync.cacheScanSnapshot(
              restored,
              resolveAssetUrl(restored.gradcam_image_url || restored.raw_image_url)
            );
            setIsHydrating(false);
            return;
          } catch (err) {
            if (err instanceof ApiError && (err.status === 404 || err.status === 403)) {
              sessionStorageSync.setActiveScanId(null);
              sessionStorageSync.setActiveScanCache(null);
              onActiveScanChange(null);
            } else {
              throw err;
            }
          }
        }

        const recent = await apiClient.getHistory({ limit: 1 });
        if (!mounted) return;
        if (recent.length > 0) {
          const detail = await apiClient.getScanDetail(recent[0].scan_id);
          if (!mounted) return;
          setActiveScan(detail);
          sessionStorageSync.setActiveScanId(detail.scan_id);
          void sessionStorageSync.cacheScanSnapshot(
            detail,
            resolveAssetUrl(detail.gradcam_image_url || detail.raw_image_url)
          );
          onActiveScanChange(detail.scan_id);
        } else {
          setActiveScan(null);
          sessionStorageSync.setActiveScanCache(null);
        }
      } catch (err) {
        if (!mounted) return;
        if (err instanceof ApiError && err.status !== 401) {
          setHydrateError(err.detail);
        }
      } finally {
        if (mounted) {
          setIsHydrating(false);
        }
      }
    };

    void hydrate();
    return () => {
      mounted = false;
    };
  }, [activeScanId]);

  const handleScanAnalyzed = (newScan: ScanRecord) => {
    setTriageBatch((prev) => {
      const filtered = prev.filter((item) => item.scan_id !== newScan.scan_id);
      return [newScan, ...filtered];
    });
    setActiveScan(newScan);
    setSelectedStage("gradcam");
    sessionStorageSync.setActiveScanId(newScan.scan_id);
    void sessionStorageSync.cacheScanSnapshot(
      newScan,
      resolveAssetUrl(newScan.gradcam_image_url || newScan.raw_image_url)
    );
    onActiveScanChange(newScan.scan_id);
  };

  const handleSelectTriageScan = async (slice: ScanRecord) => {
    setSelectedStage("gradcam");
    setActiveScan(slice);
    sessionStorageSync.setActiveScanId(slice.scan_id);
    void sessionStorageSync.cacheScanSnapshot(
      slice,
      resolveAssetUrl(slice.gradcam_image_url || slice.raw_image_url)
    );
    onActiveScanChange(slice.scan_id);

    if (!slice.stages_data_urls) {
      try {
        const detailed = await apiClient.getScanDetail(slice.scan_id);
        setActiveScan(detailed);
      } catch {
        // Keep existing summary slice if detail fetch fails transiently
      }
    }
  };

  const handleScanUpdated = (updated: ScanRecord) => {
    setActiveScan(updated);
    void sessionStorageSync.cacheScanSnapshot(
      updated,
      resolveAssetUrl(updated.gradcam_image_url || updated.raw_image_url)
    );
    setTriageBatch((prev) =>
      prev.map((item) => (item.scan_id === updated.scan_id ? updated : item))
    );
  };

  const handleStagePhantomLaunch = async (preset: MriPhantomPreset) => {
    if (runningStagePhantomId) return;
    setPhantomError(null);
    setRunningStagePhantomId(preset.id);
    try {
      const file = await generateMriPhantomFile(preset);
      const formData = new FormData();
      formData.append("file", file);
      formData.append("scan_code", preset.scanCode);
      formData.append("patient_label", preset.patientLabel);
      formData.append("tesla_strength", preset.teslaStrength);
      formData.append(
        "clinical_notes",
        `Pre-Scan Command Stage phantom launch (${preset.title}: ${preset.subtitle}).`
      );
      const record = await apiClient.analyzeScan(formData);
      handleScanAnalyzed(record);
    } catch (err) {
      setPhantomError(
        err instanceof ApiError
          ? err.detail
          : `Failed to analyze ${preset.title} calibration phantom.`
      );
    } finally {
      setRunningStagePhantomId(null);
    }
  };

  const activePreview = PREVIEW_QUADRANTS[previewIdx] ?? PREVIEW_QUADRANTS[0];

  const scrollToElement = (elementId: string) => {
    const el = document.getElementById(elementId);
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  };

  const handleDockPdfExport = async () => {
    if (!activeScan || dockExportingPdf) return;
    setDockExportingPdf(true);
    try {
      const { blob, filename } = await apiClient.downloadScanPdf(activeScan.scan_id);
      const url = window.URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = filename;
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
      window.URL.revokeObjectURL(url);
    } finally {
      setDockExportingPdf(false);
    }
  };

  return (
    <>
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        {/* Left 4-Column Intake & Multi-Slice Triage Rail */}
        <aside aria-label="Scan Intake and Triage" className="lg:col-span-4">
          <MultiSliceTriageQueue
            activeScanId={activeScan?.scan_id ?? null}
            triageBatch={triageBatch}
            selectedFeaturesCount={gwoDims.selected}
            onScanAnalyzed={handleScanAnalyzed}
            onSelectTriageScan={handleSelectTriageScan}
          />
        </aside>

        {/* Right 8-Column Spatial Inspection Stage & Diagnostic Telemetry */}
        <div className="space-y-3.5 lg:col-span-8">
        {hydrateError && (
          <div
            role="alert"
            className="flex items-center gap-2 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-900"
          >
            <AlertCircle className="h-4 w-4 shrink-0 text-rose-700" aria-hidden="true" />
            <span>{hydrateError}</span>
          </div>
        )}

        {isHydrating ? (
          <div className="glass-panel flex min-h-[360px] flex-col items-center justify-center rounded-2xl p-8 text-slate-600">
            <Loader2 className="h-7 w-7 animate-spin text-[#0D9488]" aria-hidden="true" />
            <p className="mt-3 text-sm font-medium">
              Restoring active MRI diagnostic case...
            </p>
          </div>
        ) : activeScan ? (
          <>
            {/* Active Case Header Strip */}
            <header className="glass-panel glass-card-hover flex flex-wrap items-center justify-between gap-3 rounded-2xl px-5 py-4">
              <div>
                <div className="flex flex-wrap items-center gap-2">
                  <h1 className="font-mono-telemetry text-base font-bold text-slate-900">
                    {activeScan.scan_id}
                  </h1>
                  <span className="rounded-md border border-sky-200 bg-sky-50 px-2 py-0.5 font-mono-telemetry text-xs font-semibold text-sky-900">
                    {activeScan.tesla_strength}
                  </span>
                </div>
                <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-slate-600">
                  {activeScan.scan_code && activeScan.scan_code !== activeScan.scan_id && (
                    <span className="font-mono-telemetry font-semibold text-slate-800">
                      {activeScan.scan_code}
                    </span>
                  )}
                  <span className="font-semibold text-slate-800">
                    Patient: {activeScan.patient_label}
                  </span>
                  <span className="inline-flex items-center gap-1">
                    <Stethoscope className="h-3.5 w-3.5 text-[#0D9488]" aria-hidden="true" />
                    <span>{activeScan.doctor_name}</span>
                  </span>
                  <span className="inline-flex items-center gap-1">
                    <Calendar className="h-3.5 w-3.5 text-slate-400" aria-hidden="true" />
                    <span>{formatClinicalTimestamp(activeScan.created_at)}</span>
                  </span>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <span className="max-w-full truncate rounded-lg border border-slate-200 bg-[#F8FAFC] px-3 py-1.5 font-mono-telemetry text-xs text-slate-700">
                  {activeScan.original_filename}
                </span>
                {onCompareLongitudinal && (
                  <button
                    type="button"
                    onClick={() => onCompareLongitudinal(activeScan.scan_id)}
                    className="inline-flex min-h-[44px] cursor-pointer items-center gap-1.5 rounded-lg border border-teal-200 bg-teal-50 px-3.5 py-2 text-xs font-semibold text-teal-950 transition-colors hover:bg-teal-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7]"
                  >
                    <GitCompareArrows className="h-4 w-4 text-[#0D9488]" aria-hidden="true" />
                    <span>Compare Longitudinal</span>
                  </button>
                )}
              </div>
            </header>

            {/* 4-Stage OpenCV Preprocessing Filmstrip + MagneticLoupeViewer + Lesion Caliper */}
            <PreprocessingFilmstrip
              scan={activeScan}
              selectedStage={selectedStage}
              onSelectStage={setSelectedStage}
              onScanUpdated={handleScanUpdated}
            />

            {/* Diagnostic Readout, Grad-CAM Telemetry, Clinical Notes & PDF Export */}
            <DiagnosisTelemetryPanel
              scan={activeScan}
              onScanUpdated={handleScanUpdated}
            />

            {/* Artifact Robustness Stress-Test Lab */}
            <ArtifactStressTestLab scan={activeScan} />
          </>
        ) : (
          <div className="space-y-2.5">
            {/* Interactive 3D Pre-Scan Command Stage Hero (Tightened for Desktop Zero-Scroll Fold) */}
            <SpatialTiltStage maxTiltDeg={3} className="rounded-2xl">
              <section
                id="stage-3d-prescan"
                aria-label="Interactive 3D Pre-Scan Command Stage"
                className="glass-panel glass-card-hover rounded-2xl p-3.5 sm:p-4"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h1 className="text-lg font-bold tracking-tight text-slate-900">
                      3D Pre-Scan Command Stage
                    </h1>
                    <p className="mt-0.5 text-xs text-slate-600">
                      Sweep axial/coronal depth, upload PNG/DICOM slices, or launch a 1-click
                      calibration phantom via <code className="font-mono-telemetry">/api/analyze</code>.
                    </p>
                  </div>

                  {/* Interactive Anatomical Focus Switcher for 3D Beacon */}
                  <div
                    role="group"
                    aria-label="Preview 3D Anatomical Focus Presets"
                    className="flex flex-wrap gap-1"
                  >
                    {PREVIEW_QUADRANTS.map((q, idx) => (
                      <button
                        key={q.id}
                        type="button"
                        onClick={() => setPreviewIdx(idx)}
                        aria-pressed={previewIdx === idx}
                        className={`min-h-[44px] cursor-pointer rounded-xl border px-2.5 text-xs font-semibold transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] ${
                          previewIdx === idx
                            ? "border-[#0D9488] bg-slate-900 text-white"
                            : "border-slate-200 bg-white/90 text-slate-700 hover:border-slate-300"
                        }`}
                      >
                        {q.cls}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="mt-2.5">
                  <Brain3DLocalizationStage
                    mode="ambient"
                    heightPx={160}
                    primaryQuadrant={activePreview.label}
                    predictedClass={activePreview.cls}
                    hotspotCoveragePct={activePreview.coverage}
                  />
                </div>
              </section>
            </SpatialTiltStage>

            {/* Instant 1-Click Calibration Phantom Launchpad */}
            <section
              id="instant-phantom-launchpad"
              aria-label="Instant Calibration Phantom Launchpad"
              className="glass-panel rounded-2xl p-3.5"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-sm font-bold text-slate-900">
                    1-Click T1-Contrast Calibration Phantom Launchpad
                  </h2>
                  <p className="text-[11px] text-slate-600">
                    Synthesizes a 256×256 axial MRI PNG on demand and executes live backend inference + Grad-CAM.
                  </p>
                </div>
                <span className="rounded-md border border-teal-200 bg-teal-50 px-2 py-0.5 font-mono-telemetry text-[11px] font-semibold text-[#0F766E]">
                  4 LIVE PHANTOMS
                </span>
              </div>

              {phantomError && (
                <div
                  role="alert"
                  className="mt-2 flex items-center gap-2 rounded-xl border border-rose-200 bg-rose-50 px-3 py-2 text-xs font-medium text-rose-900"
                >
                  <AlertCircle className="h-4 w-4 shrink-0 text-rose-700" aria-hidden="true" />
                  <span>{phantomError}</span>
                </div>
              )}

              <div className="mt-2.5 grid grid-cols-1 gap-2 sm:grid-cols-2">
                {MRI_CALIBRATION_PHANTOMS.map((preset) => {
                  const isBusy = runningStagePhantomId === preset.id;
                  return (
                    <TiltCard key={preset.id} maxTiltDeg={4} className="rounded-xl">
                      <button
                        type="button"
                        disabled={Boolean(runningStagePhantomId)}
                        onClick={() => void handleStagePhantomLaunch(preset)}
                        className="glass-panel glass-card-hover flex min-h-[54px] w-full cursor-pointer items-center justify-between gap-2.5 rounded-xl px-3 py-2 text-left disabled:cursor-not-allowed disabled:opacity-60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7]"
                      >
                        <div className="min-w-0 flex-1">
                          <div className="flex items-center gap-1.5">
                            <span className="truncate text-xs font-bold text-slate-900">
                              {preset.title}
                            </span>
                            <span className="rounded border border-slate-200 bg-[#F8FAFC] px-1.5 py-0.5 font-mono-telemetry text-[10px] font-semibold text-slate-700">
                              {preset.teslaStrength}
                            </span>
                          </div>
                          <p className="mt-0.5 truncate text-[11px] text-slate-600">
                            {preset.subtitle}
                          </p>
                        </div>

                        <span className="inline-flex shrink-0 items-center gap-1 rounded-lg bg-[#0F766E] px-2 py-1 font-mono-telemetry text-[11px] font-bold text-white">
                          {isBusy ? (
                            <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                          ) : (
                            <>
                              <span>{preset.badgeText}</span>
                              <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
                            </>
                          )}
                        </span>
                      </button>
                    </TiltCard>
                  );
                })}
              </div>
            </section>

            {/* Interactive 4-Stage Pipeline Strip */}
            <section
              aria-label="Hybrid Diagnostic Pipeline Overview"
              className="grid grid-cols-1 gap-2 sm:grid-cols-2 xl:grid-cols-4"
            >
              {pipelineSteps.map((item) => {
                const Icon = item.icon;
                return (
                  <TiltCard key={item.step} maxTiltDeg={3.5} className="rounded-xl">
                    <div className="glass-panel glass-card-hover h-full rounded-xl p-2.5">
                      <div className="flex items-center justify-between">
                        <span className="rounded border border-teal-200 bg-teal-50 px-1.5 py-0.5 font-mono-telemetry text-[10px] font-bold text-[#0F766E]">
                          {item.step}
                        </span>
                        <Icon className="h-3.5 w-3.5 text-[#0284C7]" aria-hidden="true" />
                      </div>
                      <h3 className="mt-1.5 text-xs font-bold text-slate-900">
                        {item.title}
                      </h3>
                      <p className="mt-0.5 text-[11px] leading-snug text-slate-600">
                        {item.detail}
                      </p>
                    </div>
                  </TiltCard>
                );
              })}
            </section>
          </div>
        )}
      </div>
      </div>

      {/* Sticky Mobile Bottom Quick-Action Dock (< 1024px) */}
      <nav
        aria-label="Mobile Quick-Action Dock"
        style={{ paddingBottom: "calc(0.375rem + env(safe-area-inset-bottom, 0px))" }}
        className="glass-panel fixed inset-x-3 bottom-3 z-40 grid grid-cols-4 gap-1.5 rounded-2xl border border-slate-200/95 p-1.5 shadow-xl lg:hidden"
      >
        <button
          type="button"
          onClick={() => scrollToElement("intake-dropzone")}
          className="inline-flex min-h-[44px] cursor-pointer flex-col items-center justify-center gap-0.5 rounded-xl bg-slate-900 px-1 text-[11px] font-semibold text-white transition-colors hover:bg-slate-800 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7]"
        >
          <UploadCloud className="h-4 w-4 text-[#2DD4BF]" aria-hidden="true" />
          <span>Upload</span>
        </button>

        <button
          type="button"
          onClick={() => {
            setActiveScan(null);
            window.setTimeout(() => scrollToElement("instant-phantom-launchpad"), 60);
          }}
          className="inline-flex min-h-[44px] cursor-pointer flex-col items-center justify-center gap-0.5 rounded-xl border border-slate-200 bg-white px-1 text-[11px] font-semibold text-slate-800 transition-colors hover:bg-slate-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7]"
        >
          <FlaskConical className="h-4 w-4 text-[#0284C7]" aria-hidden="true" />
          <span>Phantoms</span>
        </button>

        <button
          type="button"
          onClick={() =>
            scrollToElement(activeScan ? "brain-3d-telemetry-stage" : "stage-3d-prescan")
          }
          className="inline-flex min-h-[44px] cursor-pointer flex-col items-center justify-center gap-0.5 rounded-xl border border-slate-200 bg-white px-1 text-[11px] font-semibold text-slate-800 transition-colors hover:bg-slate-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7]"
        >
          <Brain className="h-4 w-4 text-[#0D9488]" aria-hidden="true" />
          <span>3D Brain</span>
        </button>

        <button
          type="button"
          disabled={!activeScan || dockExportingPdf}
          onClick={() => void handleDockPdfExport()}
          className="inline-flex min-h-[44px] cursor-pointer flex-col items-center justify-center gap-0.5 rounded-xl bg-[#0F766E] px-1 text-[11px] font-semibold text-white transition-colors hover:bg-[#115E59] disabled:cursor-not-allowed disabled:opacity-45 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7]"
        >
          <Download className="h-4 w-4" aria-hidden="true" />
          <span>{dockExportingPdf ? "..." : "PDF"}</span>
        </button>
      </nav>
    </>
  );
}

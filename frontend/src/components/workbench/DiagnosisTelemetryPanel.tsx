import { useEffect, useState } from "react";
import { motion } from "framer-motion";
import {
  Activity,
  AlertCircle,
  Archive,
  CheckCircle2,
  Cpu,
  Download,
  FileText,
  Gauge,
  MapPin,
  Save,
} from "lucide-react";
import { ApiError, apiClient } from "../../lib/api";
import { getTumorBadgeClass, getTumorBarColor } from "../../lib/clinical";
import type { ScanRecord } from "../../types/api";
import { Brain3DLocalizationStage } from "../ui/Brain3DLocalizationStage";
import { SpatialTiltStage } from "../ui/SpatialTiltStage";

interface DiagnosisTelemetryPanelProps {
  scan: ScanRecord;
  onScanUpdated: (updated: ScanRecord) => void;
}

function QuadrantMiniIndicator({ quadrant }: { quadrant: string }) {
  const q = quadrant.toLowerCase();
  const isCenter = q.includes("central") || q.includes("sellar");
  const isLeftFrontal = !isCenter && q.includes("left") && q.includes("frontal");
  const isRightFrontal = !isCenter && q.includes("right") && q.includes("frontal");
  const isLeftPost = !isCenter && q.includes("left") && q.includes("posterior");
  const isRightPost = !isCenter && q.includes("right") && q.includes("posterior");

  return (
    <svg
      viewBox="0 0 64 64"
      className="h-14 w-14 shrink-0 rounded-xl border border-slate-200 bg-slate-950 p-1"
      aria-label={`Anatomical focus quadrant: ${quadrant}`}
      role="img"
    >
      <circle cx="32" cy="32" r="26" fill="none" stroke="#334155" strokeWidth="1.5" />
      <line x1="32" y1="6" x2="32" y2="58" stroke="#334155" strokeWidth="1" />
      <line x1="6" y1="32" x2="58" y2="32" stroke="#334155" strokeWidth="1" />

      {/* Top-Left: Left Frontal */}
      <circle
        cx="21"
        cy="21"
        r={isLeftFrontal ? 6.5 : 3}
        fill={isLeftFrontal ? "#2DD4BF" : "#1E293B"}
      />
      {/* Top-Right: Right Frontal */}
      <circle
        cx="43"
        cy="21"
        r={isRightFrontal ? 6.5 : 3}
        fill={isRightFrontal ? "#2DD4BF" : "#1E293B"}
      />
      {/* Bottom-Left: Left Posterior */}
      <circle
        cx="21"
        cy="43"
        r={isLeftPost ? 6.5 : 3}
        fill={isLeftPost ? "#2DD4BF" : "#1E293B"}
      />
      {/* Bottom-Right: Right Posterior */}
      <circle
        cx="43"
        cy="43"
        r={isRightPost ? 6.5 : 3}
        fill={isRightPost ? "#2DD4BF" : "#1E293B"}
      />
      {/* Center: Sellar Midline */}
      <circle
        cx="32"
        cy="32"
        r={isCenter ? 6.5 : 2.5}
        fill={isCenter ? "#2DD4BF" : "#334155"}
      />
    </svg>
  );
}

export function DiagnosisTelemetryPanel({
  scan,
  onScanUpdated,
}: DiagnosisTelemetryPanelProps) {
  const [notes, setNotes] = useState(scan.clinical_notes || "");
  const [isSavingNotes, setIsSavingNotes] = useState(false);
  const [notesFeedback, setNotesFeedback] = useState<{
    type: "success" | "error";
    text: string;
  } | null>(null);

  const [isExportingPdf, setIsExportingPdf] = useState(false);
  const [isExportingBundle, setIsExportingBundle] = useState(false);
  const [pdfError, setPdfError] = useState<string | null>(null);

  useEffect(() => {
    setNotes(scan.clinical_notes || "");
  }, [scan.scan_id, scan.clinical_notes]);

  useEffect(() => {
    setNotesFeedback(null);
    setPdfError(null);
  }, [scan.scan_id]);

  const sortedProbabilities = Object.entries(scan.probabilities || {})
    .map(([cls, val]) => ({
      className: cls,
      pct: val > 1 ? val : val * 100,
    }))
    .sort((a, b) => b.pct - a.pct);

  const gm = scan.gradcam_metrics;

  const handleSaveNotes = async () => {
    setIsSavingNotes(true);
    setNotesFeedback(null);
    try {
      const updated = await apiClient.updateScanNotes(scan.scan_id, {
        clinical_notes: notes,
      });
      onScanUpdated({
        ...scan,
        clinical_notes: updated.clinical_notes,
        updated_at: updated.updated_at,
      });
      setNotesFeedback({
        type: "success",
        text: "Clinical remarks saved to MongoDB.",
      });
    } catch (err) {
      setNotesFeedback({
        type: "error",
        text:
          err instanceof ApiError
            ? err.detail
            : "Failed to save clinical remarks.",
      });
    } finally {
      setIsSavingNotes(false);
    }
  };

  const handleDownloadPdf = async () => {
    setIsExportingPdf(true);
    setPdfError(null);
    try {
      const { blob, filename } = await apiClient.downloadScanPdf(scan.scan_id);
      const blobUrl = window.URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = blobUrl;
      anchor.download = filename;
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
      window.URL.revokeObjectURL(blobUrl);
    } catch (err) {
      setPdfError(
        err instanceof ApiError
          ? err.detail
          : "Unable to export clinical PDF report."
      );
    } finally {
      setIsExportingPdf(false);
    }
  };

  const handleDownloadBundle = async () => {
    setIsExportingBundle(true);
    setPdfError(null);
    try {
      const { blob, filename } = await apiClient.downloadCaseBundleZip(scan.scan_id);
      const blobUrl = window.URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = blobUrl;
      anchor.download = filename;
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
      window.URL.revokeObjectURL(blobUrl);
    } catch (err) {
      setPdfError(
        err instanceof ApiError
          ? err.detail
          : "Unable to export anonymized ZIP case bundle."
      );
    } finally {
      setIsExportingBundle(false);
    }
  };

  return (
    <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
      {/* Left Column: Primary Diagnostic Card + 4-Class Softmax Bars */}
      <div className="space-y-5 xl:col-span-6">
        <SpatialTiltStage maxTiltDeg={4} className="rounded-2xl">
          <section
            aria-label="Primary Diagnostic Readout"
            className="glass-panel glass-card-hover rounded-2xl p-5"
          >
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <span className="font-mono-telemetry text-xs font-medium text-slate-600">
                  HYBRID + GWO CLASSIFICATION
                </span>
                <div className="mt-2 flex flex-wrap items-center gap-2.5">
                  <span
                    className={`rounded-lg px-3 py-1 text-base font-bold ${getTumorBadgeClass(
                      scan.predicted_class
                    )}`}
                  >
                    {scan.predicted_class}
                  </span>
                  <span className="font-mono-telemetry text-3xl font-bold tracking-tight text-slate-900">
                    {scan.confidence.toFixed(2)}%
                  </span>
                </div>
              </div>

              <div className="flex flex-col items-end gap-1.5">
                <span className="inline-flex items-center gap-1.5 rounded-lg border border-teal-200 bg-teal-50 px-2.5 py-1 font-mono-telemetry text-xs font-semibold text-teal-900">
                  <Cpu className="h-3.5 w-3.5 text-[#0D9488]" aria-hidden="true" />
                  <span>
                    {scan.selected_features} / {scan.total_features} features
                  </span>
                </span>
                <span className="inline-flex items-center gap-1 font-mono-telemetry text-xs text-slate-600">
                  <Gauge className="h-3.5 w-3.5 text-[#0284C7]" aria-hidden="true" />
                  <span>{scan.inference_time_ms.toFixed(1)} ms latency</span>
                </span>
              </div>
            </div>

            {/* 4-Class Softmax Probability Bars */}
            <div className="mt-5 border-t border-slate-100 pt-4">
              <h3 className="text-xs font-bold uppercase tracking-wider text-slate-700">
                4-Class Differential Probabilities
              </h3>
              <div className="mt-3 space-y-3">
                {sortedProbabilities.map(({ className, pct }) => {
                  const isTop =
                    className.toLowerCase() === scan.predicted_class.toLowerCase();
                  return (
                    <div key={className}>
                      <div className="flex items-center justify-between text-xs">
                        <span
                          className={
                            isTop
                              ? "font-bold text-slate-900"
                              : "font-medium text-slate-700"
                          }
                        >
                          {className}
                        </span>
                        <span className="font-mono-telemetry font-semibold text-slate-900">
                          {pct.toFixed(2)}%
                        </span>
                      </div>
                      <div className="mt-1.5 h-2.5 w-full overflow-hidden rounded-full bg-slate-100">
                        <motion.div
                          initial={{ width: 0 }}
                          animate={{ width: `${Math.min(Math.max(pct, 0), 100)}%` }}
                          transition={{ duration: 0.45, ease: "easeOut" }}
                          className={`h-full rounded-full ${getTumorBarColor(className)}`}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          </section>
        </SpatialTiltStage>

        {/* Quantitative Grad-CAM Spatial Telemetry Card + 3D Brain Localization */}
        <section
          id="brain-3d-telemetry-stage"
          aria-label="Quantitative Grad-CAM Spatial Telemetry"
          className="glass-panel glass-card-hover rounded-2xl p-5"
        >
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Activity className="h-4 w-4 text-[#0D9488]" aria-hidden="true" />
              <h3 className="text-sm font-bold text-slate-900">
                Grad-CAM Spatial Hotspot Telemetry
              </h3>
            </div>
            <span className="rounded-md border border-slate-200 bg-slate-50 px-2 py-0.5 font-mono-telemetry text-[11px] font-medium text-slate-700">
              THRESHOLD &gt; 0.55
            </span>
          </div>

          {gm ? (
            <div className="mt-4 space-y-4">
              <div className="flex flex-wrap items-center gap-4">
                <QuadrantMiniIndicator quadrant={gm.primary_quadrant} />
                <div className="grid min-w-0 flex-1 grid-cols-1 gap-2.5 sm:grid-cols-3">
                  <div className="rounded-xl border border-slate-200/80 bg-[#F8FAFC]/90 p-3">
                    <span className="block text-[11px] font-medium text-slate-600">
                      Peak Activation
                    </span>
                    <span className="mt-0.5 block font-mono-telemetry text-base font-bold text-slate-900">
                      {gm.peak_activation.toFixed(3)}
                    </span>
                  </div>

                  <div className="rounded-xl border border-slate-200/80 bg-[#F8FAFC]/90 p-3">
                    <span className="block text-[11px] font-medium text-slate-600">
                      Hotspot Coverage
                    </span>
                    <span className="mt-0.5 block font-mono-telemetry text-base font-bold text-slate-900">
                      {gm.hotspot_coverage_pct.toFixed(2)}%
                    </span>
                  </div>

                  <div className="rounded-xl border border-slate-200/80 bg-[#F8FAFC]/90 p-3">
                    <span className="flex items-center gap-1 text-[11px] font-medium text-slate-600">
                      <MapPin className="h-3 w-3 text-[#0D9488]" aria-hidden="true" />
                      <span>Primary Focus</span>
                    </span>
                    <span className="mt-0.5 block text-xs font-bold text-slate-900">
                      {gm.primary_quadrant}
                    </span>
                  </div>
                </div>
              </div>

              <Brain3DLocalizationStage
                primaryQuadrant={gm.primary_quadrant}
                hotspotCoveragePct={gm.hotspot_coverage_pct}
                predictedClass={scan.predicted_class}
                mode="telemetry"
                heightPx={230}
              />
            </div>
          ) : (
            <p className="mt-3 text-xs text-slate-600">
              Spatial Grad-CAM telemetry was not recorded for this legacy scan record.
            </p>
          )}
        </section>
      </div>

      {/* Right Column: Radiologist Clinical Notes & 1-Click PDF Export */}
      <section
        aria-label="Clinical Remarks and Report Export"
        className="glass-panel glass-card-hover flex flex-col justify-between rounded-2xl p-5 xl:col-span-6"
      >
        <div>
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <FileText className="h-4 w-4 text-[#0284C7]" aria-hidden="true" />
              <h3 className="text-sm font-bold text-slate-900">
                Radiologist Clinical Remarks
              </h3>
            </div>
            <span className="font-mono-telemetry text-[11px] text-slate-500">
              {notes.length}/5000 chars
            </span>
          </div>

          <label htmlFor="workbench-clinical-notes" className="sr-only">
            Radiologist Clinical Remarks
          </label>
          <textarea
            id="workbench-clinical-notes"
            rows={7}
            maxLength={5000}
            value={notes}
            onChange={(e) => {
              setNotes(e.target.value);
              setNotesFeedback(null);
            }}
            placeholder="Document lesion morphology, peritumoral edema observations, midline shift notes, or follow-up imaging recommendations..."
            className="mt-3 w-full resize-y rounded-xl border border-slate-300 bg-[#F8FAFC] p-3.5 text-sm leading-relaxed text-slate-900 placeholder:text-slate-400 focus:border-[#0284C7] focus:bg-white focus:outline-none focus:ring-2 focus:ring-[#0284C7]/25"
          />

          {notesFeedback && (
            <div
              role={notesFeedback.type === "error" ? "alert" : "status"}
              className={`mt-3 flex items-center gap-2 rounded-xl border px-3 py-2 text-xs font-medium ${
                notesFeedback.type === "success"
                  ? "border-emerald-200 bg-emerald-50 text-emerald-900"
                  : "border-rose-200 bg-rose-50 text-rose-900"
              }`}
            >
              {notesFeedback.type === "success" ? (
                <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-700" aria-hidden="true" />
              ) : (
                <AlertCircle className="h-4 w-4 shrink-0 text-rose-700" aria-hidden="true" />
              )}
              <span>{notesFeedback.text}</span>
            </div>
          )}

          {pdfError && (
            <div
              role="alert"
              className="mt-3 flex items-center gap-2 rounded-xl border border-rose-200 bg-rose-50 px-3 py-2 text-xs font-medium text-rose-900"
            >
              <AlertCircle className="h-4 w-4 shrink-0 text-rose-700" aria-hidden="true" />
              <span>{pdfError}</span>
            </div>
          )}
        </div>

        <div className="mt-5 flex flex-col gap-2.5 border-t border-slate-100 pt-4">
          <div className="flex flex-col gap-2.5 sm:flex-row">
            <button
              type="button"
              onClick={handleSaveNotes}
              disabled={isSavingNotes}
              className="inline-flex min-h-[44px] flex-1 cursor-pointer items-center justify-center gap-2 rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-semibold text-slate-800 transition-colors hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] focus-visible:ring-offset-2"
            >
              <Save className="h-4 w-4 text-[#0D9488]" aria-hidden="true" />
              <span>{isSavingNotes ? "Saving..." : "Save Clinical Notes"}</span>
            </button>

            <button
              type="button"
              onClick={handleDownloadPdf}
              disabled={isExportingPdf}
              className="inline-flex min-h-[44px] flex-1 cursor-pointer items-center justify-center gap-2 rounded-lg bg-[#0F766E] px-4 py-2 text-sm font-semibold text-white transition-colors hover:bg-[#115E59] disabled:cursor-not-allowed disabled:opacity-60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] focus-visible:ring-offset-2"
            >
              <Download className="h-4 w-4" aria-hidden="true" />
              <span>
                {isExportingPdf
                  ? "Generating PDF..."
                  : "Download Clinical PDF Report"}
              </span>
            </button>
          </div>

          <button
            type="button"
            onClick={handleDownloadBundle}
            disabled={isExportingBundle}
            className="inline-flex min-h-[44px] w-full cursor-pointer items-center justify-center gap-2 rounded-lg border border-sky-200 bg-sky-50/75 px-4 py-2 text-xs font-semibold text-sky-950 transition-colors hover:bg-sky-100 disabled:cursor-not-allowed disabled:opacity-60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] focus-visible:ring-offset-2"
          >
            <Archive className="h-4 w-4 text-[#0284C7]" aria-hidden="true" />
            <span>
              {isExportingBundle
                ? "Packaging Anonymized ZIP..."
                : "Export Anonymized ZIP (Raw + CLAHE + Grad-CAM + JSON)"}
            </span>
          </button>
        </div>
      </section>
    </div>
  );
}

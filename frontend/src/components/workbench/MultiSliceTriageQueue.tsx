import React, { useRef, useState } from "react";
import { motion } from "framer-motion";
import {
  AlertCircle,
  CheckCircle2,
  ChevronDown,
  FileImage,
  FlaskConical,
  Loader2,
  MapPin,
  Sparkles,
  UploadCloud,
} from "lucide-react";
import { ApiError, apiClient, resolveAssetUrl } from "../../lib/api";
import { getTumorBadgeClass, isTumorDetected, sortScansByUrgency } from "../../lib/clinical";
import {
  MRI_CALIBRATION_PHANTOMS,
  type MriPhantomPreset,
  generateMriPhantomFile,
} from "../../lib/mriPhantoms";
import type { ScanRecord } from "../../types/api";

interface MultiSliceTriageQueueProps {
  activeScanId: string | null;
  triageBatch: ScanRecord[];
  onScanAnalyzed: (scan: ScanRecord) => void;
  onSelectTriageScan: (scan: ScanRecord) => void;
}

const ACCEPTED_TYPES = new Set([
  "image/png",
  "image/jpeg",
  "image/webp",
  "image/bmp",
  "application/dicom",
  "application/dicom+json",
]);
const ACCEPTED_EXT_REGEX = /\.(png|jpe?g|webp|bmp|dcm)$/i;
const MAX_BATCH_FILES = 10;
const TESLA_OPTIONS = ["1.0T", "1.5T", "3.0T"] as const;

export function MultiSliceTriageQueue({
  activeScanId,
  triageBatch,
  onScanAnalyzed,
  onSelectTriageScan,
}: MultiSliceTriageQueueProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [selectedFiles, setSelectedFiles] = useState<File[]>([]);
  const [scanCode, setScanCode] = useState("");
  const [patientLabel, setPatientLabel] = useState("");
  const [teslaStrength, setTeslaStrength] = useState<(typeof TESLA_OPTIONS)[number]>("3.0T");
  const [isDragging, setIsDragging] = useState(false);

  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [progressIndex, setProgressIndex] = useState(0);
  const [progressFilename, setProgressFilename] = useState("");
  const [phantomsOpen, setPhantomsOpen] = useState(false);
  const [runningPhantomId, setRunningPhantomId] = useState<string | null>(null);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);
  const [successNotice, setSuccessNotice] = useState<string | null>(null);

  const handleRunCalibrationPhantom = async (preset: MriPhantomPreset) => {
    if (isAnalyzing || runningPhantomId) return;
    setErrorBanner(null);
    setSuccessNotice(null);
    setRunningPhantomId(preset.id);

    try {
      const file = await generateMriPhantomFile(preset);
      const formData = new FormData();
      formData.append("file", file);
      formData.append("scan_code", preset.scanCode);
      formData.append("patient_label", preset.patientLabel);
      formData.append("tesla_strength", preset.teslaStrength);
      formData.append(
        "clinical_notes",
        `Calibration phantom synthesis (${preset.title}: ${preset.subtitle}).`
      );
      const record = await apiClient.analyzeScan(formData);
      onScanAnalyzed(record);
      setSuccessNotice(
        `${preset.title} analyzed via real /api/analyze (${record.predicted_class}, ${record.confidence.toFixed(1)}%).`
      );
    } catch (err) {
      setErrorBanner(
        err instanceof ApiError ? err.detail : `Calibration phantom (${preset.title}) failed.`
      );
    } finally {
      setRunningPhantomId(null);
    }
  };

  const acceptFiles = (incoming: FileList | File[]) => {
    setErrorBanner(null);
    setSuccessNotice(null);
    const list = Array.from(incoming);
    const valid = list.filter(
      (f) => ACCEPTED_TYPES.has(f.type) || ACCEPTED_EXT_REGEX.test(f.name)
    );
    if (valid.length === 0) {
      setErrorBanner(
        "Unsupported file type. Upload PNG, JPG, JPEG, WEBP, BMP, or DICOM (.dcm) axial MRI slices."
      );
      return;
    }
    if (valid.length > MAX_BATCH_FILES) {
      setErrorBanner(
        `Maximum ${MAX_BATCH_FILES} MRI slices per batch. First ${MAX_BATCH_FILES} files selected.`
      );
    }
    setSelectedFiles(valid.slice(0, MAX_BATCH_FILES));
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      acceptFiles(e.dataTransfer.files);
    }
  };

  const handleRunAnalysis = async (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (selectedFiles.length === 0 || isAnalyzing) return;

    setIsAnalyzing(true);
    setErrorBanner(null);
    setSuccessNotice(null);
    setProgressIndex(0);

    const errors: string[] = [];
    let completedCount = 0;

    for (let idx = 0; idx < selectedFiles.length; idx += 1) {
      const file = selectedFiles[idx];
      setProgressIndex(idx + 1);
      setProgressFilename(file.name);

      const formData = new FormData();
      formData.append("file", file);
      if (scanCode.trim()) {
        const suffix = selectedFiles.length > 1 ? `-${String(idx + 1).padStart(2, "0")}` : "";
        formData.append("scan_code", `${scanCode.trim()}${suffix}`);
      }
      if (patientLabel.trim()) {
        formData.append("patient_label", patientLabel.trim());
      }
      formData.append("tesla_strength", teslaStrength);

      try {
        const record = await apiClient.analyzeScan(formData);
        completedCount += 1;
        onScanAnalyzed(record);
      } catch (err) {
        const msg = err instanceof ApiError ? err.detail : "Inference request failed";
        errors.push(`${file.name}: ${msg}`);
      }
    }

    setIsAnalyzing(false);
    setProgressFilename("");

    if (completedCount > 0) {
      setSuccessNotice(
        `Analyzed ${completedCount} of ${selectedFiles.length} MRI ${
          selectedFiles.length === 1 ? "slice" : "slices"
        }.`
      );
      setSelectedFiles([]);
    }
    if (errors.length > 0) {
      setErrorBanner(errors.join(" | "));
    }
  };

  const sortedBatch = sortScansByUrgency(triageBatch);

  return (
    <div className="flex flex-col gap-3.5">
      {/* Intake Card */}
      <section
        id="intake-scan-card"
        aria-label="MRI Scan Intake"
        className="glass-panel glass-card-hover rounded-2xl p-4"
      >
        <div className="flex items-center justify-between gap-2">
          <h2 className="text-sm font-bold text-slate-900">
            Axial MRI Intake &amp; Batch Triage
          </h2>
          <span className="rounded-md border border-slate-200 bg-slate-50 px-2 py-0.5 font-mono-telemetry text-[11px] font-medium text-slate-700">
            MAX 10 SLICES
          </span>
        </div>
        <p className="mt-1 text-xs leading-relaxed text-slate-600">
          Upload PNG/JPG or DICOM (<code className="font-mono-telemetry">.dcm</code>) slices for
          4-stage CLAHE, Hybrid + GWO &amp; Grad-CAM.
        </p>

        <form onSubmit={handleRunAnalysis} className="mt-3 space-y-3">
          {/* Dropzone */}
          <div
            id="intake-dropzone"
            role="button"
            tabIndex={0}
            aria-label="Select or drop MRI image or DICOM files"
            onClick={() => fileInputRef.current?.click()}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                fileInputRef.current?.click();
              }
            }}
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={handleDrop}
            className={`flex min-h-[108px] cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-4 py-3.5 text-center transition-colors duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] ${
              isDragging
                ? "border-[#0D9488] bg-teal-50/70"
                : "border-slate-300 bg-[#F8FAFC] hover:border-[#0D9488] hover:bg-slate-50"
            }`}
          >
            <input
              ref={fileInputRef}
              type="file"
              multiple
              accept=".png,.jpg,.jpeg,.webp,.bmp,.dcm,application/dicom,image/png,image/jpeg,image/webp,image/bmp"
              className="sr-only"
              onChange={(e) => {
                if (e.target.files && e.target.files.length > 0) {
                  acceptFiles(e.target.files);
                }
              }}
            />
            <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-slate-200 bg-white text-[#0D9488] shadow-2xs">
              <UploadCloud className="h-5 w-5" aria-hidden="true" />
            </div>
            <p className="mt-2 text-xs font-semibold text-slate-900 sm:text-sm">
              {selectedFiles.length > 0
                ? `${selectedFiles.length} MRI ${
                    selectedFiles.length === 1 ? "file" : "files"
                  } queued`
                : "Drop MRI / DICOM scan(s) or click to browse"}
            </p>
            <p className="mt-0.5 font-mono-telemetry text-[11px] text-slate-600">
              PNG • JPG • WEBP • BMP • DICOM (.dcm)
            </p>
          </div>

          {selectedFiles.length > 0 && (
            <div className="max-h-28 space-y-1 overflow-y-auto rounded-xl border border-slate-200 bg-[#F8FAFC] p-2.5">
              {selectedFiles.map((file, i) => (
                <div
                  key={`${file.name}-${i}`}
                  className="flex items-center justify-between gap-2 text-xs text-slate-700"
                >
                  <span className="flex min-w-0 items-center gap-1.5">
                    <FileImage className="h-3.5 w-3.5 shrink-0 text-[#0D9488]" aria-hidden="true" />
                    <span className="truncate font-medium">{file.name}</span>
                  </span>
                  <span className="shrink-0 font-mono-telemetry text-[11px] text-slate-500">
                    {(file.size / 1024).toFixed(0)} KB
                  </span>
                </div>
              ))}
            </div>
          )}

          {/* Optional Study Metadata */}
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div>
              <label
                htmlFor="intake-patient-label"
                className="block text-xs font-semibold text-slate-800"
              >
                Patient Label (Optional)
              </label>
              <input
                id="intake-patient-label"
                type="text"
                value={patientLabel}
                onChange={(e) => setPatientLabel(e.target.value)}
                placeholder="CASE-4410"
                className="mt-1 min-h-[44px] w-full rounded-lg border border-slate-300 bg-white px-3 text-sm text-slate-900 placeholder:text-slate-400 focus:border-[#0284C7] focus:outline-none focus:ring-2 focus:ring-[#0284C7]/25"
              />
            </div>

            <div>
              <label
                htmlFor="intake-scan-code"
                className="block text-xs font-semibold text-slate-800"
              >
                Scan Code (Optional)
              </label>
              <input
                id="intake-scan-code"
                type="text"
                value={scanCode}
                onChange={(e) => setScanCode(e.target.value)}
                placeholder="MRI-AX-01"
                className="mt-1 min-h-[44px] w-full rounded-lg border border-slate-300 bg-white px-3 text-sm text-slate-900 placeholder:text-slate-400 focus:border-[#0284C7] focus:outline-none focus:ring-2 focus:ring-[#0284C7]/25"
              />
            </div>
          </div>

          {/* Segmented Tesla Strength Selector */}
          <div>
            <span className="block text-xs font-semibold text-slate-800">
              MRI Field Strength
            </span>
            <div
              role="radiogroup"
              aria-label="MRI Field Strength"
              className="mt-1.5 grid grid-cols-3 gap-1.5 rounded-xl border border-slate-200 bg-slate-100 p-1"
            >
              {TESLA_OPTIONS.map((opt) => {
                const selected = teslaStrength === opt;
                return (
                  <button
                    key={opt}
                    type="button"
                    role="radio"
                    aria-checked={selected}
                    onClick={() => setTeslaStrength(opt)}
                    className={`min-h-[44px] cursor-pointer rounded-lg font-mono-telemetry text-xs font-semibold transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] ${
                      selected
                        ? "bg-white text-slate-900 shadow-2xs"
                        : "text-slate-600 hover:text-slate-900"
                    }`}
                  >
                    {opt}
                  </button>
                );
              })}
            </div>
          </div>

          {isAnalyzing && (
            <div
              aria-live="polite"
              className="rounded-xl border border-teal-200 bg-teal-50/60 p-3"
            >
              <div className="flex items-center justify-between gap-2 text-xs font-semibold text-teal-950">
                <span className="flex items-center gap-1.5 truncate">
                  <Loader2 className="h-3.5 w-3.5 animate-spin text-[#0F766E]" aria-hidden="true" />
                  <span className="truncate">
                    Analyzing {progressIndex}/{selectedFiles.length}: {progressFilename}
                  </span>
                </span>
                <span className="font-mono-telemetry">
                  {Math.round((progressIndex / Math.max(selectedFiles.length, 1)) * 100)}%
                </span>
              </div>
              <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-teal-100">
                <div
                  style={{
                    width: `${Math.round(
                      (progressIndex / Math.max(selectedFiles.length, 1)) * 100
                    )}%`,
                  }}
                  className="h-full rounded-full bg-[#0F766E] transition-all duration-200"
                />
              </div>
            </div>
          )}

          {errorBanner && (
            <div
              role="alert"
              className="flex items-start gap-2 rounded-xl border border-rose-200 bg-rose-50 px-3 py-2.5 text-xs text-rose-900"
            >
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-700" aria-hidden="true" />
              <span>{errorBanner}</span>
            </div>
          )}

          {successNotice && (
            <div className="flex items-center gap-2 rounded-xl border border-emerald-200 bg-emerald-50 px-3 py-2 text-xs font-medium text-emerald-900">
              <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-700" aria-hidden="true" />
              <span>{successNotice}</span>
            </div>
          )}

          <button
            type="submit"
            disabled={selectedFiles.length === 0 || isAnalyzing}
            className="inline-flex min-h-[46px] w-full cursor-pointer items-center justify-center gap-2 rounded-lg bg-[#0F766E] px-4 py-2.5 text-sm font-semibold text-white transition-colors hover:bg-[#115E59] disabled:cursor-not-allowed disabled:opacity-55 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] focus-visible:ring-offset-2"
          >
            <Sparkles className="h-4 w-4" aria-hidden="true" />
            <span>
              {isAnalyzing
                ? "Running Hybrid + GWO Inference..."
                : selectedFiles.length > 1
                  ? `Analyze ${selectedFiles.length} MRI Slices`
                  : "Run MRI Diagnosis"}
            </span>
          </button>
        </form>
      </section>

      {/* Collapsible Synthetic T1-Contrast Calibration Phantoms */}
      <section
        aria-label="Calibration Phantoms Test Suite"
        className="glass-panel glass-card-hover rounded-2xl p-4"
      >
        <button
          type="button"
          onClick={() => setPhantomsOpen((prev) => !prev)}
          aria-expanded={phantomsOpen}
          className="flex min-h-[44px] w-full cursor-pointer items-center justify-between gap-2 rounded-xl px-1 text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7]"
        >
          <div className="flex items-center gap-2">
            <FlaskConical className="h-4 w-4 text-[#0284C7]" aria-hidden="true" />
            <div>
              <span className="block text-xs font-bold text-slate-900">
                Calibration Phantoms (Pre-Training Test Suite)
              </span>
              <span className="block text-[11px] text-slate-600">
                1-click 256×256 T1-contrast PNG synthesis via /api/analyze
              </span>
            </div>
          </div>
          <ChevronDown
            className={`h-4 w-4 shrink-0 text-slate-500 transition-transform duration-150 ${
              phantomsOpen ? "rotate-180" : ""
            }`}
            aria-hidden="true"
          />
        </button>

        {phantomsOpen && (
          <div className="mt-3 grid grid-cols-1 gap-2 border-t border-slate-200/80 pt-3">
            {MRI_CALIBRATION_PHANTOMS.map((preset) => {
              const isBusy = runningPhantomId === preset.id;
              return (
                <button
                  key={preset.id}
                  type="button"
                  disabled={Boolean(runningPhantomId) || isAnalyzing}
                  onClick={() => void handleRunCalibrationPhantom(preset)}
                  className="flex min-h-[48px] w-full cursor-pointer items-center justify-between gap-2 rounded-xl border border-slate-200 bg-[#F8FAFC] px-3 py-2 text-left transition-colors hover:border-[#0D9488] hover:bg-white disabled:cursor-not-allowed disabled:opacity-60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7]"
                >
                  <div className="min-w-0 flex-1">
                    <div className="text-xs font-bold text-slate-900">{preset.title}</div>
                    <div className="truncate text-[11px] text-slate-600">
                      {preset.subtitle}
                    </div>
                  </div>
                  <span className="shrink-0 rounded-md border border-teal-200 bg-teal-50 px-2 py-0.5 font-mono-telemetry text-[11px] font-bold text-[#0F766E]">
                    {isBusy ? "Running..." : preset.badgeText}
                  </span>
                </button>
              );
            })}
          </div>
        )}
      </section>

      {/* Multi-Slice Clinical Urgency Triage Queue */}
      {sortedBatch.length > 1 && (
        <section
          aria-label="Multi-Slice Batch Triage Queue"
          className="glass-panel glass-card-hover rounded-2xl p-5"
        >
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-sm font-bold text-slate-900">
              Multi-Slice Triage Queue
            </h2>
            <span className="rounded-md border border-teal-200 bg-teal-50 px-2 py-0.5 font-mono-telemetry text-[11px] font-semibold text-teal-900">
              URGENCY RANKED ({sortedBatch.length})
            </span>
          </div>
          <p className="mt-1 text-xs text-slate-600">
            Tumor detections are prioritized first by highest confidence. Click any slice to inspect.
          </p>

          <div className="mt-3 max-h-[340px] space-y-2 overflow-y-auto pr-1">
            {sortedBatch.map((slice, rank) => {
              const isSelected = slice.scan_id === activeScanId;
              const tumorFlag = isTumorDetected(slice.predicted_class);
              const thumbUrl = resolveAssetUrl(
                slice.gradcam_image_url || slice.clahe_image_url
              );

              return (
                <motion.button
                  key={slice.scan_id}
                  type="button"
                  layout
                  onClick={() => onSelectTriageScan(slice)}
                  aria-pressed={isSelected}
                  className={`flex min-h-[64px] w-full cursor-pointer items-center gap-3 rounded-xl border p-2.5 text-left transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] ${
                    isSelected
                      ? "border-[#0D9488] bg-teal-50/40 shadow-2xs"
                      : "border-slate-200 bg-[#F8FAFC] hover:border-slate-300 hover:bg-white"
                  }`}
                >
                  <img
                    src={thumbUrl}
                    alt={`${slice.scan_id} Grad-CAM preview`}
                    className="h-12 w-12 shrink-0 rounded-lg border border-slate-200 bg-slate-950 object-cover"
                  />
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center justify-between gap-1.5">
                      <span className="truncate font-mono-telemetry text-xs font-semibold text-slate-900">
                        #{rank + 1} • {slice.scan_code}
                      </span>
                      <span
                        className={`shrink-0 rounded-md px-2 py-0.5 text-[11px] font-semibold ${getTumorBadgeClass(
                          slice.predicted_class
                        )}`}
                      >
                        {slice.predicted_class}
                      </span>
                    </div>
                    <div className="mt-1 flex flex-wrap items-center gap-2 text-[11px] text-slate-600">
                      <span className="font-mono-telemetry font-semibold text-slate-800">
                        {slice.confidence.toFixed(1)}%
                      </span>
                      {slice.gradcam_metrics && (
                        <span className="inline-flex items-center gap-1 truncate">
                          <MapPin className="h-3 w-3 text-[#0D9488]" aria-hidden="true" />
                          <span className="truncate">
                            {slice.gradcam_metrics.primary_quadrant}
                          </span>
                        </span>
                      )}
                      {!tumorFlag && (
                        <span className="text-emerald-800">Clear Slice</span>
                      )}
                    </div>
                  </div>
                </motion.button>
              );
            })}
          </div>
        </section>
      )}
    </div>
  );
}

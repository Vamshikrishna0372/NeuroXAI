import React, { useEffect, useMemo, useRef, useState } from "react";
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
  X,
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
  selectedFeaturesCount?: number;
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

function formatFileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function extractFileFormat(filename: string): string {
  const ext = filename.split(".").pop()?.trim().toUpperCase() ?? "MRI";
  if (ext === "JPEG") return "JPG";
  return ext;
}

export function MultiSliceTriageQueue({
  activeScanId,
  triageBatch,
  selectedFeaturesCount,
  onScanAnalyzed,
  onSelectTriageScan,
}: MultiSliceTriageQueueProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [selectedFiles, setSelectedFiles] = useState<File[]>([]);
  const [previewIndex, setPreviewIndex] = useState<number>(0);
  const [dimensionsByFileKey, setDimensionsByFileKey] = useState<
    Record<string, { width: number; height: number }>
  >({});
  const [scanCode, setScanCode] = useState("");
  const [patientLabel, setPatientLabel] = useState("");
  const [teslaStrength, setTeslaStrength] = useState<(typeof TESLA_OPTIONS)[number]>("3.0T");
  const [isDragging, setIsDragging] = useState(false);

  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [progressIndex, setProgressIndex] = useState(0);
  const [progressFilename, setProgressFilename] = useState("");
  const [activePipelineStage, setActivePipelineStage] = useState(0);
  const [phantomsOpen, setPhantomsOpen] = useState(false);
  const [runningPhantomId, setRunningPhantomId] = useState<string | null>(null);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);
  const [successNotice, setSuccessNotice] = useState<string | null>(null);

  const previewItems = useMemo(
    () =>
      selectedFiles.map((file) => {
        const key = `${file.name}:${file.size}:${file.lastModified}`;
        const isDicom = /\.dcm$/i.test(file.name) || file.type === "application/dicom";
        return {
          key,
          file,
          isDicom,
          format: extractFileFormat(file.name),
          objectUrl: isDicom ? "" : URL.createObjectURL(file),
        };
      }),
    [selectedFiles]
  );

  useEffect(() => {
    return () => {
      for (const item of previewItems) {
        if (item.objectUrl) {
          URL.revokeObjectURL(item.objectUrl);
        }
      }
    };
  }, [previewItems]);

  useEffect(() => {
    if (previewIndex >= selectedFiles.length) {
      setPreviewIndex(Math.max(0, selectedFiles.length - 1));
    }
  }, [selectedFiles.length, previewIndex]);

  useEffect(() => {
    if (!isAnalyzing) {
      setActivePipelineStage(0);
      return;
    }
    setActivePipelineStage(1);
    const id = window.setInterval(() => {
      setActivePipelineStage((prev) => (prev < 4 ? prev + 1 : 4));
    }, 520);
    return () => window.clearInterval(id);
  }, [isAnalyzing, progressIndex]);

  const gwoDimLabel =
    selectedFeaturesCount && selectedFeaturesCount > 0 ? `${selectedFeaturesCount}-D` : "136-D";
  const pipelineStages = useMemo(
    () => [
      { id: 1, label: "1. CLAHE Normalization" },
      { id: 2, label: "2. Hybrid EffNet+ViT" },
      { id: 3, label: `3. BGWO ${gwoDimLabel} Filter` },
      { id: 4, label: "4. Grad-CAM Map" },
    ],
    [gwoDimLabel]
  );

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
    setPreviewIndex(0);
  };

  const handleRemoveSelectedFile = (indexToRemove: number) => {
    if (isAnalyzing) return;
    setSelectedFiles((prev) => prev.filter((_, idx) => idx !== indexToRemove));
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  };

  const handleClearAllSelected = () => {
    if (isAnalyzing) return;
    setSelectedFiles([]);
    setPreviewIndex(0);
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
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
      setPreviewIndex(idx);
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

          {previewItems.length > 0 && (() => {
            const activeItem = previewItems[previewIndex] ?? previewItems[0];
            const dims = dimensionsByFileKey[activeItem.key];
            return (
              <div
                aria-label="Dark-Room MRI Intake Preview"
                className="overflow-hidden rounded-xl border border-slate-800 bg-[#0B1215] text-slate-100 shadow-sm"
              >
                {/* Dark-Room Preview Telemetry Header */}
                <div className="flex items-center justify-between gap-2 border-b border-slate-800/90 bg-[#0F172A]/80 px-3 py-1.5">
                  <div className="flex min-w-0 flex-wrap items-center gap-1.5">
                    <span className="rounded border border-emerald-500/40 bg-emerald-500/15 px-1.5 py-0.5 font-mono-telemetry text-[10px] font-bold text-emerald-300">
                      {activeItem.format}
                    </span>
                    <span className="rounded border border-rose-500/40 bg-rose-500/15 px-1.5 py-0.5 font-mono-telemetry text-[10px] font-bold text-rose-300">
                      {teslaStrength}
                    </span>
                    {dims && (
                      <span className="font-mono-telemetry text-[10px] text-slate-300 tabular-nums">
                        {dims.width}×{dims.height}px
                      </span>
                    )}
                    <span className="font-mono-telemetry text-[10px] text-slate-400 tabular-nums">
                      {formatFileSize(activeItem.file.size)}
                    </span>
                  </div>

                  <button
                    type="button"
                    onClick={() => handleRemoveSelectedFile(previewIndex)}
                    disabled={isAnalyzing}
                    aria-label={
                      previewItems.length > 1
                        ? `Remove slice ${activeItem.file.name}`
                        : "Clear queued MRI file"
                    }
                    className="inline-flex min-h-[44px] min-w-[44px] shrink-0 cursor-pointer items-center justify-center rounded-lg text-slate-300 transition-colors hover:bg-slate-800 hover:text-rose-300 disabled:cursor-not-allowed disabled:opacity-40 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7]"
                  >
                    <X className="h-4 w-4" aria-hidden="true" />
                  </button>
                </div>

                {/* High-Contrast #0B1215 MRI Preview Viewport */}
                <div className="relative flex aspect-[4/3] max-h-[200px] w-full items-center justify-center overflow-hidden bg-[#0B1215] p-2">
                  {/* Subtle Anatomical Corner Reticle Ticks */}
                  <span
                    aria-hidden="true"
                    className="pointer-events-none absolute top-2 left-2 h-3 w-3 border-t-2 border-l-2 border-emerald-400/60"
                  />
                  <span
                    aria-hidden="true"
                    className="pointer-events-none absolute top-2 right-2 h-3 w-3 border-t-2 border-r-2 border-emerald-400/60"
                  />
                  <span
                    aria-hidden="true"
                    className="pointer-events-none absolute bottom-2 left-2 h-3 w-3 border-b-2 border-l-2 border-rose-400/60"
                  />
                  <span
                    aria-hidden="true"
                    className="pointer-events-none absolute right-2 bottom-2 h-3 w-3 border-r-2 border-b-2 border-rose-400/60"
                  />

                  {activeItem.isDicom ? (
                    <div className="flex flex-col items-center justify-center text-center">
                      <div className="flex h-12 w-12 items-center justify-center rounded-xl border border-emerald-500/40 bg-emerald-500/10 text-emerald-300">
                        <FileImage className="h-6 w-6" aria-hidden="true" />
                      </div>
                      <span className="mt-2 font-mono-telemetry text-xs font-bold text-slate-100">
                        DICOM (.DCM) SLICE QUEUED
                      </span>
                      <span className="mt-0.5 max-w-[210px] truncate font-mono-telemetry text-[11px] text-slate-400">
                        {activeItem.file.name}
                      </span>
                    </div>
                  ) : (
                    <img
                      src={activeItem.objectUrl}
                      alt={`Queued MRI preview: ${activeItem.file.name}`}
                      onLoad={(e) => {
                        const imgEl = e.currentTarget;
                        if (imgEl.naturalWidth > 0 && imgEl.naturalHeight > 0) {
                          setDimensionsByFileKey((prev) =>
                            prev[activeItem.key]
                              ? prev
                              : {
                                  ...prev,
                                  [activeItem.key]: {
                                    width: imgEl.naturalWidth,
                                    height: imgEl.naturalHeight,
                                  },
                                }
                          );
                        }
                      }}
                      className="h-full w-full object-contain"
                    />
                  )}

                  {/* Active Inference Laser Scan-Line Sweep & Radial Pulse */}
                  {isAnalyzing && (
                    <div
                      aria-hidden="true"
                      className="pointer-events-none absolute inset-0 overflow-hidden bg-emerald-950/15"
                    >
                      <div className="animate-radar-pulse absolute top-1/2 left-1/2 h-28 w-28 -translate-x-1/2 -translate-y-1/2 rounded-full border border-emerald-400/45 bg-emerald-400/10 blur-[1px]" />
                      <div className="animate-scan-sweep absolute inset-x-0 top-0 h-8 bg-gradient-to-b from-transparent via-emerald-400/35 to-rose-400/35">
                        <div className="h-[2px] w-full bg-gradient-to-r from-emerald-300 via-teal-200 to-rose-400 shadow-[0_0_12px_rgba(52,211,153,0.9)]" />
                      </div>
                    </div>
                  )}
                </div>

                {/* Filename Footer + Multi-Slice Thumbnail Filmstrip */}
                <div className="border-t border-slate-800/90 bg-[#0F172A]/75 px-3 py-2">
                  <div className="flex items-center justify-between gap-2 text-[11px]">
                    <span className="truncate font-mono-telemetry text-slate-200">
                      {activeItem.file.name}
                    </span>
                    {previewItems.length > 1 && (
                      <button
                        type="button"
                        onClick={handleClearAllSelected}
                        disabled={isAnalyzing}
                        className="min-h-[44px] shrink-0 cursor-pointer px-2 font-mono-telemetry text-[10px] font-semibold text-rose-300 hover:text-rose-200 disabled:opacity-40"
                      >
                        Clear All ({previewItems.length})
                      </button>
                    )}
                  </div>

                  {previewItems.length > 1 && (
                    <div
                      role="listbox"
                      aria-label="Queued MRI Slice Filmstrip"
                      className="mt-1.5 flex gap-1.5 overflow-x-auto pb-1"
                    >
                      {previewItems.map((item, idx) => {
                        const isSelectedThumb = idx === previewIndex;
                        return (
                          <button
                            key={item.key}
                            type="button"
                            role="option"
                            aria-selected={isSelectedThumb}
                            onClick={() => setPreviewIndex(idx)}
                            className={`relative flex min-h-[44px] min-w-[44px] shrink-0 cursor-pointer items-center justify-center overflow-hidden rounded-lg border bg-[#0B1215] transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] ${
                              isSelectedThumb
                                ? "border-emerald-400 ring-1 ring-emerald-400/70"
                                : "border-slate-700 opacity-75 hover:opacity-100"
                            }`}
                          >
                            {item.isDicom ? (
                              <span className="font-mono-telemetry text-[9px] font-bold text-emerald-300">
                                DCM
                              </span>
                            ) : (
                              <img
                                src={item.objectUrl}
                                alt={item.file.name}
                                className="h-11 w-11 object-cover"
                              />
                            )}
                            <span className="absolute right-0.5 bottom-0.5 rounded bg-slate-950/85 px-1 font-mono-telemetry text-[9px] font-bold text-slate-200">
                              {idx + 1}
                            </span>
                          </button>
                        );
                      })}
                    </div>
                  )}
                </div>
              </div>
            );
          })()}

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
              className="rounded-xl border border-emerald-200 bg-emerald-50/70 p-3"
            >
              <div className="flex items-center justify-between gap-2 text-xs font-semibold text-slate-900">
                <span className="flex items-center gap-1.5 truncate">
                  <Loader2 className="h-3.5 w-3.5 animate-spin text-[#0F766E]" aria-hidden="true" />
                  <span className="truncate">
                    Analyzing {progressIndex}/{selectedFiles.length}: {progressFilename}
                  </span>
                </span>
                <span className="font-mono-telemetry text-[#0F766E]">
                  {Math.round((progressIndex / Math.max(selectedFiles.length, 1)) * 100)}%
                </span>
              </div>
              <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-emerald-100">
                <div
                  style={{
                    width: `${Math.round(
                      (progressIndex / Math.max(selectedFiles.length, 1)) * 100
                    )}%`,
                  }}
                  className="h-full rounded-full bg-gradient-to-r from-[#0F766E] to-[#10B981] transition-all duration-200"
                />
              </div>

              {/* Compact 4-Step Live Pipeline Stepper */}
              <div className="mt-2.5 grid grid-cols-2 gap-1.5">
                {pipelineStages.map((stage) => {
                  const isDone = activePipelineStage > stage.id;
                  const isCurrent = activePipelineStage === stage.id;
                  return (
                    <div
                      key={stage.id}
                      className={`flex items-center gap-1.5 rounded-lg border px-2 py-1 font-mono-telemetry text-[10px] font-semibold transition-colors ${
                        isCurrent
                          ? "border-emerald-400 bg-white text-emerald-950 shadow-2xs"
                          : isDone
                            ? "border-emerald-200 bg-emerald-100/70 text-emerald-900"
                            : "border-slate-200 bg-white/80 text-slate-600"
                      }`}
                    >
                      <span
                        className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                          isCurrent
                            ? "animate-pulse bg-rose-600"
                            : isDone
                              ? "bg-emerald-600"
                              : "bg-slate-300"
                        }`}
                        aria-hidden="true"
                      />
                      <span className="truncate">{stage.label}</span>
                    </div>
                  );
                })}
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

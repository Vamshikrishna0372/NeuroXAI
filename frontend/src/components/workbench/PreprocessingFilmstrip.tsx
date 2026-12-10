import { useState } from "react";
import { motion } from "framer-motion";
import { Flame, Layers } from "lucide-react";
import { resolveAssetUrl } from "../../lib/api";
import type { ScanRecord } from "../../types/api";
import {
  type ComparatorMode,
  SplitCurtainComparator,
} from "./SplitCurtainComparator";

export type FilmstripStageKey =
  | "raw"
  | "resized"
  | "denoised"
  | "clahe"
  | "gradcam";

interface StageDescriptor {
  key: FilmstripStageKey;
  stageBadge: string;
  title: string;
  spec: string;
  imageUrl: string;
}

interface PreprocessingFilmstripProps {
  scan: ScanRecord;
  selectedStage: FilmstripStageKey;
  onSelectStage: (stage: FilmstripStageKey) => void;
  onScanUpdated?: (updated: ScanRecord) => void;
}

export function PreprocessingFilmstrip({
  scan,
  selectedStage,
  onSelectStage,
  onScanUpdated,
}: PreprocessingFilmstripProps) {
  const [comparatorMode, setComparatorMode] = useState<ComparatorMode>("loupe");

  const rawUrl = resolveAssetUrl(scan.raw_image_url);
  const claheUrl = resolveAssetUrl(scan.clahe_image_url);

  const fourStages: StageDescriptor[] = [
    {
      key: "raw",
      stageBadge: "STAGE 1",
      title: "Raw Input",
      spec: "Original Grayscale Slice",
      imageUrl: scan.stages_data_urls?.original || rawUrl,
    },
    {
      key: "resized",
      stageBadge: "STAGE 2",
      title: "224×224 Resize",
      spec: "Bilinear Spatial Norm",
      imageUrl: scan.stages_data_urls?.resized || rawUrl,
    },
    {
      key: "denoised",
      stageBadge: "STAGE 3",
      title: "Gaussian Denoised",
      spec: "5×5 Kernel • σ = 1.0",
      imageUrl: scan.stages_data_urls?.denoised || claheUrl,
    },
    {
      key: "clahe",
      stageBadge: "STAGE 4",
      title: "CLAHE Enhanced",
      spec: "clipLimit=2.0 • 8×8 Tiles",
      imageUrl: scan.stages_data_urls?.clahe || claheUrl,
    },
  ];

  const handleStageSelect = (stage: FilmstripStageKey) => {
    onSelectStage(stage);
    if (comparatorMode !== "loupe") {
      setComparatorMode("loupe");
    }
  };

  return (
    <section
      aria-label="4-Stage OpenCV Preprocessing Filmstrip and Inspection Stage"
      className="glass-panel glass-card-hover rounded-2xl p-5"
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <Layers className="h-4 w-4 text-[#0D9488]" aria-hidden="true" />
          <h2 className="text-base font-bold text-slate-900">
            MRI Optical Inspection, Split-Curtain &amp; 4-Stage Pipeline
          </h2>
        </div>

        {/* 5th Quick-Select Pill for Grad-CAM Tumor Localization */}
        <button
          type="button"
          onClick={() => handleStageSelect("gradcam")}
          aria-pressed={comparatorMode === "loupe" && selectedStage === "gradcam"}
          className={`relative inline-flex min-h-[44px] cursor-pointer items-center gap-2 rounded-xl border px-3.5 py-2 text-xs font-semibold transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] ${
            comparatorMode === "loupe" && selectedStage === "gradcam"
              ? "border-[#0D9488] bg-teal-50 text-teal-950 shadow-2xs"
              : "border-slate-200 bg-[#F8FAFC] text-slate-700 hover:border-slate-300 hover:bg-white"
          }`}
        >
          <Flame className="h-4 w-4 text-[#0D9488]" aria-hidden="true" />
          <span>Grad-CAM Tumor Localization</span>
          {comparatorMode === "loupe" && selectedStage === "gradcam" && (
            <motion.span
              layoutId="active-stage-indicator"
              transition={{ type: "spring", stiffness: 360, damping: 32 }}
              className="pointer-events-none absolute inset-0 rounded-xl border-2 border-[#0D9488]"
            />
          )}
        </button>
      </div>

      {/* Primary 4-Mode Comparator Stage */}
      <div className="mt-4">
        <SplitCurtainComparator
          scan={scan}
          selectedStage={selectedStage}
          mode={comparatorMode}
          onModeChange={setComparatorMode}
          onScanUpdated={onScanUpdated}
        />
      </div>

      {/* Horizontal 4-Stage Clickable Filmstrip */}
      <div className="mt-4">
        <div className="mb-2 flex items-center justify-between text-xs text-slate-600">
          <span className="font-semibold text-slate-800">
            4-Stage OpenCV Preprocessing Filmstrip
          </span>
          <span className="font-mono-telemetry text-[11px]">
            Click any stage to inspect at 2.5×
          </span>
        </div>

        <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
          {fourStages.map((stage) => {
            const isSelected = comparatorMode === "loupe" && selectedStage === stage.key;
            return (
              <button
                key={stage.key}
                type="button"
                onClick={() => handleStageSelect(stage.key)}
                aria-pressed={isSelected}
                className={`group relative flex min-h-[44px] cursor-pointer flex-col overflow-hidden rounded-xl border bg-[#F8FAFC] p-2 text-left transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] ${
                  isSelected
                    ? "border-[#0D9488] bg-white shadow-xs"
                    : "border-slate-200 hover:border-slate-300 hover:bg-white"
                }`}
              >
                <div className="relative aspect-square w-full overflow-hidden rounded-lg border border-slate-200 bg-slate-950">
                  <img
                    src={stage.imageUrl}
                    alt={`${stage.title} preview`}
                    className="h-full w-full object-cover transition-transform duration-200 group-hover:scale-[1.03]"
                  />
                  <span className="absolute top-1.5 left-1.5 rounded bg-slate-900/85 px-1.5 py-0.5 font-mono-telemetry text-[10px] font-semibold text-[#2DD4BF]">
                    {stage.stageBadge}
                  </span>
                </div>
                <span className="mt-2 block text-xs font-bold text-slate-900">
                  {stage.title}
                </span>
                <span className="mt-0.5 block truncate font-mono-telemetry text-[10px] text-slate-600">
                  {stage.spec}
                </span>

                {isSelected && (
                  <motion.span
                    layoutId="active-stage-indicator"
                    transition={{ type: "spring", stiffness: 360, damping: 32 }}
                    className="pointer-events-none absolute inset-0 rounded-xl border-2 border-[#0D9488]"
                  />
                )}
              </button>
            );
          })}
        </div>
      </div>
    </section>
  );
}

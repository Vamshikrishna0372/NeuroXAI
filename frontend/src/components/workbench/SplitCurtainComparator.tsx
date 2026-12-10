import React, { useEffect, useRef, useState } from "react";
import { motion } from "framer-motion";
import {
  AlertCircle,
  CheckCircle2,
  Columns2,
  Grid2x2,
  MoveHorizontal,
  Ruler,
  Save,
  Search,
  SlidersHorizontal,
  Trash2,
} from "lucide-react";
import { ApiError, apiClient, resolveAssetUrl } from "../../lib/api";
import type { LesionAnnotation, ScanRecord } from "../../types/api";
import { MagneticLoupeViewer } from "../ui/MagneticLoupeViewer";
import type { FilmstripStageKey } from "./PreprocessingFilmstrip";

export type ComparatorMode = "loupe" | "split" | "quad" | "caliper";
type LeftLayerKey = "raw" | "clahe";
type RightLayerKey = "clahe" | "gradcam";

interface SplitCurtainComparatorProps {
  scan: ScanRecord;
  selectedStage: FilmstripStageKey;
  mode: ComparatorMode;
  onModeChange: (mode: ComparatorMode) => void;
  onScanUpdated?: (updated: ScanRecord) => void;
}

const MODE_OPTIONS: Array<{
  id: ComparatorMode;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
}> = [
  { id: "loupe", label: "Optical Loupe", icon: Search },
  { id: "split", label: "Split-Curtain & Opacity", icon: Columns2 },
  { id: "quad", label: "Quad-View Sync", icon: Grid2x2 },
  { id: "caliper", label: "Lesion Caliper", icon: Ruler },
];

export function SplitCurtainComparator({
  scan,
  selectedStage,
  mode,
  onModeChange,
  onScanUpdated,
}: SplitCurtainComparatorProps) {
  const splitBoxRef = useRef<HTMLDivElement | null>(null);
  const caliperBoxRef = useRef<HTMLDivElement | null>(null);
  const [splitPct, setSplitPct] = useState<number>(50);
  const [overlayOpacity, setOverlayOpacity] = useState<number>(85);
  const [leftLayer, setLeftLayer] = useState<LeftLayerKey>("raw");
  const [rightLayer, setRightLayer] = useState<RightLayerKey>("gradcam");
  const [isDraggingCurtain, setIsDraggingCurtain] = useState(false);

  const [caliperLayer, setCaliperLayer] = useState<"clahe" | "gradcam">("gradcam");
  const [caliperLabel, setCaliperLabel] = useState("Lesion Major Axis");
  const [annotations, setAnnotations] = useState<LesionAnnotation[]>(
    scan.lesion_annotations ?? []
  );
  const [draftCaliper, setDraftCaliper] = useState<{
    x1: number;
    y1: number;
    x2: number;
    y2: number;
  } | null>(null);
  const [isDrawingCaliper, setIsDrawingCaliper] = useState(false);
  const [isSavingCaliper, setIsSavingCaliper] = useState(false);
  const [caliperFeedback, setCaliperFeedback] = useState<{
    type: "success" | "error";
    text: string;
  } | null>(null);

  useEffect(() => {
    setAnnotations(scan.lesion_annotations ?? []);
  }, [scan.scan_id, scan.lesion_annotations]);

  useEffect(() => {
    setDraftCaliper(null);
    setCaliperFeedback(null);
  }, [scan.scan_id]);

  const computeCaliperNorm = (clientX: number, clientY: number) => {
    const el = caliperBoxRef.current;
    if (!el) return { x: 0.5, y: 0.5 };
    const rect = el.getBoundingClientRect();
    const x = Math.min(Math.max((clientX - rect.left) / Math.max(rect.width, 1), 0), 1);
    const y = Math.min(Math.max((clientY - rect.top) / Math.max(rect.height, 1), 0), 1);
    return { x, y };
  };

  const handleCaliperPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    const pt = computeCaliperNorm(e.clientX, e.clientY);
    setIsDrawingCaliper(true);
    setCaliperFeedback(null);
    setDraftCaliper({ x1: pt.x, y1: pt.y, x2: pt.x, y2: pt.y });
  };

  const handleCaliperPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!isDrawingCaliper || !draftCaliper) return;
    const pt = computeCaliperNorm(e.clientX, e.clientY);
    setDraftCaliper((prev) => (prev ? { ...prev, x2: pt.x, y2: pt.y } : null));
  };

  const handleCaliperPointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!isDrawingCaliper) return;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    setIsDrawingCaliper(false);
    if (!draftCaliper) return;

    const dxPx = (draftCaliper.x2 - draftCaliper.x1) * 224;
    const dyPx = (draftCaliper.y2 - draftCaliper.y1) * 224;
    const lengthPx = Math.round(Math.hypot(dxPx, dyPx) * 10) / 10;
    if (lengthPx >= 2.0) {
      // Standard 240mm axial cranial FOV over 224x224 normalized frame
      const lengthMm = Math.round(lengthPx * (240 / 224) * 10) / 10;
      const item: LesionAnnotation = {
        id: `roi-${Date.now()}`,
        x1_norm: Number(draftCaliper.x1.toFixed(4)),
        y1_norm: Number(draftCaliper.y1.toFixed(4)),
        x2_norm: Number(draftCaliper.x2.toFixed(4)),
        y2_norm: Number(draftCaliper.y2.toFixed(4)),
        length_px: lengthPx,
        length_mm: lengthMm,
        label: caliperLabel.trim() || "Lesion Major Axis",
      };
      setAnnotations((prev) => [...prev.slice(-19), item]);
    }
    setDraftCaliper(null);
  };

  const handleSaveAnnotations = async () => {
    setIsSavingCaliper(true);
    setCaliperFeedback(null);
    try {
      const updated = await apiClient.updateScanAnnotations(scan.scan_id, annotations);
      onScanUpdated?.(updated);
      setCaliperFeedback({
        type: "success",
        text: `Saved ${annotations.length} caliper ROI(s) to MongoDB & PDF.`,
      });
    } catch (err) {
      setCaliperFeedback({
        type: "error",
        text: err instanceof ApiError ? err.detail : "Failed to save caliper ROI.",
      });
    } finally {
      setIsSavingCaliper(false);
    }
  };

  const [quadCursor, setQuadCursor] = useState<{
    active: boolean;
    normX: number;
    normY: number;
  }>({ active: false, normX: 0.5, normY: 0.5 });

  const rawUrl = scan.stages_data_urls?.original || resolveAssetUrl(scan.raw_image_url);
  const resizedUrl = scan.stages_data_urls?.resized || rawUrl;
  const denoisedUrl =
    scan.stages_data_urls?.denoised || resolveAssetUrl(scan.clahe_image_url);
  const claheUrl = scan.stages_data_urls?.clahe || resolveAssetUrl(scan.clahe_image_url);
  const gradcamUrl =
    scan.stages_data_urls?.gradcam || resolveAssetUrl(scan.gradcam_image_url);

  const stageMap: Record<
    FilmstripStageKey,
    { badge: string; title: string; imageUrl: string }
  > = {
    raw: { badge: "STAGE 1", title: "Raw Input", imageUrl: rawUrl },
    resized: { badge: "STAGE 2", title: "224×224 Resize", imageUrl: resizedUrl },
    denoised: { badge: "STAGE 3", title: "Gaussian Denoised", imageUrl: denoisedUrl },
    clahe: { badge: "STAGE 4", title: "CLAHE Enhanced", imageUrl: claheUrl },
    gradcam: {
      badge: "EXPLAINABILITY",
      title: "Grad-CAM Localization",
      imageUrl: gradcamUrl,
    },
  };

  const activeLoupeStage = stageMap[selectedStage] ?? stageMap.gradcam;

  const leftSrc = leftLayer === "raw" ? rawUrl : claheUrl;
  const leftLabel = leftLayer === "raw" ? "Raw Input" : "CLAHE Enhanced";
  const rightSrc = rightLayer === "clahe" ? claheUrl : gradcamUrl;
  const rightLabel =
    rightLayer === "clahe" ? "CLAHE Enhanced" : "Grad-CAM Localization";

  const updateSplitFromClientX = (clientX: number) => {
    if (!splitBoxRef.current) return;
    const rect = splitBoxRef.current.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setSplitPct(Math.min(Math.max(pct, 0), 100));
  };

  const handleCurtainPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    setIsDraggingCurtain(true);
    updateSplitFromClientX(e.clientX);
  };

  const handleCurtainPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!isDraggingCurtain) return;
    updateSplitFromClientX(e.clientX);
  };

  const handleCurtainPointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (isDraggingCurtain) {
      e.currentTarget.releasePointerCapture(e.pointerId);
      setIsDraggingCurtain(false);
    }
  };

  const handleCurtainKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    const step = e.shiftKey ? 10 : 2;
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      setSplitPct((prev) => Math.max(0, prev - step));
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      setSplitPct((prev) => Math.min(100, prev + step));
    } else if (e.key === "Home") {
      e.preventDefault();
      setSplitPct(0);
    } else if (e.key === "End") {
      e.preventDefault();
      setSplitPct(100);
    }
  };

  const updateQuadCursor = (clientX: number, clientY: number, el: HTMLDivElement) => {
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const normX = Math.min(Math.max((clientX - rect.left) / rect.width, 0), 1);
    const normY = Math.min(Math.max((clientY - rect.top) / rect.height, 0), 1);
    setQuadCursor({ active: true, normX, normY });
  };

  const quadPanels = [
    { key: "raw", title: "1. Raw Input", url: rawUrl },
    { key: "denoised", title: "2. Gaussian Denoised", url: denoisedUrl },
    { key: "clahe", title: "3. CLAHE Enhanced", url: claheUrl },
    { key: "gradcam", title: "4. Grad-CAM Localization", url: gradcamUrl },
  ];

  return (
    <div className="space-y-4">
      {/* 4-Mode Segmented Switcher */}
      <div
        role="tablist"
        aria-label="Scan Inspection Mode"
        className="grid grid-cols-2 gap-1.5 rounded-xl border border-slate-200 bg-slate-100 p-1 sm:grid-cols-4"
      >
        {MODE_OPTIONS.map((opt) => {
          const Icon = opt.icon;
          const active = mode === opt.id;
          return (
            <button
              key={opt.id}
              type="button"
              role="tab"
              aria-selected={active}
              onClick={() => onModeChange(opt.id)}
              className={`relative inline-flex min-h-[44px] cursor-pointer items-center justify-center gap-2 rounded-lg px-3 py-2 text-xs font-semibold transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] ${
                active
                  ? "bg-white text-slate-900 shadow-2xs"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              <Icon
                className={`h-4 w-4 ${active ? "text-[#0D9488]" : "text-slate-500"}`}
                aria-hidden="true"
              />
              <span>{opt.label}</span>
              {active && (
                <motion.span
                  layoutId="comparator-mode-pill"
                  transition={{ type: "spring", stiffness: 360, damping: 32 }}
                  className="pointer-events-none absolute inset-0 rounded-lg border border-[#0D9488]/40"
                />
              )}
            </button>
          );
        })}
      </div>

      {/* Mode 1: Optical Loupe */}
      {mode === "loupe" && (
        <MagneticLoupeViewer
          imageUrl={activeLoupeStage.imageUrl}
          alt={`${scan.scan_id} - ${activeLoupeStage.title}`}
          zoom={2.5}
          aspectClassName="aspect-[16/11] max-h-[380px] w-full"
          overlayBadge={
            <div className="inline-flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-900/90 px-2.5 py-1 text-xs text-white">
              <span className="font-mono-telemetry text-[11px] font-semibold text-[#2DD4BF]">
                {activeLoupeStage.badge}
              </span>
              <span className="font-medium">{activeLoupeStage.title}</span>
            </div>
          }
        />
      )}

      {/* Mode 2: Split-Curtain & Layer Opacity Lab */}
      {mode === "split" && (
        <div className="space-y-3">
          {/* Layer Selectors & Opacity Control */}
          <div className="grid grid-cols-1 gap-3 rounded-xl border border-slate-200 bg-[#F8FAFC] p-3.5 lg:grid-cols-12 lg:items-center">
            <div className="flex flex-wrap items-center gap-1.5 lg:col-span-4">
              <span className="mr-1 text-xs font-semibold text-slate-700">Left:</span>
              {(
                [
                  { id: "raw", label: "Raw Input" },
                  { id: "clahe", label: "CLAHE" },
                ] as const
              ).map((item) => (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setLeftLayer(item.id)}
                  aria-pressed={leftLayer === item.id}
                  className={`min-h-[44px] cursor-pointer rounded-lg border px-3 text-xs font-semibold transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] ${
                    leftLayer === item.id
                      ? "border-[#0D9488] bg-white text-slate-900 shadow-2xs"
                      : "border-slate-200 bg-slate-50 text-slate-600 hover:bg-white"
                  }`}
                >
                  {item.label}
                </button>
              ))}
            </div>

            <div className="flex flex-wrap items-center gap-1.5 lg:col-span-4">
              <span className="mr-1 text-xs font-semibold text-slate-700">Right:</span>
              {(
                [
                  { id: "clahe", label: "CLAHE" },
                  { id: "gradcam", label: "Grad-CAM" },
                ] as const
              ).map((item) => (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setRightLayer(item.id)}
                  aria-pressed={rightLayer === item.id}
                  className={`min-h-[44px] cursor-pointer rounded-lg border px-3 text-xs font-semibold transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] ${
                    rightLayer === item.id
                      ? "border-[#0D9488] bg-white text-slate-900 shadow-2xs"
                      : "border-slate-200 bg-slate-50 text-slate-600 hover:bg-white"
                  }`}
                >
                  {item.label}
                </button>
              ))}
            </div>

            <div className="flex items-center gap-2.5 lg:col-span-4">
              <SlidersHorizontal
                className="h-4 w-4 shrink-0 text-[#0D9488]"
                aria-hidden="true"
              />
              <label
                htmlFor="split-curtain-opacity"
                className="shrink-0 text-xs font-semibold text-slate-700"
              >
                Overlay
              </label>
              <input
                id="split-curtain-opacity"
                type="range"
                min={0}
                max={100}
                step={5}
                value={overlayOpacity}
                onChange={(e) => setOverlayOpacity(Number(e.target.value))}
                className="nx-range w-full"
              />
              <span className="w-11 shrink-0 text-right font-mono-telemetry text-xs font-semibold text-slate-900">
                {overlayOpacity}%
              </span>
            </div>
          </div>

          {/* Interactive Split-Curtain Viewport */}
          <div
            ref={splitBoxRef}
            onPointerDown={handleCurtainPointerDown}
            onPointerMove={handleCurtainPointerMove}
            onPointerUp={handleCurtainPointerUp}
            onPointerCancel={handleCurtainPointerUp}
            className="relative aspect-[16/11] max-h-[380px] w-full cursor-ew-resize overflow-hidden rounded-xl border border-slate-200 bg-slate-950 select-none touch-none"
          >
            {/* Base Left Layer */}
            <img
              src={leftSrc}
              alt={`${scan.scan_id} ${leftLabel}`}
              draggable={false}
              className="pointer-events-none absolute inset-0 h-full w-full object-contain"
            />

            {/* Clipped Right / Overlay Layer */}
            <img
              src={rightSrc}
              alt={`${scan.scan_id} ${rightLabel}`}
              draggable={false}
              style={{
                clipPath: `inset(0 0 0 ${splitPct}%)`,
                opacity: overlayOpacity / 100,
              }}
              className="pointer-events-none absolute inset-0 h-full w-full object-contain"
            />

            {/* Corner Telemetry Badges */}
            <div className="pointer-events-none absolute top-2.5 left-2.5 z-10 rounded-lg border border-slate-700 bg-slate-900/90 px-2.5 py-1 font-mono-telemetry text-[11px] font-semibold text-slate-100">
              LEFT: {leftLabel}
            </div>
            <div className="pointer-events-none absolute top-2.5 right-2.5 z-10 rounded-lg border border-slate-700 bg-slate-900/90 px-2.5 py-1 font-mono-telemetry text-[11px] font-semibold text-[#2DD4BF]">
              RIGHT: {rightLabel} ({overlayOpacity}%)
            </div>

            {/* Vertical Divider & Keyboard-Accessible Handle */}
            <div
              role="slider"
              tabIndex={0}
              aria-label="Split curtain comparator divider"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={Math.round(splitPct)}
              onKeyDown={handleCurtainKeyDown}
              style={{ left: `${splitPct}%` }}
              className="absolute inset-y-0 z-20 -translate-x-1/2 focus-visible:outline-none"
            >
              <div className="mx-auto h-full w-0.5 bg-[#2DD4BF] shadow-sm" />
              <div className="absolute top-1/2 left-1/2 flex min-h-[44px] min-w-[44px] -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border-2 border-white bg-[#0F766E] text-white shadow-lg ring-2 ring-slate-900/40">
                <MoveHorizontal className="h-5 w-5" aria-hidden="true" />
              </div>
            </div>

            <div className="pointer-events-none absolute bottom-2.5 left-1/2 z-10 -translate-x-1/2 rounded-md border border-slate-700 bg-slate-900/90 px-2.5 py-1 font-mono-telemetry text-[11px] text-slate-100">
              SPLIT: {Math.round(splitPct)}% • Use drag or ArrowLeft / ArrowRight
            </div>
          </div>
        </div>
      )}

      {/* Mode 3: Quad-View Synchronization Grid */}
      {mode === "quad" && (
        <div className="space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600">
            <span className="font-semibold text-slate-800">
              Synchronized 4-Panel Clinical Comparison
            </span>
            <span className="font-mono-telemetry text-[11px] text-[#0F766E]">
              {quadCursor.active
                ? `SYNC RETICLE: X:${String(Math.round(quadCursor.normX * 224)).padStart(3, "0")} Y:${String(Math.round(quadCursor.normY * 224)).padStart(3, "0")}`
                : "Hover any panel to synchronize anatomical crosshair"}
            </span>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            {quadPanels.map((panel) => (
              <div
                key={panel.key}
                onPointerMove={(e) =>
                  updateQuadCursor(e.clientX, e.clientY, e.currentTarget)
                }
                onPointerLeave={() =>
                  setQuadCursor((prev) => ({ ...prev, active: false }))
                }
                onTouchMove={(e) => {
                  if (e.touches.length > 0) {
                    updateQuadCursor(
                      e.touches[0].clientX,
                      e.touches[0].clientY,
                      e.currentTarget
                    );
                  }
                }}
                onTouchEnd={() =>
                  setQuadCursor((prev) => ({ ...prev, active: false }))
                }
                className="relative aspect-square overflow-hidden rounded-xl border border-slate-200 bg-slate-950 select-none cursor-crosshair"
              >
                <img
                  src={panel.url}
                  alt={`${scan.scan_id} ${panel.title}`}
                  draggable={false}
                  className="h-full w-full object-contain"
                />
                <div className="pointer-events-none absolute top-2 left-2 rounded-md border border-slate-700 bg-slate-900/90 px-2 py-0.5 font-mono-telemetry text-[11px] font-semibold text-slate-100">
                  {panel.title}
                </div>

                {quadCursor.active && (
                  <div aria-hidden="true" className="pointer-events-none absolute inset-0">
                    <div
                      style={{ top: `${quadCursor.normY * 100}%` }}
                      className="absolute inset-x-0 h-px bg-[#2DD4BF]/80"
                    />
                    <div
                      style={{ left: `${quadCursor.normX * 100}%` }}
                      className="absolute inset-y-0 w-px bg-[#2DD4BF]/80"
                    />
                    <div
                      style={{
                        left: `${quadCursor.normX * 100}%`,
                        top: `${quadCursor.normY * 100}%`,
                      }}
                      className="absolute h-3 w-3 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-[#2DD4BF] bg-slate-950/60"
                    />
                  </div>
                )}
              </div>
            ))}
          </div>
        </div>
      )}
      {/* Mode 4: Interactive Lesion Measurement Caliper & ROI Annotation */}
      {mode === "caliper" && (
        <div className="space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2.5 rounded-xl border border-slate-200 bg-[#F8FAFC] p-3">
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="mr-1 text-xs font-semibold text-slate-700">Frame:</span>
              {(
                [
                  { id: "gradcam", label: "Grad-CAM" },
                  { id: "clahe", label: "CLAHE" },
                ] as const
              ).map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => setCaliperLayer(opt.id)}
                  aria-pressed={caliperLayer === opt.id}
                  className={`min-h-[44px] cursor-pointer rounded-lg border px-3 text-xs font-semibold transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] ${
                    caliperLayer === opt.id
                      ? "border-[#0D9488] bg-white text-slate-900 shadow-2xs"
                      : "border-slate-200 bg-slate-50 text-slate-600 hover:bg-white"
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>

            <div className="flex basis-full items-center gap-2 sm:basis-auto sm:flex-1 sm:min-w-[200px] sm:max-w-xs">
              <label
                htmlFor="caliper-roi-label"
                className="shrink-0 text-xs font-semibold text-slate-700"
              >
                Label:
              </label>
              <input
                id="caliper-roi-label"
                type="text"
                value={caliperLabel}
                onChange={(e) => setCaliperLabel(e.target.value)}
                className="min-h-[44px] w-full rounded-lg border border-slate-300 bg-white px-2.5 text-xs text-slate-900 focus:border-[#0284C7] focus:outline-none focus:ring-2 focus:ring-[#0284C7]/25"
              />
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => {
                  setAnnotations([]);
                  setCaliperFeedback(null);
                }}
                disabled={annotations.length === 0 || isSavingCaliper}
                className="inline-flex min-h-[44px] cursor-pointer items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 text-xs font-semibold text-slate-700 hover:bg-slate-50 disabled:opacity-50"
              >
                <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Clear</span>
              </button>
              <button
                type="button"
                onClick={() => void handleSaveAnnotations()}
                disabled={isSavingCaliper}
                className="inline-flex min-h-[44px] cursor-pointer items-center gap-1.5 rounded-lg bg-[#0F766E] px-3.5 text-xs font-semibold text-white hover:bg-[#115E59] disabled:opacity-60"
              >
                <Save className="h-3.5 w-3.5" aria-hidden="true" />
                <span>{isSavingCaliper ? "Saving..." : "Save Caliper ROI"}</span>
              </button>
            </div>
          </div>

          {caliperFeedback && (
            <div
              role={caliperFeedback.type === "error" ? "alert" : "status"}
              className={`flex items-center gap-2 rounded-xl border px-3 py-2 text-xs font-medium ${
                caliperFeedback.type === "success"
                  ? "border-emerald-200 bg-emerald-50 text-emerald-900"
                  : "border-rose-200 bg-rose-50 text-rose-900"
              }`}
            >
              {caliperFeedback.type === "success" ? (
                <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-700" aria-hidden="true" />
              ) : (
                <AlertCircle className="h-4 w-4 shrink-0 text-rose-700" aria-hidden="true" />
              )}
              <span>{caliperFeedback.text}</span>
            </div>
          )}

          {/* Click-and-Drag Measurement Canvas */}
          <div
            ref={caliperBoxRef}
            onPointerDown={handleCaliperPointerDown}
            onPointerMove={handleCaliperPointerMove}
            onPointerUp={handleCaliperPointerUp}
            onPointerCancel={handleCaliperPointerUp}
            aria-label="Interactive lesion measurement caliper canvas — drag to measure"
            className="relative aspect-square max-h-[380px] w-full cursor-crosshair overflow-hidden rounded-xl border border-slate-200 bg-slate-950 select-none touch-none mx-auto"
          >
            <img
              src={caliperLayer === "gradcam" ? gradcamUrl : claheUrl}
              alt={`${scan.scan_id} Caliper Canvas`}
              draggable={false}
              className="pointer-events-none h-full w-full object-contain"
            />
            <svg
              viewBox="0 0 100 100"
              preserveAspectRatio="none"
              className="pointer-events-none absolute inset-0 h-full w-full"
            >
              {annotations.map((ann) => {
                const mx = ((ann.x1_norm + ann.x2_norm) / 2) * 100;
                const my = ((ann.y1_norm + ann.y2_norm) / 2) * 100;
                return (
                  <g key={ann.id}>
                    <line
                      x1={ann.x1_norm * 100}
                      y1={ann.y1_norm * 100}
                      x2={ann.x2_norm * 100}
                      y2={ann.y2_norm * 100}
                      stroke="#2DD4BF"
                      strokeWidth="0.9"
                    />
                    <circle cx={ann.x1_norm * 100} cy={ann.y1_norm * 100} r="1.4" fill="#FFFFFF" stroke="#0F766E" strokeWidth="0.5" />
                    <circle cx={ann.x2_norm * 100} cy={ann.y2_norm * 100} r="1.4" fill="#FFFFFF" stroke="#0F766E" strokeWidth="0.5" />
                    <rect
                      x={Math.min(Math.max(mx - 14, 2), 70)}
                      y={Math.min(Math.max(my - 6, 2), 90)}
                      width="28"
                      height="6"
                      rx="1.5"
                      fill="rgba(15, 23, 42, 0.88)"
                    />
                    <text
                      x={Math.min(Math.max(mx, 16), 84)}
                      y={Math.min(Math.max(my - 2, 6), 94)}
                      textAnchor="middle"
                      fill="#2DD4BF"
                      fontSize="3.2"
                      fontFamily="monospace"
                      fontWeight="bold"
                    >
                      {ann.length_mm != null ? `${ann.length_mm.toFixed(1)}mm` : `${ann.length_px.toFixed(0)}px`}
                    </text>
                  </g>
                );
              })}

              {draftCaliper && (
                <line
                  x1={draftCaliper.x1 * 100}
                  y1={draftCaliper.y1 * 100}
                  x2={draftCaliper.x2 * 100}
                  y2={draftCaliper.y2 * 100}
                  stroke="#38BDF8"
                  strokeDasharray="1.8 1.2"
                  strokeWidth="0.9"
                />
              )}
            </svg>

            <div className="pointer-events-none absolute bottom-2 left-2.5 rounded-md border border-slate-700 bg-slate-900/90 px-2.5 py-1 font-mono-telemetry text-[11px] text-slate-100">
              Drag across lesion to place caliper • {annotations.length} ROI(s) recorded
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

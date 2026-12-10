import { useEffect, useMemo, useState } from "react";
import { motion } from "framer-motion";
import {
  Activity,
  AlertCircle,
  ArrowLeftRight,
  CheckCircle2,
  FileText,
  GitCompareArrows,
  Loader2,
  MapPin,
  TrendingDown,
  TrendingUp,
} from "lucide-react";
import { ApiError, apiClient, resolveAssetUrl } from "../lib/api";
import { formatClinicalTimestamp, getTumorBadgeClass } from "../lib/clinical";
import type { ScanRecord } from "../types/api";
import { SpatialTiltStage } from "./ui/SpatialTiltStage";
import { TiltCard } from "./ui/TiltCard";

type LongitudinalLayer = "gradcam" | "clahe" | "raw";

interface LongitudinalComparatorProps {
  activeScanId: string | null;
  onSelectWorkbenchScan: (scanId: string) => void;
}

const LAYER_OPTIONS: Array<{ id: LongitudinalLayer; label: string }> = [
  { id: "gradcam", label: "Grad-CAM Localization" },
  { id: "clahe", label: "CLAHE Enhanced" },
  { id: "raw", label: "Raw MRI" },
];

const CANONICAL_CLASSES = ["Glioma", "Meningioma", "Pituitary", "No-Tumor"] as const;

function getLayerUrl(scan: ScanRecord, layer: LongitudinalLayer): string {
  if (layer === "raw") return resolveAssetUrl(scan.raw_image_url);
  if (layer === "clahe") return resolveAssetUrl(scan.clahe_image_url);
  return resolveAssetUrl(scan.gradcam_image_url);
}

function formatSignedDelta(value: number, decimals: number, suffix = ""): string {
  const sign = value > 0 ? "+" : "";
  return `${sign}${value.toFixed(decimals)}${suffix}`;
}

export function LongitudinalComparator({
  activeScanId,
  onSelectWorkbenchScan,
}: LongitudinalComparatorProps) {
  const [history, setHistory] = useState<ScanRecord[]>([]);
  const [isLoading, setIsLoading] = useState<boolean>(true);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const [scanAId, setScanAId] = useState<string>("");
  const [scanBId, setScanBId] = useState<string>("");
  const [activeLayer, setActiveLayer] = useState<LongitudinalLayer>("gradcam");

  const [syncCursor, setSyncCursor] = useState<{
    active: boolean;
    normX: number;
    normY: number;
  }>({ active: false, normX: 0.5, normY: 0.5 });

  useEffect(() => {
    let mounted = true;

    const loadHistory = async () => {
      setIsLoading(true);
      setErrorMessage(null);
      try {
        const scans = await apiClient.getHistory({ limit: 100 });
        if (!mounted) return;
        setHistory(scans);

        if (scans.length >= 2) {
          const initialA =
            (activeScanId && scans.find((s) => s.scan_id === activeScanId)) ||
            scans[0];
          const samePatientFollowUp = scans.find(
            (s) =>
              s.scan_id !== initialA.scan_id &&
              s.patient_label.trim().toLowerCase() ===
                initialA.patient_label.trim().toLowerCase()
          );
          const initialB =
            samePatientFollowUp ||
            scans.find((s) => s.scan_id !== initialA.scan_id) ||
            scans[1];

          setScanAId(initialA.scan_id);
          setScanBId(initialB.scan_id);
        } else if (scans.length === 1) {
          setScanAId(scans[0].scan_id);
          setScanBId("");
        }
      } catch (err) {
        if (!mounted) return;
        setErrorMessage(
          err instanceof ApiError
            ? err.detail
            : "Unable to load scan history for longitudinal comparison."
        );
      } finally {
        if (mounted) {
          setIsLoading(false);
        }
      }
    };

    void loadHistory();
    return () => {
      mounted = false;
    };
  }, [activeScanId]);

  const scanA = useMemo(
    () => history.find((s) => s.scan_id === scanAId) ?? null,
    [history, scanAId]
  );
  const scanB = useMemo(
    () => history.find((s) => s.scan_id === scanBId) ?? null,
    [history, scanBId]
  );

  const handleSwap = () => {
    if (!scanAId || !scanBId) return;
    setScanAId(scanBId);
    setScanBId(scanAId);
  };

  const updateSyncPointer = (clientX: number, clientY: number, el: HTMLDivElement) => {
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const normX = Math.min(Math.max((clientX - rect.left) / rect.width, 0), 1);
    const normY = Math.min(Math.max((clientY - rect.top) / rect.height, 0), 1);
    setSyncCursor({ active: true, normX, normY });
  };

  if (isLoading) {
    return (
      <div className="glass-panel flex min-h-[380px] flex-col items-center justify-center rounded-2xl p-8 text-slate-600">
        <Loader2 className="h-7 w-7 animate-spin text-[#0D9488]" aria-hidden="true" />
        <p className="mt-3 text-sm font-medium">
          Loading scan archive for longitudinal follow-up comparison...
        </p>
      </div>
    );
  }

  if (errorMessage) {
    return (
      <div
        role="alert"
        className="flex items-center gap-2.5 rounded-2xl border border-rose-200 bg-rose-50 p-5 text-sm text-rose-900"
      >
        <AlertCircle className="h-5 w-5 shrink-0 text-rose-700" aria-hidden="true" />
        <span>{errorMessage}</span>
      </div>
    );
  }

  if (history.length < 2) {
    return (
      <div className="glass-panel flex min-h-[380px] flex-col items-center justify-center rounded-2xl p-8 text-center">
        <div className="flex h-14 w-14 items-center justify-center rounded-2xl border border-slate-200 bg-[#F8FAFC] text-[#0D9488]">
          <GitCompareArrows className="h-7 w-7" aria-hidden="true" />
        </div>
        <h1 className="mt-4 text-xl font-bold text-slate-900">
          Longitudinal Follow-Up Comparator Requires Two Scans
        </h1>
        <p className="mt-2 max-w-md text-sm leading-relaxed text-slate-600">
          You currently have {history.length} persisted scan{history.length === 1 ? "" : "s"}.
          Analyze a second follow-up MRI scan in the Diagnosis Workbench to compare baseline
          vs. follow-up progression, confidence shifts, and Grad-CAM hotspot area deltas.
        </p>
      </div>
    );
  }

  const sameClass =
    scanA && scanB
      ? scanA.predicted_class.toLowerCase() === scanB.predicted_class.toLowerCase()
      : true;
  const confidenceDelta = scanA && scanB ? scanB.confidence - scanA.confidence : 0;

  const gmA = scanA?.gradcam_metrics ?? null;
  const gmB = scanB?.gradcam_metrics ?? null;
  const coverageDelta =
    gmA && gmB ? gmB.hotspot_coverage_pct - gmA.hotspot_coverage_pct : null;
  const peakDelta = gmA && gmB ? gmB.peak_activation - gmA.peak_activation : null;
  const quadrantChanged =
    gmA && gmB
      ? gmA.primary_quadrant.toLowerCase() !== gmB.primary_quadrant.toLowerCase()
      : false;

  const classRows = CANONICAL_CLASSES.map((cls) => {
    const rawA = scanA?.probabilities?.[cls] ?? 0;
    const rawB = scanB?.probabilities?.[cls] ?? 0;
    const pctA = rawA > 1 ? rawA : rawA * 100;
    const pctB = rawB > 1 ? rawB : rawB * 100;
    return {
      className: cls,
      pctA,
      pctB,
      delta: pctB - pctA,
    };
  });

  return (
    <div className="space-y-6">
      {/* Header & Study Selectors */}
      <section
        aria-label="Longitudinal Study Selector"
        className="glass-panel glass-card-hover rounded-2xl p-5 sm:p-6"
      >
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <GitCompareArrows className="h-5 w-5 text-[#0D9488]" aria-hidden="true" />
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <h1 className="text-lg font-bold text-slate-900">
                  Longitudinal Follow-Up Scan Comparator
                </h1>
                <span className="inline-flex items-center gap-1.5 rounded-full border border-teal-200 bg-teal-50/90 px-2.5 py-0.5 font-mono-telemetry text-[10px] font-bold text-[#0F766E]">
                  <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-[#0D9488]" aria-hidden="true" />
                  LIVE DELTA ENGINE
                </span>
              </div>
              <p className="text-xs text-slate-600">
                Compare Baseline (Scan A) vs. Follow-Up (Scan B) with synchronized anatomical
                reticles and quantitative Grad-CAM progression telemetry.
              </p>
            </div>
          </div>

          {/* Layer Selector */}
          <div
            role="radiogroup"
            aria-label="Synchronized Comparison Layer"
            className="flex flex-wrap items-center gap-1 rounded-xl border border-slate-200 bg-slate-100 p-1"
          >
            {LAYER_OPTIONS.map((opt) => {
              const selected = activeLayer === opt.id;
              return (
                <button
                  key={opt.id}
                  type="button"
                  role="radio"
                  aria-checked={selected}
                  onClick={() => setActiveLayer(opt.id)}
                  className={`min-h-[44px] cursor-pointer rounded-lg px-3 text-xs font-semibold transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] ${
                    selected
                      ? "bg-white text-slate-900 shadow-2xs"
                      : "text-slate-600 hover:text-slate-900"
                  }`}
                >
                  {opt.label}
                </button>
              );
            })}
          </div>
        </div>

        {/* Scan A / Swap / Scan B Controls */}
        <div className="mt-5 grid grid-cols-1 gap-3 lg:grid-cols-11 lg:items-end">
          <div className="lg:col-span-5">
            <label
              htmlFor="longitudinal-scan-a"
              className="block text-xs font-bold uppercase tracking-wider text-slate-700"
            >
              Scan A (Baseline)
            </label>
            <select
              id="longitudinal-scan-a"
              value={scanAId}
              onChange={(e) => setScanAId(e.target.value)}
              className="mt-1.5 min-h-[44px] w-full cursor-pointer rounded-xl border border-slate-300 bg-[#F8FAFC] px-3 text-sm font-medium text-slate-900 focus:border-[#0284C7] focus:bg-white focus:outline-none focus:ring-2 focus:ring-[#0284C7]/25"
            >
              {history.map((item) => (
                <option key={item.scan_id} value={item.scan_id}>
                  {item.scan_id} • {item.patient_label} • {item.predicted_class} (
                  {item.confidence.toFixed(1)}%) • {formatClinicalTimestamp(item.created_at)}
                </option>
              ))}
            </select>
          </div>

          <div className="flex justify-center lg:col-span-1">
            <button
              type="button"
              onClick={handleSwap}
              aria-label="Swap Scan A and Scan B"
              className="inline-flex min-h-[44px] w-full cursor-pointer items-center justify-center gap-1.5 rounded-xl border border-slate-300 bg-white px-3 text-xs font-semibold text-slate-800 transition-colors hover:bg-slate-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] lg:w-auto"
            >
              <ArrowLeftRight className="h-4 w-4 text-[#0D9488]" aria-hidden="true" />
              <span className="lg:hidden">Swap A ↔ B</span>
            </button>
          </div>

          <div className="lg:col-span-5">
            <label
              htmlFor="longitudinal-scan-b"
              className="block text-xs font-bold uppercase tracking-wider text-slate-700"
            >
              Scan B (Follow-Up)
            </label>
            <select
              id="longitudinal-scan-b"
              value={scanBId}
              onChange={(e) => setScanBId(e.target.value)}
              className="mt-1.5 min-h-[44px] w-full cursor-pointer rounded-xl border border-slate-300 bg-[#F8FAFC] px-3 text-sm font-medium text-slate-900 focus:border-[#0284C7] focus:bg-white focus:outline-none focus:ring-2 focus:ring-[#0284C7]/25"
            >
              {history.map((item) => (
                <option key={item.scan_id} value={item.scan_id}>
                  {item.scan_id} • {item.patient_label} • {item.predicted_class} (
                  {item.confidence.toFixed(1)}%) • {formatClinicalTimestamp(item.created_at)}
                </option>
              ))}
            </select>
          </div>
        </div>
      </section>

      {scanA && scanB && (
        <>
          {/* Synchronized Dual Spatial Inspection Viewport */}
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
            {(
              [
                { roleLabel: "SCAN A • BASELINE", scan: scanA },
                { roleLabel: "SCAN B • FOLLOW-UP", scan: scanB },
              ] as const
            ).map(({ roleLabel, scan }) => (
              <SpatialTiltStage key={roleLabel} maxTiltDeg={3} className="rounded-2xl">
                <section
                  aria-label={`${roleLabel} Viewport`}
                  className="glass-panel glass-card-hover rounded-2xl p-4 sm:p-5"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <span className="font-mono-telemetry text-[11px] font-semibold text-[#0F766E]">
                        {roleLabel}
                      </span>
                      <div className="mt-0.5 flex flex-wrap items-center gap-2">
                        <span className="font-mono-telemetry text-sm font-bold text-slate-900">
                          {scan.scan_id}
                        </span>
                        <span className="text-xs font-medium text-slate-600">
                          {scan.patient_label} • {scan.tesla_strength}
                        </span>
                      </div>
                    </div>

                    <div className="flex items-center gap-2">
                      <span
                        className={`rounded-md px-2.5 py-0.5 text-xs font-bold ${getTumorBadgeClass(
                          scan.predicted_class
                        )}`}
                      >
                        {scan.predicted_class}
                      </span>
                      <span className="font-mono-telemetry text-base font-bold text-slate-900">
                        {scan.confidence.toFixed(2)}%
                      </span>
                    </div>
                  </div>

                  {/* Synchronized Reticle Frame */}
                  <div
                    onPointerMove={(e) =>
                      updateSyncPointer(e.clientX, e.clientY, e.currentTarget)
                    }
                    onPointerLeave={() =>
                      setSyncCursor((prev) => ({ ...prev, active: false }))
                    }
                    onTouchMove={(e) => {
                      if (e.touches.length > 0) {
                        updateSyncPointer(
                          e.touches[0].clientX,
                          e.touches[0].clientY,
                          e.currentTarget
                        );
                      }
                    }}
                    onTouchEnd={() =>
                      setSyncCursor((prev) => ({ ...prev, active: false }))
                    }
                    className="relative mt-3 aspect-[16/12] w-full cursor-crosshair overflow-hidden rounded-xl border border-slate-200 bg-slate-950 select-none touch-none"
                  >
                    <img
                      src={getLayerUrl(scan, activeLayer)}
                      alt={`${scan.scan_id} ${activeLayer}`}
                      draggable={false}
                      className="h-full w-full object-contain"
                    />

                    {syncCursor.active && (
                      <div aria-hidden="true" className="pointer-events-none absolute inset-0">
                        <div
                          style={{ top: `${syncCursor.normY * 100}%` }}
                          className="absolute inset-x-0 h-px bg-[#2DD4BF]/85"
                        />
                        <div
                          style={{ left: `${syncCursor.normX * 100}%` }}
                          className="absolute inset-y-0 w-px bg-[#2DD4BF]/85"
                        />
                        <div
                          style={{
                            left: `${syncCursor.normX * 100}%`,
                            top: `${syncCursor.normY * 100}%`,
                          }}
                          className="absolute h-4 w-4 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-[#2DD4BF] bg-slate-950/60"
                        />
                      </div>
                    )}

                    <div className="pointer-events-none absolute right-2.5 bottom-2.5 rounded-md border border-slate-700 bg-slate-900/90 px-2 py-1 font-mono-telemetry text-[11px] text-slate-100">
                      {syncCursor.active
                        ? `SYNC X:${String(Math.round(syncCursor.normX * 224)).padStart(3, "0")} Y:${String(Math.round(syncCursor.normY * 224)).padStart(3, "0")}`
                        : "Hover or touch-drag to sync coordinates"}
                    </div>
                  </div>

                  <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600">
                    <span className="font-mono-telemetry">
                      {formatClinicalTimestamp(scan.created_at)}
                    </span>
                    <button
                      type="button"
                      onClick={() => onSelectWorkbenchScan(scan.scan_id)}
                      className="inline-flex min-h-[44px] cursor-pointer items-center rounded-lg border border-slate-200 bg-[#F8FAFC] px-3 text-xs font-semibold text-slate-800 transition-colors hover:bg-white focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7]"
                    >
                      Open in Workbench
                    </button>
                  </div>
                </section>
              </SpatialTiltStage>
            ))}
          </div>

          {/* Quantitative Longitudinal Progression / Regression Telemetry Strip */}
          <motion.section
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.22, ease: "easeOut" }}
            aria-label="Longitudinal Progression Telemetry"
            className="grid grid-cols-1 gap-4 md:grid-cols-3"
          >
            {/* 1. Diagnostic Trajectory */}
            <TiltCard maxTiltDeg={3} className="rounded-2xl">
              <div className="glass-panel glass-card-hover h-full rounded-2xl p-5">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-bold uppercase tracking-wider text-slate-600">
                    Diagnostic Trajectory
                  </span>
                  {sameClass ? (
                    <span className="inline-flex items-center gap-1 rounded-md border border-teal-200 bg-teal-50 px-2 py-0.5 text-[11px] font-bold text-teal-900">
                      <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
                      Consistent Diagnosis
                    </span>
                  ) : (
                    <span className="rounded-md border border-amber-200 bg-amber-50 px-2 py-0.5 text-[11px] font-bold text-amber-900">
                      Class Shift: {scanA.predicted_class} → {scanB.predicted_class}
                    </span>
                  )}
                </div>
                <div className="mt-3 flex items-baseline gap-2">
                  <span className="font-mono-telemetry text-2xl font-bold text-slate-900">
                    {formatSignedDelta(confidenceDelta, 2, "%")}
                  </span>
                  <span className="text-xs text-slate-600">confidence delta (B − A)</span>
                </div>
              </div>
            </TiltCard>

            {/* 2. Grad-CAM Hotspot Area Delta */}
            <TiltCard maxTiltDeg={3} className="rounded-2xl">
              <div className="glass-panel glass-card-hover h-full rounded-2xl p-5">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-bold uppercase tracking-wider text-slate-600">
                    Grad-CAM Hotspot Area
                  </span>
                  {coverageDelta !== null ? (
                    coverageDelta > 1.0 ? (
                      <span className="inline-flex items-center gap-1 rounded-md border border-rose-200 bg-rose-50 px-2 py-0.5 text-[11px] font-bold text-rose-900">
                        <TrendingUp className="h-3.5 w-3.5" aria-hidden="true" />
                        Hotspot Expansion
                      </span>
                    ) : coverageDelta < -1.0 ? (
                      <span className="inline-flex items-center gap-1 rounded-md border border-emerald-200 bg-emerald-50 px-2 py-0.5 text-[11px] font-bold text-emerald-900">
                        <TrendingDown className="h-3.5 w-3.5" aria-hidden="true" />
                        Hotspot Regression
                      </span>
                    ) : (
                      <span className="rounded-md border border-teal-200 bg-teal-50 px-2 py-0.5 text-[11px] font-bold text-teal-900">
                        Stable Footprint
                      </span>
                    )
                  ) : (
                    <span className="rounded-md border border-slate-200 bg-slate-50 px-2 py-0.5 text-[11px] font-medium text-slate-600">
                      Legacy Record
                    </span>
                  )}
                </div>
                <div className="mt-3 flex flex-wrap items-baseline gap-2">
                  <span className="font-mono-telemetry text-2xl font-bold text-slate-900">
                    {coverageDelta !== null
                      ? formatSignedDelta(coverageDelta, 2, "%")
                      : "N/A"}
                  </span>
                  {coverageDelta !== null && (
                    <span
                      className={`rounded-md px-2 py-0.5 font-mono-telemetry text-[11px] font-bold ${
                        coverageDelta > 0.5
                          ? "border border-rose-200 bg-rose-50 text-rose-900"
                          : coverageDelta < -0.5
                            ? "border border-emerald-200 bg-emerald-50 text-emerald-900"
                            : "border border-teal-200 bg-teal-50 text-teal-900"
                      }`}
                    >
                      {coverageDelta > 0.5
                        ? `${formatSignedDelta(coverageDelta, 1, "%")} progression`
                        : coverageDelta < -0.5
                          ? `${formatSignedDelta(coverageDelta, 1, "%")} regression`
                          : "Stable"}
                    </span>
                  )}
                  {gmA && gmB && (
                    <span className="font-mono-telemetry text-xs text-slate-600">
                      ({gmA.hotspot_coverage_pct.toFixed(1)}% →{" "}
                      {gmB.hotspot_coverage_pct.toFixed(1)}%)
                    </span>
                  )}
                </div>
              </div>
            </TiltCard>

            {/* 3. Peak Activation & Quadrant Check */}
            <TiltCard maxTiltDeg={3} className="rounded-2xl">
              <div className="glass-panel glass-card-hover h-full rounded-2xl p-5">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-bold uppercase tracking-wider text-slate-600">
                    Peak &amp; Quadrant Focus
                  </span>
                  <span
                    className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 text-[11px] font-bold ${
                      quadrantChanged
                        ? "border-amber-200 bg-amber-50 text-amber-900"
                        : "border-slate-200 bg-slate-50 text-slate-700"
                    }`}
                  >
                    <MapPin className="h-3 w-3 text-[#0D9488]" aria-hidden="true" />
                    {quadrantChanged ? "Quadrant Shift" : "Same Quadrant"}
                  </span>
                </div>
                <div className="mt-3 flex items-baseline gap-2">
                  <span className="font-mono-telemetry text-2xl font-bold text-slate-900">
                    {peakDelta !== null ? formatSignedDelta(peakDelta, 3) : "N/A"}
                  </span>
                  <span className="text-xs text-slate-600">peak activation delta</span>
                </div>
                {gmA && gmB && (
                  <p className="mt-1.5 truncate text-xs text-slate-600">
                    {gmA.primary_quadrant} → {gmB.primary_quadrant}
                  </p>
                )}
              </div>
            </TiltCard>
          </motion.section>

          {/* Side-by-Side 4-Class Probability Shift Table & Clinical Notes */}
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
            <section
              aria-label="4-Class Probability Shift Table"
              className="glass-panel glass-card-hover rounded-2xl p-5 lg:col-span-6"
            >
              <div className="flex items-center gap-2">
                <Activity className="h-4 w-4 text-[#0D9488]" aria-hidden="true" />
                <h2 className="text-sm font-bold text-slate-900">
                  4-Class Differential Probability Shift
                </h2>
              </div>

              <div className="mt-4 overflow-x-auto">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 text-slate-600">
                      <th className="py-2 pr-3 font-semibold">Class</th>
                      <th className="py-2 px-3 text-right font-semibold">Baseline (A)</th>
                      <th className="py-2 px-3 text-right font-semibold">Follow-Up (B)</th>
                      <th className="py-2 pl-3 text-right font-semibold">Delta (B − A)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {classRows.map((row) => (
                      <tr key={row.className}>
                        <td className="py-2.5 pr-3 font-semibold text-slate-900">
                          {row.className}
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono-telemetry text-slate-700">
                          {row.pctA.toFixed(2)}%
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono-telemetry text-slate-700">
                          {row.pctB.toFixed(2)}%
                        </td>
                        <td
                          className={`py-2.5 pl-3 text-right font-mono-telemetry font-bold ${
                            row.delta > 1
                              ? "text-rose-700"
                              : row.delta < -1
                                ? "text-[#0F766E]"
                                : "text-slate-600"
                          }`}
                        >
                          {formatSignedDelta(row.delta, 2, "%")}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>

            {/* Side-by-Side Radiologist Clinical Remarks */}
            <section
              aria-label="Longitudinal Clinical Remarks Comparison"
              className="glass-panel glass-card-hover rounded-2xl p-5 lg:col-span-6"
            >
              <div className="flex items-center gap-2">
                <FileText className="h-4 w-4 text-[#0284C7]" aria-hidden="true" />
                <h2 className="text-sm font-bold text-slate-900">
                  Radiologist Clinical Remarks Comparison
                </h2>
              </div>

              <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2">
                <div className="rounded-xl border border-slate-200 bg-[#F8FAFC] p-3.5">
                  <span className="font-mono-telemetry text-[11px] font-semibold text-[#0F766E]">
                    SCAN A • {scanA.scan_id}
                  </span>
                  <p className="mt-2 text-xs leading-relaxed text-slate-700">
                    {scanA.clinical_notes.trim() ||
                      "No clinical remarks recorded for Baseline scan."}
                  </p>
                </div>

                <div className="rounded-xl border border-slate-200 bg-[#F8FAFC] p-3.5">
                  <span className="font-mono-telemetry text-[11px] font-semibold text-[#0284C7]">
                    SCAN B • {scanB.scan_id}
                  </span>
                  <p className="mt-2 text-xs leading-relaxed text-slate-700">
                    {scanB.clinical_notes.trim() ||
                      "No clinical remarks recorded for Follow-Up scan."}
                  </p>
                </div>
              </div>
            </section>
          </div>
        </>
      )}
    </div>
  );
}

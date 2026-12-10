import { useEffect, useState } from "react";
import { motion } from "framer-motion";
import {
  Activity,
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  FlaskConical,
  Loader2,
  MapPin,
  ShieldCheck,
} from "lucide-react";
import { ApiError, apiClient, resolveAssetUrl } from "../../lib/api";
import { getTumorBadgeClass, getTumorBarColor } from "../../lib/clinical";
import type { ScanRecord, StressTestResponse } from "../../types/api";

interface ArtifactStressTestLabProps {
  scan: ScanRecord;
}

interface ScannerPreset {
  id: string;
  label: string;
  noise: number;
  blur: number;
  motion: number;
}

const SCANNER_PRESETS: ScannerPreset[] = [
  { id: "clean", label: "3.0T Clean Baseline", noise: 0.0, blur: 0.0, motion: 0.0 },
  { id: "legacy", label: "1.5T Legacy Coil Noise", noise: 0.25, blur: 0.1, motion: 0.0 },
  { id: "thermal", label: "Low-Field Thermal Drift", noise: 0.4, blur: 0.3, motion: 0.1 },
  { id: "motion", label: "Unrestrained Patient Motion", noise: 0.15, blur: 0.2, motion: 0.45 },
];

export function ArtifactStressTestLab({ scan }: ArtifactStressTestLabProps) {
  const [noiseLevel, setNoiseLevel] = useState<number>(0.25);
  const [blurLevel, setBlurLevel] = useState<number>(0.1);
  const [motionLevel, setMotionLevel] = useState<number>(0.0);

  const [isRunning, setIsRunning] = useState<boolean>(false);
  const [stressResult, setStressResult] = useState<StressTestResponse | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  // Reset comparison output cleanly when switching active scans
  useEffect(() => {
    setStressResult(null);
    setErrorMessage(null);
  }, [scan.scan_id]);

  const applyPreset = (preset: ScannerPreset) => {
    setNoiseLevel(preset.noise);
    setBlurLevel(preset.blur);
    setMotionLevel(preset.motion);
    setErrorMessage(null);
  };

  const handleRunStressTest = async () => {
    setIsRunning(true);
    setErrorMessage(null);
    try {
      const result = await apiClient.runStressTest(scan.scan_id, {
        noise_level: noiseLevel,
        blur_level: blurLevel,
        motion_level: motionLevel,
      });
      setStressResult(result);
    } catch (err) {
      setErrorMessage(
        err instanceof ApiError
          ? err.detail
          : "Artifact stress-test inference failed."
      );
    } finally {
      setIsRunning(false);
    }
  };

  const cleanGradcamUrl =
    scan.stages_data_urls?.gradcam || resolveAssetUrl(scan.gradcam_image_url);

  const deltaTone = (() => {
    if (!stressResult) return "";
    const absDelta = Math.abs(stressResult.confidence_delta);
    if (stressResult.prediction_flipped || absDelta > 15) {
      return "border-rose-200 bg-rose-50 text-rose-900";
    }
    if (absDelta > 5) {
      return "border-amber-200 bg-amber-50 text-amber-900";
    }
    return "border-teal-200 bg-teal-50 text-teal-900";
  })();

  const sortedDegradedProbs = stressResult
    ? Object.entries(stressResult.probabilities || {})
        .map(([cls, val]) => ({
          className: cls,
          pct: val > 1 ? val : val * 100,
        }))
        .sort((a, b) => b.pct - a.pct)
    : [];

  return (
    <section
      aria-label="Artifact Robustness Stress-Test Lab"
      className="glass-panel glass-card-hover rounded-2xl p-5"
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <FlaskConical className="h-4 w-4 text-[#0D9488]" aria-hidden="true" />
          <h2 className="text-base font-bold text-slate-900">
            Artifact Robustness Stress-Test Lab
          </h2>
        </div>
        <span className="rounded-md border border-slate-200 bg-slate-50 px-2.5 py-0.5 font-mono-telemetry text-[11px] font-medium text-slate-700">
          LIVE RE-INFERENCE • {scan.scan_id}
        </span>
      </div>
      <p className="mt-1 text-xs leading-relaxed text-slate-600">
        Inject controlled Gaussian sensor noise, scanner optical blur, and directional patient
        motion onto the stored raw scan to evaluate Hybrid + GWO prediction stability.
      </p>

      {/* Clinical Scanner Presets */}
      <div className="mt-4">
        <span className="block text-xs font-semibold text-slate-800">
          Clinical Scanner Presets
        </span>
        <div className="mt-2 flex flex-wrap gap-2">
          {SCANNER_PRESETS.map((preset) => {
            const isSelected =
              Math.abs(noiseLevel - preset.noise) < 0.001 &&
              Math.abs(blurLevel - preset.blur) < 0.001 &&
              Math.abs(motionLevel - preset.motion) < 0.001;
            return (
              <button
                key={preset.id}
                type="button"
                onClick={() => applyPreset(preset)}
                aria-pressed={isSelected}
                className={`min-h-[44px] cursor-pointer rounded-xl border px-3 py-2 text-xs font-semibold transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] ${
                  isSelected
                    ? "border-[#0D9488] bg-teal-50 text-teal-950 shadow-2xs"
                    : "border-slate-200 bg-[#F8FAFC] text-slate-700 hover:border-slate-300 hover:bg-white"
                }`}
              >
                {preset.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* Three Controlled Artifact Sliders */}
      <div className="mt-5 grid grid-cols-1 gap-4 rounded-xl border border-slate-200 bg-[#F8FAFC] p-4 md:grid-cols-3">
        <div>
          <div className="flex items-center justify-between text-xs">
            <label htmlFor="stress-noise-slider" className="font-semibold text-slate-800">
              Gaussian Sensor Noise
            </label>
            <span className="rounded bg-white px-2 py-0.5 font-mono-telemetry font-semibold text-slate-900 border border-slate-200">
              {Math.round(noiseLevel * 100)}%
            </span>
          </div>
          <div className="mt-1 flex min-h-[44px] items-center">
            <input
              id="stress-noise-slider"
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={noiseLevel}
              onChange={(e) => setNoiseLevel(Number(e.target.value))}
              className="nx-range w-full"
            />
          </div>
        </div>

        <div>
          <div className="flex items-center justify-between text-xs">
            <label htmlFor="stress-blur-slider" className="font-semibold text-slate-800">
              Scanner Optical Blur
            </label>
            <span className="rounded bg-white px-2 py-0.5 font-mono-telemetry font-semibold text-slate-900 border border-slate-200">
              {Math.round(blurLevel * 100)}%
            </span>
          </div>
          <div className="mt-1 flex min-h-[44px] items-center">
            <input
              id="stress-blur-slider"
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={blurLevel}
              onChange={(e) => setBlurLevel(Number(e.target.value))}
              className="nx-range w-full"
            />
          </div>
        </div>

        <div>
          <div className="flex items-center justify-between text-xs">
            <label htmlFor="stress-motion-slider" className="font-semibold text-slate-800">
              Patient Motion Artifact
            </label>
            <span className="rounded bg-white px-2 py-0.5 font-mono-telemetry font-semibold text-slate-900 border border-slate-200">
              {Math.round(motionLevel * 100)}%
            </span>
          </div>
          <div className="mt-1 flex min-h-[44px] items-center">
            <input
              id="stress-motion-slider"
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={motionLevel}
              onChange={(e) => setMotionLevel(Number(e.target.value))}
              className="nx-range w-full"
            />
          </div>
        </div>
      </div>

      {errorMessage && (
        <div
          role="alert"
          className="mt-4 flex items-center gap-2 rounded-xl border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-xs font-medium text-rose-900"
        >
          <AlertCircle className="h-4 w-4 shrink-0 text-rose-700" aria-hidden="true" />
          <span>{errorMessage}</span>
        </div>
      )}

      <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
        <span className="font-mono-telemetry text-xs text-slate-600">
          Params: noise={noiseLevel.toFixed(2)} • blur={blurLevel.toFixed(2)} • motion=
          {motionLevel.toFixed(2)}
        </span>
        <button
          type="button"
          onClick={handleRunStressTest}
          disabled={isRunning}
          className="inline-flex min-h-[44px] cursor-pointer items-center justify-center gap-2 rounded-lg bg-[#0F766E] px-5 py-2 text-sm font-semibold text-white transition-colors hover:bg-[#115E59] disabled:cursor-not-allowed disabled:opacity-60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] focus-visible:ring-offset-2"
        >
          {isRunning ? (
            <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
          ) : (
            <Activity className="h-4 w-4" aria-hidden="true" />
          )}
          <span>{isRunning ? "Running Stress Inference..." : "Run Artifact Stress-Test"}</span>
        </button>
      </div>

      {/* Clean vs. Degraded Comparison Stage */}
      {stressResult && (
        <motion.div
          initial={{ opacity: 0, y: 8 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.22, ease: "easeOut" }}
          className="mt-6 space-y-5 border-t border-slate-200 pt-5"
        >
          {/* Summary Stability Banner */}
          <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
            <div className="rounded-xl border border-slate-200 bg-[#F8FAFC] p-3.5">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-600">
                Clean Baseline
              </span>
              <div className="mt-1.5 flex items-center justify-between gap-2">
                <span
                  className={`rounded-md px-2 py-0.5 text-xs font-bold ${getTumorBadgeClass(
                    stressResult.clean_class
                  )}`}
                >
                  {stressResult.clean_class}
                </span>
                <span className="font-mono-telemetry text-lg font-bold text-slate-900">
                  {stressResult.clean_confidence.toFixed(2)}%
                </span>
              </div>
            </div>

            <div className="rounded-xl border border-slate-200 bg-[#F8FAFC] p-3.5">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-600">
                Degraded Prediction
              </span>
              <div className="mt-1.5 flex items-center justify-between gap-2">
                <span
                  className={`rounded-md px-2 py-0.5 text-xs font-bold ${getTumorBadgeClass(
                    stressResult.degraded_class
                  )}`}
                >
                  {stressResult.degraded_class}
                </span>
                <span className="font-mono-telemetry text-lg font-bold text-slate-900">
                  {stressResult.degraded_confidence.toFixed(2)}%
                </span>
              </div>
            </div>

            <div className={`rounded-xl border p-3.5 ${deltaTone}`}>
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11px] font-semibold uppercase tracking-wider">
                  Robustness Delta
                </span>
                {stressResult.prediction_flipped ? (
                  <span className="inline-flex items-center gap-1 text-[11px] font-bold">
                    <AlertTriangle className="h-3.5 w-3.5" aria-hidden="true" />
                    Class Shift Detected
                  </span>
                ) : (
                  <span className="inline-flex items-center gap-1 text-[11px] font-bold">
                    <ShieldCheck className="h-3.5 w-3.5" aria-hidden="true" />
                    Prediction Stable
                  </span>
                )}
              </div>
              <div className="mt-1.5 flex items-center justify-between">
                <span className="font-mono-telemetry text-lg font-bold">
                  {stressResult.confidence_delta > 0 ? "+" : ""}
                  {stressResult.confidence_delta.toFixed(2)}%
                </span>
                <span className="font-mono-telemetry text-xs">
                  {stressResult.inference_time_ms.toFixed(1)} ms
                </span>
              </div>
            </div>
          </div>

          {/* Side-by-Side Clean vs. Degraded Grad-CAM + Probabilities */}
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
            <div className="grid grid-cols-2 gap-3 lg:col-span-7">
              <div className="rounded-xl border border-slate-200 bg-slate-950 p-2">
                <div className="mb-1.5 flex items-center justify-between px-1 text-[11px] text-slate-200">
                  <span className="font-semibold">Clean Grad-CAM</span>
                  <CheckCircle2 className="h-3.5 w-3.5 text-[#2DD4BF]" aria-hidden="true" />
                </div>
                <img
                  src={cleanGradcamUrl}
                  alt="Clean baseline Grad-CAM"
                  className="aspect-square w-full rounded-lg object-contain"
                />
              </div>

              <div className="rounded-xl border border-slate-200 bg-slate-950 p-2">
                <div className="mb-1.5 flex items-center justify-between px-1 text-[11px] text-[#2DD4BF]">
                  <span className="font-semibold">Degraded Grad-CAM</span>
                  {stressResult.gradcam_metrics && (
                    <span className="font-mono-telemetry">
                      Peak {stressResult.gradcam_metrics.peak_activation.toFixed(2)}
                    </span>
                  )}
                </div>
                <img
                  src={stressResult.degraded_gradcam_data_url}
                  alt="Artifact-degraded Grad-CAM"
                  className="aspect-square w-full rounded-lg object-contain"
                />
              </div>
            </div>

            <div className="rounded-xl border border-slate-200 bg-[#F8FAFC] p-4 lg:col-span-5">
              <h3 className="text-xs font-bold uppercase tracking-wider text-slate-700">
                Degraded Class Probabilities
              </h3>
              <div className="mt-3 space-y-2.5">
                {sortedDegradedProbs.map(({ className, pct }) => (
                  <div key={className}>
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-semibold text-slate-800">{className}</span>
                      <span className="font-mono-telemetry font-semibold text-slate-900">
                        {pct.toFixed(2)}%
                      </span>
                    </div>
                    <div className="mt-1 h-2 w-full overflow-hidden rounded-full bg-slate-200">
                      <div
                        style={{ width: `${Math.min(Math.max(pct, 0), 100)}%` }}
                        className={`h-full rounded-full ${getTumorBarColor(className)}`}
                      />
                    </div>
                  </div>
                ))}
              </div>

              {stressResult.gradcam_metrics && (
                <div className="mt-4 border-t border-slate-200 pt-3 text-xs text-slate-700">
                  <div className="flex items-center gap-1.5 font-semibold text-slate-900">
                    <MapPin className="h-3.5 w-3.5 text-[#0D9488]" aria-hidden="true" />
                    <span>{stressResult.gradcam_metrics.primary_quadrant}</span>
                  </div>
                  <p className="mt-1 font-mono-telemetry text-[11px] text-slate-600">
                    Hotspot coverage: {stressResult.gradcam_metrics.hotspot_coverage_pct.toFixed(2)}%
                  </p>
                </div>
              )}
            </div>
          </div>
        </motion.div>
      )}
    </section>
  );
}

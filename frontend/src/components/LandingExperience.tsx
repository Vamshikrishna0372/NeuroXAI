import { useEffect, useState } from "react";
import { motion, useReducedMotion } from "framer-motion";
import {
  Activity,
  ArrowRight,
  ArrowUp,
  CheckCircle2,
  Cpu,
  Eye,
  FileSpreadsheet,
  FileText,
  GitBranch,
  GitCompareArrows,
  Layers,
  Ruler,
  ScanLine,
  Sparkles,
} from "lucide-react";
import { apiClient, subscribeServerWakeState } from "../lib/api";
import type { BenchmarksData, HealthStatus } from "../types/api";
import { Brain3DLocalizationStage } from "./ui/Brain3DLocalizationStage";
import { SpatialTiltStage } from "./ui/SpatialTiltStage";
import { TiltCard } from "./ui/TiltCard";

interface LandingExperienceProps {
  onEnterAuth: (initialMode?: "login" | "register") => void;
}

const HERO_PRESETS = [
  {
    id: "glioma",
    label: "Glioma",
    quadrant: "Left Frontal / Anterior",
    coverage: 18.5,
  },
  {
    id: "meningioma",
    label: "Meningioma",
    quadrant: "Right Parieto-Occipital / Posterior",
    coverage: 16.2,
  },
  {
    id: "pituitary",
    label: "Pituitary",
    quadrant: "Central / Sellar Midline",
    coverage: 11.4,
  },
  {
    id: "notumor",
    label: "No-Tumor",
    quadrant: "Central / Sellar Midline",
    coverage: 3.0,
  },
] as const;

const SIX_STAGE_PIPELINE = [
  {
    step: "01",
    title: "224×224 CLAHE Normalization",
    detail:
      "Bilinear grayscale normalization, 5×5 Gaussian denoising (σ=1.0), and CLAHE contrast enhancement (2.0, 8×8) sharpen lesion boundaries.",
    tag: "PREPROCESS",
    icon: ScanLine,
  },
  {
    step: "02",
    title: "EfficientNet-B0 Local CNN",
    detail:
      "Extracts fine-grained local boundary texture, edema gradients, and contrast ring morphology via top_activation (7×7×1280) into 256-D embeddings.",
    tag: "BRANCH A",
    icon: Layers,
  },
  {
    step: "03",
    title: "Vision Transformer (ViT) Patch Attention",
    detail:
      "Splits slices into 196 non-overlapping 16×16 patches with learnable positional embeddings and 2 multi-head Transformer encoder blocks.",
    tag: "BRANCH B",
    icon: GitBranch,
  },
  {
    step: "04",
    title: "512-D SE Feature Fusion",
    detail:
      "Concatenates local CNN and global ViT vectors and re-weights channels via Squeeze-and-Excitation gating so lesion cues dominate noise.",
    tag: "FUSION",
    icon: Sparkles,
  },
  {
    step: "05",
    title: "Binary Grey Wolf Optimizer (BGWO)",
    detail:
      "Alpha/Beta/Delta swarm leadership compacts 512-D fused representations to prune redundant dimensions and boost artifact robustness.",
    tag: "OPTIMIZER",
    icon: Cpu,
  },
  {
    step: "06",
    title: "Grad-CAM & 4-Class Output",
    detail:
      "Computes calibrated probabilities across Glioma, Meningioma, Pituitary, and No Tumor alongside peak activation, coverage %, and lobe localization.",
    tag: "EXPLAINABILITY",
    icon: Eye,
  },
] as const;

const DIAGNOSTIC_CLASSES = [
  {
    name: "Glioma",
    badge: "border-rose-200 bg-rose-50 text-rose-900",
    detail: "Intra-axial parenchymal infiltration & irregular contrast-enhancing borders.",
  },
  {
    name: "Meningioma",
    badge: "border-amber-200 bg-amber-50 text-amber-900",
    detail: "Extra-axial dural-based mass with dural tail enhancement & cortical displacement.",
  },
  {
    name: "Pituitary",
    badge: "border-sky-200 bg-sky-50 text-sky-900",
    detail: "Sellar / parasellar midline lesion with suprasellar extension telemetry.",
  },
  {
    name: "No Tumor",
    badge: "border-emerald-200 bg-emerald-50 text-emerald-900",
    detail: "Preserved hemispheric symmetry and baseline ventricular architecture.",
  },
] as const;

const WORKSTATION_CAPABILITIES = [
  {
    title: "1.5T/3T DICOM & Image Ingestion",
    detail:
      "Upload single or multi-slice batch axial scans (.png, .jpg, .dcm 12/16-bit) with automatic MagneticFieldStrength tag extraction and /uploads persistence.",
    icon: FileSpreadsheet,
    accent: "text-[#0D9488]",
  },
  {
    title: "Grad-CAM + Lesion Caliper ROI",
    detail:
      "Inspect 2.5× optical loupe, Split-Curtain & Quad-View layers, and record drag-to-measure caliper ROIs (mm & px) persisted to MongoDB Atlas.",
    icon: Ruler,
    accent: "text-[#0284C7]",
  },
  {
    title: "Longitudinal Volumetric Delta",
    detail:
      "Compare baseline vs. follow-up studies side-by-side with synchronized crosshairs, class-shift alerts, and hotspot progression deltas.",
    icon: GitCompareArrows,
    accent: "text-[#0F766E]",
  },
  {
    title: "One-Click Clinical PDF & Audit Trail",
    detail:
      "Export single-page ReportLab A4 diagnostic reports, anonymized ZIP research bundles, and immutable MongoDB audit_logs governance.",
    icon: FileText,
    accent: "text-slate-800",
  },
] as const;

export function LandingExperience({ onEnterAuth }: LandingExperienceProps) {
  const shouldReduceMotion = useReducedMotion();
  const [presetIdx, setPresetIdx] = useState(0);
  const [wakeNotice, setWakeNotice] = useState<string | null>(null);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [benchmarks, setBenchmarks] = useState<BenchmarksData | null>(null);
  const [telemetryLoading, setTelemetryLoading] = useState<boolean>(true);

  useEffect(() => {
    let active = true;
    const unsub = subscribeServerWakeState((state) => {
      setWakeNotice(state.status === "waking" ? state.message : null);
    });

    // Defer public telemetry fetch slightly past initial paint so hero interaction starts < 100ms
    const timer = window.setTimeout(() => {
      Promise.allSettled([
        apiClient.getHealth(),
        apiClient.getBenchmarks({ skipAuth: true }),
      ])
        .then(([healthRes, benchRes]) => {
          if (!active) return;
          if (healthRes.status === "fulfilled") {
            setHealth(healthRes.value);
          }
          if (benchRes.status === "fulfilled") {
            setBenchmarks(benchRes.value);
          }
        })
        .finally(() => {
          if (active) setTelemetryLoading(false);
        });
    }, 120);

    return () => {
      active = false;
      window.clearTimeout(timer);
      unsub();
    };
  }, []);

  const activePreset = HERO_PRESETS[presetIdx];
  const isModelReady = Boolean(health?.model_ready ?? health?.model_loaded ?? benchmarks?.model_loaded);
  const selectedFeatures =
    benchmarks?.gwo_optimization?.selected_features ?? health?.selected_features ?? 0;
  const totalFeatures =
    benchmarks?.gwo_optimization?.total_features ?? health?.total_features ?? 512;
  const gwoAccPct =
    benchmarks?.benchmarks_available && benchmarks.hybrid_gwo
      ? `${(benchmarks.hybrid_gwo.test_accuracy * 100).toFixed(2)}%`
      : null;
  const gwoAucPct =
    benchmarks?.benchmarks_available && benchmarks.hybrid_gwo
      ? `${(benchmarks.hybrid_gwo.macro_roc_auc * 100).toFixed(2)}%`
      : null;
  const gwoReductionPct =
    benchmarks?.benchmarks_available && benchmarks.gwo_optimization
      ? `${benchmarks.gwo_optimization.reduction_percent.toFixed(1)}% reduction`
      : null;

  return (
    <div className="relative min-h-screen overflow-y-auto overflow-x-hidden text-slate-900">
      {/* Ambient frosted-glass radial clinical glows */}
      <div
        aria-hidden="true"
        className="animate-float-slow pointer-events-none fixed -top-24 -left-24 h-80 w-80 rounded-full bg-[#0D9488]/10 blur-3xl"
      />
      <div
        aria-hidden="true"
        className="animate-pulse-glow pointer-events-none fixed -right-24 bottom-8 h-96 w-96 rounded-full bg-[#0284C7]/10 blur-3xl"
      />

      {/* Sticky Frosted-Glass Clinical Header */}
      <header className="sticky top-0 z-30 border-b border-slate-200/80 bg-white/85 backdrop-blur-xl">
        <div className="mx-auto flex h-16 max-w-7xl items-center justify-between gap-3 px-3 sm:px-6 lg:px-8">
          {/* Left: Clinical Brand Mark + Standardized Title Badge */}
          <div className="flex min-w-0 items-center gap-2.5">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-slate-900 text-white shadow-2xs">
              <Activity className="h-5 w-5 text-[#2DD4BF]" aria-hidden="true" />
            </div>
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <span className="text-base font-bold tracking-tight text-slate-900 sm:text-lg">
                  NeuroXAI
                </span>
                <span className="hidden truncate rounded-md border border-teal-200 bg-teal-50 px-2 py-0.5 font-mono-telemetry text-[11px] font-semibold text-teal-900 sm:inline-block">
                  Precision Brain MRI Tumor Classification
                </span>
              </div>
            </div>
          </div>

          {/* Center: Smooth Anchor Navigation Links (>= 44px) */}
          <nav
            aria-label="Landing Sections"
            className="hidden items-center gap-1 lg:flex"
          >
            {[
              { href: "#pipeline", label: "Pipeline" },
              { href: "#architecture", label: "Architecture" },
              { href: "#workstation", label: "Workstation" },
              { href: "#validation", label: "Validation" },
            ].map((item) => (
              <a
                key={item.href}
                href={item.href}
                className="inline-flex min-h-[44px] items-center rounded-lg px-3 text-xs font-semibold text-slate-700 transition-colors hover:bg-slate-100/80 hover:text-slate-950 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7]"
              >
                {item.label}
              </a>
            ))}
          </nav>

          {/* Right: Dedicated Auth Portal Entry Actions (>= 44px) */}
          <div className="flex shrink-0 items-center gap-2">
            <motion.button
              type="button"
              whileTap={shouldReduceMotion ? undefined : { scale: 0.985 }}
              onClick={() => onEnterAuth("login")}
              aria-label="Sign In"
              className="inline-flex min-h-[44px] min-w-[44px] cursor-pointer items-center justify-center rounded-xl border border-slate-300/90 bg-white/95 px-3.5 text-xs font-semibold tracking-tight text-slate-800 shadow-2xs transition-all hover:border-[#0F4C5C]/50 hover:bg-slate-50 hover:text-slate-950 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] sm:text-sm"
            >
              Sign In
            </motion.button>
            <motion.button
              type="button"
              whileTap={shouldReduceMotion ? undefined : { scale: 0.985 }}
              onClick={() => onEnterAuth("login")}
              aria-label="Launch Workbench"
              className="group inline-flex min-h-[44px] cursor-pointer items-center justify-center gap-1.5 rounded-xl bg-gradient-to-r from-[#0F4C5C] via-[#135D66] to-[#0D5C63] px-3.5 text-xs font-semibold tracking-tight text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.22),0_8px_20px_-6px_rgba(15,76,92,0.5)] transition-all duration-200 hover:from-[#0B3B48] hover:to-[#0F4C5C] hover:shadow-[inset_0_1px_0_rgba(255,255,255,0.28),0_12px_24px_-6px_rgba(15,76,92,0.6)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] sm:px-4 sm:text-sm"
            >
              <span>
                Launch<span className="hidden sm:inline"> Workbench</span>
              </span>
              <ArrowRight
                className="h-4 w-4 transition-transform duration-200 group-hover:translate-x-[3px]"
                aria-hidden="true"
              />
            </motion.button>
          </div>
        </div>
      </header>

      {/* Main Smooth-Scrolling Multi-Section Clinical Showcase */}
      <main className="relative z-10 mx-auto max-w-7xl space-y-14 px-4 pt-8 pb-14 sm:px-6 lg:space-y-20 lg:px-8 lg:pt-12 lg:pb-20">
        {wakeNotice && (
          <div
            role="status"
            className="flex items-center gap-2 rounded-xl border border-sky-200 bg-sky-50/90 px-4 py-2.5 text-xs font-medium text-sky-950"
          >
            <span className="h-2 w-2 animate-pulse rounded-full bg-[#0284C7]" aria-hidden="true" />
            <span>{wakeNotice}</span>
          </div>
        )}

        {/* Executive Hero Stage */}
        <section
          aria-label="NeuroXAI Clinical Platform Overview"
          className="grid grid-cols-1 items-center gap-8 lg:grid-cols-12 lg:gap-10"
        >
          <motion.div
            initial={shouldReduceMotion ? false : { opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.25, ease: "easeOut" }}
            className="space-y-5 lg:col-span-6"
          >
            {/* Live Health Status Pill */}
            <div className="inline-flex items-center gap-2 rounded-md border border-teal-200 bg-teal-50/90 px-3 py-1 font-mono-telemetry text-[11px] font-bold text-[#0F766E]">
              <span
                className={`h-1.5 w-1.5 rounded-full ${telemetryLoading
                  ? "animate-pulse bg-slate-400"
                  : isModelReady
                    ? "bg-[#0D9488]"
                    : "bg-amber-500"
                  }`}
                aria-hidden="true"
              />
              {telemetryLoading
                ? "SYNCING CLINICAL ENGINE STATUS..."
                : isModelReady
                  ? "MODEL READY • HYBRID CNN + VIT + BGWO"
                  : "MODEL ARTIFACTS PENDING TRAINING"}
            </div>

            <h1 className="text-3xl font-bold tracking-tight text-slate-900 sm:text-4xl lg:text-[42px] lg:leading-[1.12]">
              Precision Brain MRI Tumor Classification
            </h1>

            <p className="max-w-xl text-sm leading-relaxed text-slate-600 sm:text-base">
              Institutional clinical decision-support combining dual-branch{" "}
              <strong className="font-semibold text-slate-800">EfficientNet-B0 + ViT</strong>,
              Binary Grey Wolf feature selection, quantitative{" "}
              <strong className="font-semibold text-slate-800">Grad-CAM</strong> heatmaps,
              and ReportLab PDF clinical reporting for{" "}
              <span className="font-semibold text-slate-800">
                Glioma, Meningioma, Pituitary, and No Tumor
              </span>{" "}
              studies.
            </p>

            {/* Primary Call-To-Actions (>= 48px) */}
            <div className="flex flex-wrap items-center gap-3 pt-1">
              <motion.button
                type="button"
                whileTap={shouldReduceMotion ? undefined : { scale: 0.985 }}
                onClick={() => onEnterAuth("login")}
                className="group inline-flex min-h-[48px] cursor-pointer items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-[#0F4C5C] via-[#135D66] to-[#0D5C63] px-5 text-sm font-semibold tracking-tight text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.22),0_10px_24px_-8px_rgba(15,76,92,0.55)] transition-all duration-200 hover:from-[#0B3B48] hover:to-[#0F4C5C] hover:shadow-[inset_0_1px_0_rgba(255,255,255,0.28),0_14px_28px_-8px_rgba(15,76,92,0.65)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7]"
              >
                <span>Enter Clinical Workstation</span>
                <ArrowRight
                  className="h-4 w-4 text-[#2DD4BF] transition-transform duration-200 group-hover:translate-x-[3px]"
                  aria-hidden="true"
                />
              </motion.button>

              <a
                href="#pipeline"
                className="inline-flex min-h-[48px] items-center justify-center gap-2 rounded-xl border border-slate-300/90 bg-white/95 px-5 text-sm font-semibold tracking-tight text-slate-800 shadow-2xs transition-colors hover:border-[#0F4C5C]/50 hover:bg-white focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7]"
              >
                <Layers className="h-4 w-4 text-[#0F4C5C]" aria-hidden="true" />
                <span>Explore 6-Stage Pipeline</span>
              </a>
            </div>
          </motion.div>

          {/* Interactive 3D Multi-Slice Preview Card */}
          <motion.div
            aria-label="Interactive 3D Brain Localization Preview"
            initial={shouldReduceMotion ? false : { opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.28, ease: "easeOut", delay: 0.05 }}
            className="lg:col-span-6"
          >
            <SpatialTiltStage maxTiltDeg={3} className="rounded-2xl">
              <div className="glass-panel rounded-2xl p-4 sm:p-5">
                <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <span className="font-mono-telemetry text-[11px] font-bold uppercase text-[#0F766E]">
                      Interactive Cortical &amp; Multi-Slice Preview
                    </span>
                    <div className="text-xs text-slate-600">
                      Drag to orbit cortical mesh • Scrub axial/coronal planes
                    </div>
                  </div>
                  <span className="rounded-md border border-teal-200 bg-teal-50 px-2.5 py-0.5 font-mono-telemetry text-[11px] font-semibold text-[#0F766E] tabular-nums">
                    {activePreset.label} • {activePreset.coverage}% COV
                  </span>
                </div>

                {/* Preset Toggle Pills (>= 44px) */}
                <div
                  role="group"
                  aria-label="Landing 3D Lesion Focus Presets"
                  className="mb-3 grid grid-cols-2 gap-1.5 sm:grid-cols-4"
                >
                  {HERO_PRESETS.map((preset, idx) => {
                    const active = idx === presetIdx;
                    return (
                      <button
                        key={preset.id}
                        type="button"
                        onClick={() => setPresetIdx(idx)}
                        aria-pressed={active}
                        className={`min-h-[44px] cursor-pointer rounded-xl border px-2.5 text-xs font-semibold transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] ${active
                          ? "border-[#0D9488] bg-slate-900 text-white shadow-2xs"
                          : "border-slate-200 bg-white/90 text-slate-700 hover:bg-white"
                          }`}
                      >
                        {preset.label}
                      </button>
                    );
                  })}
                </div>

                <Brain3DLocalizationStage
                  mode="ambient"
                  heightPx={270}
                  primaryQuadrant={activePreset.quadrant}
                  predictedClass={activePreset.label}
                  hotspotCoveragePct={activePreset.coverage}
                />

                <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-slate-200/75 pt-3 text-[11px] text-slate-600">
                  <span className="font-mono-telemetry font-medium text-slate-700">
                    MONGODB ATLAS • GOOGLE OAUTH 2.0 • 2-ROLE RBAC
                  </span>
                  <span className="font-mono-telemetry text-[#0F766E]">
                    {activePreset.quadrant}
                  </span>
                </div>
              </div>
            </SpatialTiltStage>
          </motion.div>
        </section>

        {/* Section 1: 6-Stage Hybrid AI & Binary GWO Pipeline */}
        <section id="pipeline" aria-label="6-Stage Hybrid AI and BGWO Pipeline" className="scroll-mt-20 space-y-6">
          <div className="max-w-2xl">
            <span className="font-mono-telemetry text-xs font-bold uppercase tracking-wider text-[#0F766E]">
              Section 01 • Computational Pipeline
            </span>
            <h2 className="mt-1 text-2xl font-bold tracking-tight text-slate-900 sm:text-3xl">
              6-Stage Hybrid Deep Learning &amp; Binary GWO Architecture
            </h2>
            <p className="mt-2 text-sm leading-relaxed text-slate-600">
              Every uploaded MRI slice passes identically through OpenCV normalization, parallel
              local-spatial CNN and global patch attention branches, Squeeze-and-Excitation gating,
              and Binary Grey Wolf feature compaction.
            </p>
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {SIX_STAGE_PIPELINE.map((stage) => {
              const Icon = stage.icon;
              return (
                <TiltCard key={stage.step} maxTiltDeg={3} className="rounded-2xl">
                  <article className="glass-panel glass-card-hover flex h-full flex-col justify-between rounded-2xl p-5">
                    <div>
                      <div className="flex items-center justify-between gap-2">
                        <span className="inline-flex items-center gap-2 font-mono-telemetry text-xs font-bold text-[#0F766E]">
                          <span className="flex h-7 w-7 items-center justify-center rounded-lg bg-[#0F766E] text-white">
                            {stage.step}
                          </span>
                          <span>{stage.tag}</span>
                        </span>
                        <Icon className="h-4 w-4 text-[#0284C7]" aria-hidden="true" />
                      </div>
                      <h3 className="mt-3 text-sm font-bold text-slate-900">
                        {stage.title}
                      </h3>
                      <p className="mt-1.5 text-xs leading-relaxed text-slate-600">
                        {stage.detail}
                      </p>
                    </div>
                  </article>
                </TiltCard>
              );
            })}
          </div>
        </section>

        {/* Section 2: Live Evaluation Telemetry & 4-Class Diagnostic Scope */}
        <section id="architecture" aria-label="Live Evaluation Telemetry and Diagnostic Scope" className="scroll-mt-20 space-y-6">
          <div className="flex flex-wrap items-end justify-between gap-3">
            <div className="max-w-2xl">
              <span className="font-mono-telemetry text-xs font-bold uppercase tracking-wider text-[#0284C7]">
                Section 02 • Live Evaluation Telemetry
              </span>
              <h2 className="mt-1 text-2xl font-bold tracking-tight text-slate-900 sm:text-3xl">
                Real Artifact Benchmarks &amp; 4-Class Clinical Scope
              </h2>
              <p className="mt-2 text-sm leading-relaxed text-slate-600">
                Metrics below stream directly from <code className="font-mono-telemetry">GET /api/benchmarks</code>{" "}
                with zero synthetic placeholders.
              </p>
            </div>
            <span className="rounded-md border border-slate-200 bg-white/90 px-3 py-1 font-mono-telemetry text-xs font-semibold text-slate-700">
              {telemetryLoading
                ? "LOADING TELEMETRY..."
                : benchmarks?.benchmarks_available
                  ? "LIVE EXPORTED ARTIFACTS"
                  : "AWAITING TRAINING EXPORT"}
            </span>
          </div>

          {/* 3 Live Metric Cards */}
          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            <TiltCard maxTiltDeg={3} className="rounded-2xl">
              <div className="glass-panel glass-card-hover h-full rounded-2xl p-5">
                <div className="text-xs font-semibold text-slate-600">HYBRID + GWO ACCURACY</div>
                {telemetryLoading ? (
                  <div className="mt-3 h-8 w-28 animate-pulse rounded-lg bg-slate-200" />
                ) : (
                  <div className="mt-2 font-mono-telemetry text-3xl font-bold text-slate-900 tabular-nums">
                    {gwoAccPct ?? "Pending"}
                  </div>
                )}
                <p className="mt-1 text-xs text-slate-600">
                  Evaluated on held-out Brain MRI test split
                </p>
              </div>
            </TiltCard>

            <TiltCard maxTiltDeg={3} className="rounded-2xl">
              <div className="glass-panel glass-card-hover h-full rounded-2xl p-5">
                <div className="text-xs font-semibold text-slate-600">MACRO ROC-AUC</div>
                {telemetryLoading ? (
                  <div className="mt-3 h-8 w-28 animate-pulse rounded-lg bg-slate-200" />
                ) : (
                  <div className="mt-2 font-mono-telemetry text-3xl font-bold text-[#0F766E] tabular-nums">
                    {gwoAucPct ?? "Pending"}
                  </div>
                )}
                <p className="mt-1 text-xs text-slate-600">
                  One-vs-Rest class discrimination fidelity
                </p>
              </div>
            </TiltCard>

            <TiltCard maxTiltDeg={3} className="rounded-2xl">
              <div className="glass-panel glass-card-hover h-full rounded-2xl p-5">
                <div className="text-xs font-semibold text-slate-600">BGWO FEATURE COMPACTION</div>
                {telemetryLoading ? (
                  <div className="mt-3 h-8 w-36 animate-pulse rounded-lg bg-slate-200" />
                ) : (
                  <div className="mt-2 font-mono-telemetry text-3xl font-bold text-slate-900 tabular-nums">
                    {selectedFeatures > 0 ? `${totalFeatures} → ${selectedFeatures}` : "Pending"}
                  </div>
                )}
                <p className="mt-1 text-xs text-slate-600">
                  {gwoReductionPct ?? "Compact subset from SE fusion features"}
                </p>
              </div>
            </TiltCard>
          </div>

          {/* 4 Diagnostic Classes */}
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
            {DIAGNOSTIC_CLASSES.map((cls) => (
              <div
                key={cls.name}
                className="glass-panel rounded-2xl p-4"
              >
                <span
                  className={`inline-block rounded-md border px-2.5 py-0.5 font-mono-telemetry text-xs font-bold ${cls.badge}`}
                >
                  {cls.name}
                </span>
                <p className="mt-2.5 text-xs leading-relaxed text-slate-600">
                  {cls.detail}
                </p>
              </div>
            ))}
          </div>
        </section>

        {/* Section 3: Radiologist Workstation Capabilities & Clinical Validation */}
        <section id="workstation" aria-label="Radiologist Workstation Capabilities" className="scroll-mt-20 space-y-6">
          <div className="max-w-2xl">
            <span className="font-mono-telemetry text-xs font-bold uppercase tracking-wider text-[#0F766E]">
              Section 03 • Clinical Workstation
            </span>
            <h2 className="mt-1 text-2xl font-bold tracking-tight text-slate-900 sm:text-3xl">
              Built for Multi-Slice Radiology Review &amp; Longitudinal Tracking
            </h2>
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {WORKSTATION_CAPABILITIES.map((cap) => {
              const Icon = cap.icon;
              return (
                <TiltCard key={cap.title} maxTiltDeg={3} className="rounded-2xl">
                  <article className="glass-panel glass-card-hover h-full rounded-2xl p-5">
                    <Icon className={`h-5 w-5 ${cap.accent}`} aria-hidden="true" />
                    <h3 className="mt-3 text-sm font-bold text-slate-900">
                      {cap.title}
                    </h3>
                    <p className="mt-1.5 text-xs leading-relaxed text-slate-600">
                      {cap.detail}
                    </p>
                  </article>
                </TiltCard>
              );
            })}
          </div>

          {/* Validation & Bottom Conversion Banner */}
          <div
            id="validation"
            className="glass-panel scroll-mt-20 rounded-2xl border-teal-200/80 bg-gradient-to-br from-white/95 via-teal-50/50 to-sky-50/40 p-6 sm:p-8"
          >
            <div className="flex flex-col items-start justify-between gap-6 lg:flex-row lg:items-center">
              <div className="max-w-2xl space-y-2">
                <div className="inline-flex items-center gap-1.5 font-mono-telemetry text-xs font-bold text-[#0F766E]">
                  <CheckCircle2 className="h-4 w-4" aria-hidden="true" />
                  <span>VERIFIED PERSISTENCE • ATLAS + LOCAL /UPLOADS + REPORTLAB PDF</span>
                </div>
                <h2 className="text-xl font-bold tracking-tight text-slate-900 sm:text-2xl">
                  Ready to Analyze Brain MRI Scans?
                </h2>
                <p className="text-xs leading-relaxed text-slate-600 sm:text-sm">
                  Sign in with hospital credentials or Google Workspace OAuth 2.0 to launch the
                  full workstation with strict Doctor vs. Admin governance.
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-3">
                <motion.button
                  type="button"
                  whileTap={shouldReduceMotion ? undefined : { scale: 0.985 }}
                  onClick={() => onEnterAuth("login")}
                  className="group inline-flex min-h-[48px] cursor-pointer items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-[#0F4C5C] via-[#135D66] to-[#0D5C63] px-5 text-sm font-semibold tracking-tight text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.22),0_10px_24px_-8px_rgba(15,76,92,0.55)] transition-all duration-200 hover:from-[#0B3B48] hover:to-[#0F4C5C] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7]"
                >
                  <span>Sign In to NeuroXAI</span>
                  <ArrowRight
                    className="h-4 w-4 text-[#2DD4BF] transition-transform duration-200 group-hover:translate-x-[3px]"
                    aria-hidden="true"
                  />
                </motion.button>

                <button
                  type="button"
                  onClick={() => onEnterAuth("register")}
                  className="inline-flex min-h-[48px] cursor-pointer items-center justify-center rounded-xl border border-slate-300 bg-white px-4 text-sm font-semibold text-slate-800 transition-colors hover:bg-slate-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7]"
                >
                  Doctor Registration
                </button>
              </div>
            </div>
          </div>
        </section>
      </main>

      {/* Minimal Clinical Footer */}
      <footer className="relative z-10 border-t border-slate-200/80 bg-white/75 backdrop-blur-md">
        <div className="mx-auto flex max-w-7xl flex-col items-start justify-between gap-4 px-4 py-6 text-xs text-slate-600 sm:flex-row sm:items-center sm:px-6 lg:px-8">
          <div className="space-y-1">
            <div className="font-semibold text-slate-900">
              NeuroXAI — Precision Brain MRI Tumor Classification
            </div>
            <p className="text-[11px] text-slate-600">
              Clinical decision-support platform intended for licensed neuroradiology research and triage review.
            </p>
          </div>
          <a
            href="#top"
            className="inline-flex min-h-[44px] items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3.5 font-semibold text-slate-700 transition-colors hover:border-[#0D9488] hover:text-slate-950 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7]"
          >
            <ArrowUp className="h-3.5 w-3.5 text-[#0D9488]" aria-hidden="true" />
            <span>Back to Top</span>
          </a>
        </div>
      </footer>
    </div>
  );
}

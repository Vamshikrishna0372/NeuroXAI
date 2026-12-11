import { useEffect, useState } from "react";
import { motion, useReducedMotion } from "framer-motion";
import {
  Activity,
  ArrowRight,
  Brain,
  Cpu,
  FileSpreadsheet,
  Layers,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import { apiClient, subscribeServerWakeState } from "../lib/api";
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

const CLINICAL_PILLARS = [
  {
    title: "4-Class Hybrid CNN + GWO",
    detail: "EfficientNet-B0 + Vision Transformer fusion compacted dynamically via Grey Wolf Optimization.",
    icon: Cpu,
    accent: "text-[#0D9488]",
  },
  {
    title: "Grad-CAM + 3D Lobe Telemetry",
    detail: "Quantitative hotspot coverage, peak activation & interactive cortical beacon.",
    icon: Brain,
    accent: "text-[#0284C7]",
  },
  {
    title: "DICOM .dcm & Longitudinal Deltas",
    detail: "16-bit DICOM ingestion, lesion caliper ROIs & follow-up progression deltas.",
    icon: FileSpreadsheet,
    accent: "text-[#0F766E]",
  },
] as const;

export function LandingExperience({ onEnterAuth }: LandingExperienceProps) {
  const shouldReduceMotion = useReducedMotion();
  const [presetIdx, setPresetIdx] = useState(0);
  const [wakeNotice, setWakeNotice] = useState<string | null>(null);

  useEffect(() => {
    const unsub = subscribeServerWakeState((state) => {
      setWakeNotice(state.status === "waking" ? state.message : null);
    });
    // Defer remote Render cold-start ping slightly after first paint so initial UI renders < 100ms
    const timer = window.setTimeout(() => {
      apiClient.warmupServer();
    }, 150);
    return () => {
      window.clearTimeout(timer);
      unsub();
    };
  }, []);

  const activePreset = HERO_PRESETS[presetIdx];

  return (
    <div className="relative min-h-screen overflow-x-clip text-slate-900">
      {/* Ambient frosted-glass radial clinical glows */}
      <div
        aria-hidden="true"
        className="animate-float-slow pointer-events-none fixed -top-24 -left-24 h-80 w-80 rounded-full bg-[#0D9488]/10 blur-3xl"
      />
      <div
        aria-hidden="true"
        className="animate-pulse-glow pointer-events-none fixed -right-24 bottom-8 h-96 w-96 rounded-full bg-[#0284C7]/10 blur-3xl"
      />

      {/* Sticky Glassmorphic Top Navigation Bar (<= 64px) */}
      <header className="sticky top-0 z-40 h-16 border-b border-slate-200/80 bg-white/80 backdrop-blur-xl">
        <div className="mx-auto flex h-full max-w-7xl items-center justify-between gap-2 px-3 sm:px-6 lg:px-8">
          <div className="flex min-w-0 items-center gap-2.5">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-slate-900 text-white shadow-2xs">
              <Activity className="h-5 w-5 text-[#2DD4BF]" aria-hidden="true" />
            </div>
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <span className="text-base font-bold tracking-tight text-slate-900 sm:text-lg">
                  NeuroXAI
                </span>
                <span className="hidden rounded-md border border-teal-200 bg-teal-50 px-2 py-0.5 font-mono-telemetry text-[11px] font-semibold text-teal-900 sm:inline-block">
                  MRI-CDSS v2.6
                </span>
              </div>
            </div>
          </div>

          {/* Architecture Pills (Desktop) */}
          <div className="hidden items-center gap-2 lg:flex">
            <span className="inline-flex items-center gap-1.5 rounded-full border border-slate-200 bg-white/90 px-3 py-1 font-mono-telemetry text-[11px] font-semibold text-slate-700">
              <Layers className="h-3.5 w-3.5 text-[#0D9488]" aria-hidden="true" />
              4-Stage CLAHE
            </span>
            <span className="inline-flex items-center gap-1.5 rounded-full border border-slate-200 bg-white/90 px-3 py-1 font-mono-telemetry text-[11px] font-semibold text-slate-700">
              <Sparkles className="h-3.5 w-3.5 text-[#0284C7]" aria-hidden="true" />
              Hybrid CNN + ViT + GWO
            </span>
          </div>

          {/* Direct Header Auth Actions (>= 44px) */}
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
              aria-label="Launch Workstation"
              className="group inline-flex min-h-[44px] cursor-pointer items-center justify-center gap-1.5 rounded-xl bg-gradient-to-r from-[#0F4C5C] via-[#135D66] to-[#0D5C63] px-3.5 text-xs font-semibold tracking-tight text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.22),0_8px_20px_-6px_rgba(15,76,92,0.5)] transition-all duration-200 hover:from-[#0B3B48] hover:to-[#0F4C5C] hover:shadow-[inset_0_1px_0_rgba(255,255,255,0.28),0_12px_24px_-6px_rgba(15,76,92,0.6)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] sm:px-4 sm:text-sm"
            >
              <span>
                Launch<span className="hidden sm:inline"> Workstation</span>
              </span>
              <ArrowRight
                className="h-4 w-4 transition-transform duration-200 group-hover:translate-x-[3px]"
                aria-hidden="true"
              />
            </motion.button>
          </div>
        </div>
      </header>

      {/* Main Split Hero Experience */}
      <main className="relative z-10 mx-auto max-w-7xl px-4 py-6 sm:px-6 lg:px-8 lg:py-8">
        {wakeNotice && (
          <div
            role="status"
            className="mb-4 flex items-center gap-2 rounded-xl border border-sky-200 bg-sky-50/90 px-4 py-2.5 text-xs font-medium text-sky-950"
          >
            <span className="h-2 w-2 animate-pulse rounded-full bg-[#0284C7]" aria-hidden="true" />
            <span>{wakeNotice}</span>
          </div>
        )}

        <div className="grid grid-cols-1 items-center gap-6 lg:grid-cols-12 lg:gap-8">
          {/* Hero Narrative + Clinical Metrics + CTAs */}
          <motion.section
            aria-label="NeuroXAI Clinical Platform Overview"
            initial={shouldReduceMotion ? false : { opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.25, ease: "easeOut" }}
            className="space-y-5 lg:col-span-6"
          >
            <div className="inline-flex items-center gap-2 rounded-full border border-teal-200 bg-teal-50/90 px-3 py-1 font-mono-telemetry text-[11px] font-bold text-[#0F766E]">
              <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-[#0D9488]" aria-hidden="true" />
              EXPLAINABLE NEURORADIOLOGY WORKSTATION
            </div>

            <h1 className="text-3xl font-bold tracking-tight text-slate-900 sm:text-4xl lg:text-[40px] lg:leading-[1.12]">
              Precision Brain MRI Tumor Classification
            </h1>

            <p className="max-w-xl text-sm leading-relaxed text-slate-600 sm:text-base">
              Institutional clinical decision-support combining dual-branch{" "}
              <strong className="font-semibold text-slate-800">EfficientNet-B0 + ViT</strong>,
              Grey Wolf feature selection, quantitative{" "}
              <strong className="font-semibold text-slate-800">Grad-CAM</strong> spatial heatmaps,
              and ReportLab PDF clinical reporting for{" "}
              <span className="font-semibold text-slate-800">
                Glioma, Meningioma, Pituitary, and No-Tumor
              </span>{" "}
              studies.
            </p>

            {/* Primary Call-To-Actions (>= 44px) */}
            <div className="flex flex-wrap items-center gap-3 pt-1">
              <motion.button
                type="button"
                whileTap={shouldReduceMotion ? undefined : { scale: 0.985 }}
                onClick={() => onEnterAuth("login")}
                className="group inline-flex min-h-[48px] cursor-pointer items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-[#0F4C5C] via-[#135D66] to-[#0D5C63] px-5 text-sm font-semibold tracking-tight text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.22),0_10px_24px_-8px_rgba(15,76,92,0.55)] transition-all duration-200 hover:from-[#0B3B48] hover:to-[#0F4C5C] hover:shadow-[inset_0_1px_0_rgba(255,255,255,0.28),0_14px_28px_-8px_rgba(15,76,92,0.65)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7]"
              >
                <span>Open Clinical Sign In</span>
                <ArrowRight
                  className="h-4 w-4 text-[#2DD4BF] transition-transform duration-200 group-hover:translate-x-[3px]"
                  aria-hidden="true"
                />
              </motion.button>

              <motion.button
                type="button"
                whileTap={shouldReduceMotion ? undefined : { scale: 0.985 }}
                onClick={() => onEnterAuth("register")}
                className="inline-flex min-h-[48px] cursor-pointer items-center justify-center gap-2 rounded-xl border border-slate-300/90 bg-white/95 px-5 text-sm font-semibold tracking-tight text-slate-800 shadow-2xs transition-colors hover:border-[#0F4C5C]/50 hover:bg-white focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7]"
              >
                <ShieldCheck className="h-4 w-4 text-[#0F4C5C]" aria-hidden="true" />
                <span>Register Doctor Account</span>
              </motion.button>
            </div>

            {/* 3 Concise Clinical Pillars */}
            <div className="grid grid-cols-1 gap-3 pt-2 sm:grid-cols-3">
              {CLINICAL_PILLARS.map((pillar) => {
                const Icon = pillar.icon;
                return (
                  <TiltCard key={pillar.title} maxTiltDeg={3.5} className="rounded-2xl">
                    <div className="glass-panel glass-card-hover h-full rounded-2xl p-4">
                      <Icon className={`h-5 w-5 ${pillar.accent}`} aria-hidden="true" />
                      <h2 className="mt-2.5 text-xs font-bold text-slate-900">
                        {pillar.title}
                      </h2>
                      <p className="mt-1 text-[11px] leading-relaxed text-slate-600">
                        {pillar.detail}
                      </p>
                    </div>
                  </TiltCard>
                );
              })}
            </div>
          </motion.section>

          {/* Interactive 3D Volumetric Localization Preview Stage */}
          <motion.section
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
                      Interactive 3D Anatomical Preview
                    </span>
                    <div className="text-xs text-slate-600">
                      Drag to orbit cortical mesh • Scrub axial/coronal planes
                    </div>
                  </div>
                  <span className="rounded-full border border-teal-200 bg-teal-50 px-2.5 py-0.5 font-mono-telemetry text-[11px] font-semibold text-[#0F766E]">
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
                        className={`min-h-[44px] cursor-pointer rounded-xl border px-2.5 text-xs font-semibold transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] ${
                          active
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
                    ATLAS SYNC • GOOGLE OAUTH 2.0 • 2-ROLE RBAC
                  </span>
                  <span className="font-mono-telemetry text-[#0F766E]">
                    {activePreset.quadrant}
                  </span>
                </div>
              </div>
            </SpatialTiltStage>
          </motion.section>
        </div>
      </main>
    </div>
  );
}

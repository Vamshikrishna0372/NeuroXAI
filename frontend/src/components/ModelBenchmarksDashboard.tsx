import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  AlertCircle,
  BarChart3,
  Cpu,
  Database,
  Info,
  Loader2,
  ShieldCheck,
  Terminal,
} from "lucide-react";
import { ApiError, apiClient } from "../lib/api";
import type { BenchmarksData } from "../types/api";
import { ArchitectureNodeExplorer } from "./ui/ArchitectureNodeExplorer";
import { TiltCard } from "./ui/TiltCard";

const DISPLAY_CLASS_NAMES: Record<string, string> = {
  glioma: "Glioma",
  meningioma: "Meningioma",
  notumor: "No-Tumor",
  "no-tumor": "No-Tumor",
  pituitary: "Pituitary",
};

const COMPACT_CLASS_NAMES: Record<string, string> = {
  glioma: "Glioma",
  meningioma: "Mening.",
  notumor: "No Tumor",
  "no-tumor": "No Tumor",
  pituitary: "Pituitary",
};

function toDisplayClass(raw: string): string {
  return DISPLAY_CLASS_NAMES[raw.trim().toLowerCase()] ?? raw;
}

function toCompactClass(raw: string): string {
  return COMPACT_CLASS_NAMES[raw.trim().toLowerCase()] ?? raw;
}

export function ModelBenchmarksDashboard() {
  const [benchmarks, setBenchmarks] = useState<BenchmarksData | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [matrixBranch, setMatrixBranch] = useState<"hybrid_gwo" | "baseline_hybrid">(
    "hybrid_gwo"
  );

  useEffect(() => {
    let mounted = true;
    (async () => {
      setIsLoading(true);
      setErrorMessage(null);
      try {
        const res = await apiClient.getBenchmarks();
        if (!mounted) return;
        setBenchmarks(res);
      } catch (err) {
        if (!mounted) return;
        setErrorMessage(
          err instanceof ApiError
            ? err.detail
            : "Unable to load model benchmarks from backend."
        );
      } finally {
        if (mounted) setIsLoading(false);
      }
    })();
    return () => {
      mounted = false;
    };
  }, []);

  if (isLoading) {
    return (
      <div className="flex min-h-[340px] flex-col items-center justify-center rounded-2xl border border-slate-200 bg-white p-8 text-slate-600 shadow-xs">
        <Loader2 className="h-7 w-7 animate-spin text-[#0D9488]" aria-hidden="true" />
        <p className="mt-3 text-sm font-medium">
          Loading NeuroXAI model benchmarks &amp; GWO telemetry...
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

  const available = Boolean(benchmarks?.benchmarks_available);
  const trainTotal = benchmarks?.dataset_splits?.train?.total ?? 0;
  const trainPerClass = benchmarks?.dataset_splits?.train?.samples_per_class_target ?? 0;
  const valTotal = benchmarks?.dataset_splits?.val?.total ?? 0;
  const testTotal = benchmarks?.dataset_splits?.test?.total ?? 0;

  const learningCurveData = (benchmarks?.training_history?.epochs ?? []).map(
    (epoch, idx) => ({
      epoch: `E${epoch}`,
      trainAcc: Number(
        ((benchmarks?.training_history?.train_accuracy?.[idx] ?? 0) * 100).toFixed(2)
      ),
      valAcc: Number(
        ((benchmarks?.training_history?.val_accuracy?.[idx] ?? 0) * 100).toFixed(2)
      ),
      trainLoss: Number((benchmarks?.training_history?.train_loss?.[idx] ?? 0).toFixed(4)),
      valLoss: Number((benchmarks?.training_history?.val_loss?.[idx] ?? 0).toFixed(4)),
    })
  );

  const gwoCurveData = (benchmarks?.gwo_optimization?.convergence_history ?? []).map(
    (pt) => ({
      iter: `It ${pt.iteration}`,
      bestFitness: Number(pt.best_fitness.toFixed(4)),
      selectedFeatures: pt.selected_features,
      valAccPct: Number((pt.val_accuracy * 100).toFixed(2)),
    })
  );

  const classKeys = benchmarks?.class_names ?? [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary",
  ];

  const perClassData = classKeys.map((cls) => {
    const gwoCls = benchmarks?.hybrid_gwo?.per_class?.[cls];
    const baseCls = benchmarks?.baseline_hybrid?.per_class?.[cls];
    return {
      className: toDisplayClass(cls),
      gwoPrecision: Number(((gwoCls?.precision ?? 0) * 100).toFixed(2)),
      gwoRecall: Number(((gwoCls?.recall ?? 0) * 100).toFixed(2)),
      gwoF1: Number(((gwoCls?.f1_score ?? 0) * 100).toFixed(2)),
      baselineF1: Number(((baseCls?.f1_score ?? 0) * 100).toFixed(2)),
    };
  });

  const robustnessData = (benchmarks?.artifact_robustness ?? []).map((row) => ({
    condition: row.condition.replace(/\s*\([^)]*\)/, ""),
    baselineAcc: Number((row.baseline_accuracy * 100).toFixed(2)),
    gwoAcc: Number((row.gwo_accuracy * 100).toFixed(2)),
  }));

  const cleanRobustness = robustnessData.find((r) =>
    r.condition.toLowerCase().includes("clean")
  ) ?? robustnessData[0];

  const robustnessDegradation = robustnessData.map((row) => {
    const cleanBase = cleanRobustness?.baselineAcc ?? 0;
    const cleanGwo = cleanRobustness?.gwoAcc ?? 0;
    const baseRelDrop =
      cleanBase > 0 ? Math.max(((cleanBase - row.baselineAcc) / cleanBase) * 100, 0) : 0;
    const gwoRelDrop =
      cleanGwo > 0 ? Math.max(((cleanGwo - row.gwoAcc) / cleanGwo) * 100, 0) : 0;
    return {
      ...row,
      baseRelDrop,
      gwoRelDrop,
    };
  });

  const activeBranchMetrics =
    matrixBranch === "hybrid_gwo"
      ? benchmarks?.hybrid_gwo
      : benchmarks?.baseline_hybrid;
  const confusionMatrix = activeBranchMetrics?.confusion_matrix ?? [];
  const totalCmSamples = confusionMatrix
    .flat()
    .reduce((sum, val) => sum + (Number(val) || 0), 0);
  const perClassClinicalRows = classKeys.map((clsKey, idx) => {
    const clsMetrics = activeBranchMetrics?.per_class?.[clsKey];
    const row = confusionMatrix[idx] ?? [];
    const tp = Number(row[idx]) || 0;
    const fn = row.reduce((acc, v, cIdx) => (cIdx === idx ? acc : acc + (Number(v) || 0)), 0);
    const fp = confusionMatrix.reduce(
      (acc, cmRow, rIdx) => (rIdx === idx ? acc : acc + (Number(cmRow?.[idx]) || 0)),
      0
    );
    const tn = Math.max(totalCmSamples - tp - fn - fp, 0);
    const derivedSpecificity = tn + fp > 0 ? tn / (tn + fp) : 0;
    const specificity =
      typeof clsMetrics?.specificity === "number" ? clsMetrics.specificity : derivedSpecificity;
    return {
      key: clsKey,
      label: toDisplayClass(clsKey),
      compactLabel: toCompactClass(clsKey),
      precision: (clsMetrics?.precision ?? 0) * 100,
      recall: (clsMetrics?.recall ?? 0) * 100,
      specificity: specificity * 100,
      f1: (clsMetrics?.f1_score ?? 0) * 100,
      rocAuc: typeof clsMetrics?.roc_auc === "number" ? clsMetrics.roc_auc * 100 : null,
      support: clsMetrics?.support ?? tp + fn,
    };
  });
  const maxMatrixCell = Math.max(
    1,
    ...confusionMatrix.flat().map((v) => Number(v) || 0)
  );

  return (
    <div className="space-y-6">
      {/* Interactive Hybrid Architecture Inspector */}
      <section
        aria-label="Hybrid Architecture Overview"
        className="glass-panel glass-card-hover rounded-2xl p-5 sm:p-6"
      >
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <BarChart3 className="h-5 w-5 text-[#0D9488]" aria-hidden="true" />
            <div>
              <h1 className="text-lg font-bold text-slate-900">
                Model Benchmarks &amp; GWO Convergence Telemetry
              </h1>
              <p className="text-xs text-slate-600">
                Real evaluation metrics exported by offline training to{" "}
                <code className="font-mono-telemetry">backend/artifacts/benchmarks.json</code>.
              </p>
            </div>
          </div>

          <span
            className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 font-mono-telemetry text-[11px] font-semibold tracking-wide ${
              available
                ? "border-teal-200 bg-teal-50/90 text-teal-900"
                : "border-amber-200 bg-amber-50/90 text-amber-900"
            }`}
          >
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                available ? "bg-[#0D9488]" : "bg-amber-600"
              }`}
              aria-hidden="true"
            />
            {available ? "BENCHMARKS EXPORTED" : "TRAINING ARTIFACTS PENDING"}
          </span>
        </div>

        <ArchitectureNodeExplorer
          selectedFeatures={benchmarks?.gwo_optimization?.selected_features}
          totalFeatures={benchmarks?.gwo_optimization?.total_features}
          reductionPercent={benchmarks?.gwo_optimization?.reduction_percent}
        />
      </section>

      {!available ? (
        <section
          aria-label="Pending Training Export Status"
          className="rounded-2xl border border-amber-200 bg-amber-50/60 p-6 shadow-xs"
        >
          <div className="flex items-start gap-3">
            <Info className="mt-0.5 h-5 w-5 shrink-0 text-amber-800" aria-hidden="true" />
            <div className="space-y-2">
              <h2 className="text-base font-bold text-slate-900">
                Offline Training Benchmarks Not Yet Exported
              </h2>
              <p className="text-sm leading-relaxed text-slate-700">
                {benchmarks?.message ||
                  "Run the offline training pipeline against the Brain MRI dataset to populate real learning curves, GWO convergence logs, confusion matrices, and artifact robustness benchmarks."}
              </p>
              <div className="flex items-center gap-2 rounded-xl border border-slate-200 bg-slate-900 px-3.5 py-2.5 font-mono-telemetry text-xs text-slate-100">
                <Terminal className="h-4 w-4 shrink-0 text-[#2DD4BF]" aria-hidden="true" />
                <span className="overflow-x-auto whitespace-nowrap">
                  python training/train.py --dataset &quot;&lt;PATH_TO_BRAIN_MRI&gt;&quot;
                  --train-per-class 1300 --epochs 30 --batch-size 16 --gwo-iters 20
                  --gwo-wolves 12 --output-dir backend/artifacts
                </span>
              </div>
            </div>
          </div>
        </section>
      ) : (
        <>
          {/* Dataset Provenance & Headline KPI Cards */}
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <TiltCard maxTiltDeg={3.5} className="rounded-2xl">
              <div className="glass-panel glass-card-hover h-full rounded-2xl p-5">
                <div className="flex items-center justify-between text-xs font-semibold text-slate-600">
                  <span>BALANCED TRAIN SPLIT</span>
                  <Database className="h-4 w-4 text-[#0D9488]" aria-hidden="true" />
                </div>
                <div className="mt-2 font-mono-telemetry text-2xl font-bold text-slate-900">
                  {trainTotal.toLocaleString()}
                </div>
                <p className="mt-1 font-mono-telemetry text-xs text-slate-600">
                  {trainPerClass}/class • Val {valTotal} • Test {testTotal}
                </p>
              </div>
            </TiltCard>

            <TiltCard maxTiltDeg={3.5} className="rounded-2xl">
              <div className="glass-panel glass-card-hover h-full rounded-2xl p-5">
                <div className="flex items-center justify-between text-xs font-semibold text-slate-600">
                  <span>BASELINE HYBRID ACC</span>
                  <BarChart3 className="h-4 w-4 text-[#0284C7]" aria-hidden="true" />
                </div>
                <div className="mt-2 font-mono-telemetry text-2xl font-bold text-slate-900">
                  {((benchmarks?.baseline_hybrid?.test_accuracy ?? 0) * 100).toFixed(2)}%
                </div>
                <p className="mt-1 font-mono-telemetry text-xs text-slate-600">
                  Macro ROC-AUC:{" "}
                  {((benchmarks?.baseline_hybrid?.macro_roc_auc ?? 0) * 100).toFixed(2)}%
                </p>
              </div>
            </TiltCard>

            <TiltCard maxTiltDeg={3.5} className="rounded-2xl">
              <div className="glass-card-hover h-full rounded-2xl border border-teal-200/90 bg-teal-50/75 p-5 shadow-xs backdrop-blur-md">
                <div className="flex items-center justify-between text-xs font-semibold text-teal-900">
                  <span>HYBRID + GWO ACC</span>
                  <ShieldCheck className="h-4 w-4 text-[#0F766E]" aria-hidden="true" />
                </div>
                <div className="mt-2 font-mono-telemetry text-2xl font-bold text-slate-900">
                  {((benchmarks?.hybrid_gwo?.test_accuracy ?? 0) * 100).toFixed(2)}%
                </div>
                <p className="mt-1 font-mono-telemetry text-xs text-teal-900">
                  Macro ROC-AUC:{" "}
                  {((benchmarks?.hybrid_gwo?.macro_roc_auc ?? 0) * 100).toFixed(2)}%
                </p>
              </div>
            </TiltCard>

            <TiltCard maxTiltDeg={3.5} className="rounded-2xl">
              <div className="glass-panel glass-card-hover h-full rounded-2xl p-5">
                <div className="flex items-center justify-between text-xs font-semibold text-slate-600">
                  <span>GWO FEATURE COMPACTION</span>
                  <Cpu className="h-4 w-4 text-[#0D9488]" aria-hidden="true" />
                </div>
                <div className="mt-2 font-mono-telemetry text-2xl font-bold text-slate-900">
                  {benchmarks?.gwo_optimization?.total_features ?? 512} →{" "}
                  {benchmarks?.gwo_optimization?.selected_features ?? 0}
                </div>
                <p className="mt-1 font-mono-telemetry text-xs text-[#0F766E]">
                  {benchmarks?.gwo_optimization?.reduction_percent?.toFixed(1) ?? "0.0"}%
                  dimensionality reduction
                </p>
              </div>
            </TiltCard>
          </div>

          {/* Architecture Ablation & Backbone Comparison Cards */}
          {benchmarks?.model_comparison && benchmarks.model_comparison.length > 0 && (
            <section
              aria-label="Backbone and GWO Ablation Comparison"
              className="glass-panel rounded-2xl p-4 sm:p-5"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-sm font-bold text-slate-900">
                    Architecture Ablation &amp; GWO Comparison
                  </h2>
                  <p className="mt-0.5 text-xs text-slate-600">
                    Feature dimensionality reduction vs. held-out classification fidelity
                  </p>
                </div>
                <span className="rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 font-mono-telemetry text-[11px] font-semibold text-slate-700 tabular-nums">
                  {benchmarks.model_comparison.length} EVALUATED PIPELINES
                </span>
              </div>

              <div className="mt-3.5 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
                {benchmarks.model_comparison.map((item) => {
                  const isGwo = item.model.toLowerCase().includes("gwo");
                  return (
                    <div
                      key={item.model}
                      className={`rounded-xl border p-3.5 transition-colors ${
                        isGwo
                          ? "border-teal-200/90 bg-teal-50/60"
                          : "border-slate-200/90 bg-white/80"
                      }`}
                    >
                      <div className="flex items-start justify-between gap-2">
                        <span className="text-xs font-bold leading-snug text-slate-900">
                          {item.model}
                        </span>
                        <span
                          className={`shrink-0 rounded border px-1.5 py-0.5 font-mono-telemetry text-[10px] font-semibold tabular-nums ${
                            isGwo
                              ? "border-teal-300 bg-white text-teal-900"
                              : "border-slate-200 bg-slate-50 text-slate-700"
                          }`}
                        >
                          {item.feature_dim}-D
                        </span>
                      </div>
                      <dl className="mt-3 grid grid-cols-3 gap-2 border-t border-slate-200/70 pt-2.5 font-mono-telemetry text-[11px] tabular-nums">
                        <div>
                          <dt className="text-[10px] font-medium text-slate-500">ACC</dt>
                          <dd className="mt-0.5 font-bold text-slate-900">
                            {(item.test_accuracy * 100).toFixed(1)}%
                          </dd>
                        </div>
                        <div>
                          <dt className="text-[10px] font-medium text-slate-500">F1</dt>
                          <dd className="mt-0.5 font-bold text-slate-900">
                            {(item.macro_f1 * 100).toFixed(1)}%
                          </dd>
                        </div>
                        <div>
                          <dt className="text-[10px] font-medium text-slate-500">AUC</dt>
                          <dd className="mt-0.5 font-bold text-[#0F766E]">
                            {(item.macro_roc_auc * 100).toFixed(1)}%
                          </dd>
                        </div>
                      </dl>
                    </div>
                  );
                })}
              </div>
            </section>
          )}

          {/* Charts Row 1: Learning Curves + GWO Convergence */}
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
            <section
              aria-label="Training and Validation Learning Curves"
              className="glass-panel glass-card-hover rounded-2xl p-4 sm:p-5"
            >
              <h2 className="text-sm font-bold text-slate-900">
                Training &amp; Validation Accuracy Curves (%)
              </h2>
              <p className="mt-0.5 text-xs text-slate-600">
                Epoch progression across balanced training vs. validation scans
              </p>
              <div className="mt-4 h-[240px] w-full sm:h-[300px]">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={learningCurveData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                    <XAxis dataKey="epoch" tick={{ fontSize: 11, fill: "#475569" }} />
                    <YAxis
                      domain={[0, 100]}
                      tick={{ fontSize: 11, fill: "#475569" }}
                      unit="%"
                    />
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: "12px" }} />
                    <Line
                      type="monotone"
                      dataKey="trainAcc"
                      name="Train Accuracy (%)"
                      stroke="#0284C7"
                      strokeWidth={2.2}
                      dot={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="valAcc"
                      name="Val Accuracy (%)"
                      stroke="#0F766E"
                      strokeWidth={2.4}
                      dot={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </section>

            <section
              aria-label="Grey Wolf Optimization Convergence Curve"
              className="glass-panel glass-card-hover rounded-2xl p-5"
            >
              <h2 className="text-sm font-bold text-slate-900">
                Grey Wolf Optimization (GWO) Convergence
              </h2>
              <p className="mt-0.5 text-xs text-slate-600">
                Best swarm fitness minimization &amp; selected feature dimensionality across
                iterations
              </p>
              <div className="mt-4 h-[240px] w-full sm:h-[300px]">
                <ResponsiveContainer width="100%" height="100%">
                  <ComposedChart data={gwoCurveData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                    <XAxis dataKey="iter" tick={{ fontSize: 11, fill: "#475569" }} />
                    <YAxis
                      yAxisId="left"
                      tick={{ fontSize: 11, fill: "#475569" }}
                      label={{
                        value: "Fitness",
                        angle: -90,
                        position: "insideLeft",
                        fontSize: 11,
                        fill: "#475569",
                      }}
                    />
                    <YAxis
                      yAxisId="right"
                      orientation="right"
                      tick={{ fontSize: 11, fill: "#0F766E" }}
                    />
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: "12px" }} />
                    <Bar
                      yAxisId="right"
                      dataKey="selectedFeatures"
                      name="Selected Features"
                      fill="#CCFBF1"
                      stroke="#0D9488"
                      radius={[4, 4, 0, 0]}
                    />
                    <Line
                      yAxisId="left"
                      type="monotone"
                      dataKey="bestFitness"
                      name="Alpha Best Fitness"
                      stroke="#0F172A"
                      strokeWidth={2.4}
                      dot={{ r: 3 }}
                    />
                  </ComposedChart>
                </ResponsiveContainer>
              </div>
            </section>
          </div>

          {/* Charts Row 2: Per-Class Performance + Artifact Robustness */}
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
            <section
              aria-label="Per-Class Performance Metrics"
              className="glass-panel glass-card-hover rounded-2xl p-5"
            >
              <h2 className="text-sm font-bold text-slate-900">
                Hybrid + GWO Per-Class Precision, Recall &amp; F1 (%)
              </h2>
              <p className="mt-0.5 text-xs text-slate-600">
                Untouched Testing/ evaluation split across all 4 diagnostic classes
              </p>
              <div className="mt-4 h-[240px] w-full sm:h-[300px]">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={perClassData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                    <XAxis dataKey="className" tick={{ fontSize: 11, fill: "#475569" }} />
                    <YAxis domain={[0, 100]} tick={{ fontSize: 11, fill: "#475569" }} />
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: "12px" }} />
                    <Bar
                      dataKey="gwoPrecision"
                      name="Precision (%)"
                      fill="#0284C7"
                      radius={[4, 4, 0, 0]}
                    />
                    <Bar
                      dataKey="gwoRecall"
                      name="Recall (%)"
                      fill="#0D9488"
                      radius={[4, 4, 0, 0]}
                    />
                    <Bar
                      dataKey="gwoF1"
                      name="GWO F1 (%)"
                      fill="#0F172A"
                      radius={[4, 4, 0, 0]}
                    />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </section>

            <section
              aria-label="Controlled MRI Artifact Robustness"
              className="glass-panel glass-card-hover rounded-2xl p-5"
            >
              <h2 className="text-sm font-bold text-slate-900">
                Controlled MRI Artifact Robustness (%)
              </h2>
              <p className="mt-0.5 text-xs text-slate-600">
                Baseline Hybrid (512-D) vs. Hybrid + GWO accuracy under noise, blur &amp;
                motion perturbations
              </p>
              <div className="mt-4 h-[240px] w-full sm:h-[300px]">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={robustnessData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                    <XAxis dataKey="condition" tick={{ fontSize: 11, fill: "#475569" }} />
                    <YAxis domain={[0, 100]} tick={{ fontSize: 11, fill: "#475569" }} />
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: "12px" }} />
                    <Bar
                      dataKey="baselineAcc"
                      name="Baseline Hybrid (%)"
                      fill="#94A3B8"
                      radius={[4, 4, 0, 0]}
                    />
                    <Bar
                      dataKey="gwoAcc"
                      name="Hybrid + GWO (%)"
                      fill="#0F766E"
                      radius={[4, 4, 0, 0]}
                    />
                  </BarChart>
                </ResponsiveContainer>
              </div>

              {robustnessDegradation.length > 0 && (
                <div className="mt-4 grid grid-cols-2 gap-2 border-t border-slate-200/70 pt-3.5 sm:grid-cols-4">
                  {robustnessDegradation.map((item) => (
                    <div
                      key={item.condition}
                      className="rounded-xl border border-slate-200 bg-[#F8FAFC] p-2.5"
                    >
                      <div className="truncate text-[11px] font-bold text-slate-800">
                        {item.condition}
                      </div>
                      <div className="mt-1 font-mono-telemetry text-[11px] text-slate-600 tabular-nums">
                        GWO Acc:{" "}
                        <span className="font-bold text-[#0F766E]">
                          {item.gwoAcc.toFixed(1)}%
                        </span>
                      </div>
                      <div className="mt-0.5 font-mono-telemetry text-[10px] text-slate-500 tabular-nums">
                        {item.condition.toLowerCase().includes("clean")
                          ? "Baseline Reference"
                          : `Rel Drop: -${item.gwoRelDrop.toFixed(1)}% (vs -${item.baseRelDrop.toFixed(1)}%)`}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </section>
          </div>

          {/* 4x4 Confusion Matrix + Per-Class Specificity & ROC-AUC */}
          <section
            aria-label="4x4 Confusion Matrix"
            className="glass-panel glass-card-hover rounded-2xl p-5 sm:p-6"
          >
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-sm font-bold text-slate-900">
                  4×4 Test Split Confusion Matrix
                </h2>
                <p className="mt-0.5 text-xs text-slate-600">
                  Rows represent ground-truth labels; columns represent predicted classes
                </p>
              </div>

              <div className="flex gap-1.5 rounded-xl border border-slate-200 bg-slate-100 p-1">
                {(
                  [
                    { id: "hybrid_gwo", label: "Hybrid + GWO" },
                    { id: "baseline_hybrid", label: "Baseline Hybrid" },
                  ] as const
                ).map((tab) => (
                  <button
                    key={tab.id}
                    type="button"
                    onClick={() => setMatrixBranch(tab.id)}
                    aria-pressed={matrixBranch === tab.id}
                    className={`min-h-[44px] cursor-pointer rounded-lg px-3.5 text-xs font-semibold transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] ${
                      matrixBranch === tab.id
                        ? "bg-white text-slate-900 shadow-2xs"
                        : "text-slate-600 hover:text-slate-900"
                    }`}
                  >
                    {tab.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="mt-4 overflow-x-auto">
              <table className="w-full table-fixed border-collapse text-center text-[11px] sm:table-auto sm:text-xs">
                <thead>
                  <tr>
                    <th className="w-[24%] border border-slate-200 bg-[#F8FAFC] px-1.5 py-2 text-left font-semibold text-slate-700 sm:w-auto sm:px-3 sm:py-2.5">
                      <span className="sm:hidden">Act \ Pred</span>
                      <span className="hidden sm:inline">Actual \ Predicted</span>
                    </th>
                    {classKeys.map((cls) => (
                      <th
                        key={cls}
                        className="border border-slate-200 bg-[#F8FAFC] px-1 py-2 font-semibold text-slate-800 sm:px-3 sm:py-2.5"
                      >
                        <span className="sm:hidden">{toCompactClass(cls)}</span>
                        <span className="hidden sm:inline">{toDisplayClass(cls)}</span>
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {confusionMatrix.map((row, rowIdx) => (
                    <tr key={classKeys[rowIdx] ?? rowIdx}>
                      <th className="border border-slate-200 bg-[#F8FAFC] px-1.5 py-2 text-left font-semibold text-slate-800 sm:px-3 sm:py-3">
                        <span className="sm:hidden">
                          {toCompactClass(classKeys[rowIdx] ?? `C${rowIdx}`)}
                        </span>
                        <span className="hidden sm:inline">
                          {toDisplayClass(classKeys[rowIdx] ?? `Class ${rowIdx}`)}
                        </span>
                      </th>
                      {row.map((cellVal, colIdx) => {
                        const isDiag = rowIdx === colIdx;
                        const ratio = (Number(cellVal) || 0) / maxMatrixCell;
                        const bgColor = isDiag
                          ? `rgba(15, 118, 110, ${0.14 + ratio * 0.72})`
                          : cellVal > 0
                            ? `rgba(225, 29, 72, ${0.08 + ratio * 0.35})`
                            : "#FFFFFF";
                        const textClass =
                          isDiag && ratio > 0.55 ? "text-white" : "text-slate-900";
                        return (
                          <td
                            key={colIdx}
                            style={{ backgroundColor: bgColor }}
                            className={`border border-slate-200 px-1 py-2 font-mono-telemetry text-xs font-bold tabular-nums sm:px-3 sm:py-3 sm:text-sm ${textClass}`}
                          >
                            {cellVal}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {/* Per-Class Specificity, Sensitivity, Precision, F1 & ROC-AUC Breakdown */}
            {perClassClinicalRows.length > 0 && (
              <div className="mt-5 border-t border-slate-200/80 pt-5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h3 className="text-xs font-bold uppercase tracking-wide text-slate-800">
                      Per-Class Diagnostic Sensitivity, Specificity &amp; ROC-AUC
                    </h3>
                    <p className="mt-0.5 text-[11px] text-slate-600">
                      Derived directly from untouched test split confusion counts &amp; exported probabilities
                    </p>
                  </div>
                  <span className="rounded-md border border-teal-200 bg-teal-50 px-2.5 py-1 font-mono-telemetry text-[11px] font-semibold text-teal-900 tabular-nums">
                    Macro ROC-AUC:{" "}
                    {((activeBranchMetrics?.macro_roc_auc ?? 0) * 100).toFixed(2)}%
                  </span>
                </div>

                <div className="mt-3 overflow-x-auto">
                  <table className="w-full table-fixed border-collapse text-left text-[11px] sm:table-auto sm:text-xs">
                    <thead>
                      <tr className="border-b border-slate-200 bg-[#F8FAFC] text-slate-600">
                        <th className="w-[24%] px-2 py-2 font-semibold sm:w-auto sm:px-3">
                          Class
                        </th>
                        <th className="px-1.5 py-2 text-right font-semibold sm:px-3">
                          Prec.
                        </th>
                        <th className="px-1.5 py-2 text-right font-semibold sm:px-3">
                          <span className="sm:hidden">Sens.</span>
                          <span className="hidden sm:inline">Sensitivity (Recall)</span>
                        </th>
                        <th className="px-1.5 py-2 text-right font-semibold sm:px-3">
                          <span className="sm:hidden">Spec.</span>
                          <span className="hidden sm:inline">Specificity</span>
                        </th>
                        <th className="px-1.5 py-2 text-right font-semibold sm:px-3">F1</th>
                        <th className="hidden px-3 py-2 text-right font-semibold sm:table-cell">
                          ROC-AUC / Support
                        </th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 font-mono-telemetry tabular-nums">
                      {perClassClinicalRows.map((row) => (
                        <tr key={row.key} className="hover:bg-slate-50/70">
                          <td className="px-2 py-2 font-sans font-semibold text-slate-900 sm:px-3">
                            <span className="sm:hidden">{row.compactLabel}</span>
                            <span className="hidden sm:inline">{row.label}</span>
                          </td>
                          <td className="px-1.5 py-2 text-right text-slate-800 sm:px-3">
                            {row.precision.toFixed(1)}%
                          </td>
                          <td className="px-1.5 py-2 text-right text-slate-800 sm:px-3">
                            {row.recall.toFixed(1)}%
                          </td>
                          <td className="px-1.5 py-2 text-right font-bold text-[#0F766E] sm:px-3">
                            {row.specificity.toFixed(1)}%
                          </td>
                          <td className="px-1.5 py-2 text-right font-bold text-slate-900 sm:px-3">
                            {row.f1.toFixed(1)}%
                          </td>
                          <td className="hidden px-3 py-2 text-right text-slate-700 sm:table-cell">
                            {row.rocAuc !== null
                              ? `${row.rocAuc.toFixed(2)}% (n=${row.support})`
                              : `n=${row.support}`}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </section>
        </>
      )}
    </div>
  );
}

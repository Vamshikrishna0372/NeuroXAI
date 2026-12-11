import React, { useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { Cpu, Eye, GitBranch, Layers, ScanLine, Sparkles } from "lucide-react";

interface PipelineNodeSpec {
  id: string;
  shortTitle: string;
  fullTitle: string;
  tensorShape: string;
  clinicalRole: string;
  telemetry: string;
  icon: React.ComponentType<{ className?: string }>;
  branchTag: string;
}

interface ArchitectureNodeExplorerProps {
  selectedFeatures?: number;
  totalFeatures?: number;
  reductionPercent?: number;
}

function buildPipelineNodes(
  selectedFeatures?: number,
  totalFeatures?: number,
  reductionPercent?: number
): PipelineNodeSpec[] {
  const total = totalFeatures && totalFeatures > 0 ? totalFeatures : 512;
  const hasGwoCount = typeof selectedFeatures === "number" && selectedFeatures > 0;
  const gwoShort = hasGwoCount ? `GWO (${total} → ${selectedFeatures})` : "GWO Swarm Mask";
  const gwoTensor = hasGwoCount ? `(1, ${selectedFeatures}) compact mask` : `(1, ≤${total}) compact mask`;
  const computedReduction =
    typeof reductionPercent === "number" && reductionPercent > 0
      ? reductionPercent
      : hasGwoCount
        ? ((total - selectedFeatures) / total) * 100
        : null;
  const gwoTelemetry =
    computedReduction !== null
      ? `${computedReduction.toFixed(1)}% Dimensionality Reduction`
      : "Adaptive Alpha/Beta/Delta Compaction";

  return [
    {
      id: "input",
      shortTitle: "224×224 CLAHE",
      fullTitle: "4-Stage Clinical MRI Normalization",
      tensorShape: "(1, 224, 224, 3) float32",
      clinicalRole:
        "Standardizes raw T1/T2 MRI slices via bilinear scaling, 5×5 Gaussian noise suppression, and CLAHE contrast enhancement (2.0, 8×8) to sharpen tumor margins.",
      telemetry: "Stage 1–4 • [0.0, 1.0] dynamic range",
      icon: ScanLine,
      branchTag: "PREPROCESS",
    },
    {
      id: "cnn",
      shortTitle: "EfficientNet-B0",
      fullTitle: "Branch A: Local Spatial CNN Extractor",
      tensorShape: "(1, 256) float32",
      clinicalRole:
        "Captures fine-grained local boundary texture, peritumoral edema gradients, and contrast-enhancing ring morphology via top_activation (7×7×1280).",
      telemetry: "Local Spatial Branch • Dense+BN+Dropout",
      icon: Layers,
      branchTag: "BRANCH A",
    },
    {
      id: "vit",
      shortTitle: "ViT Patch Attention",
      fullTitle: "Branch B: Global Vision Transformer",
      tensorShape: "196×128 → (1, 256)",
      clinicalRole:
        "Models global hemispheric symmetry, midline shift, and cross-lobe structural relationships across 196 non-overlapping 16×16 MRI patches.",
      telemetry: "4-Head Attention × 2 Encoder Blocks",
      icon: GitBranch,
      branchTag: "BRANCH B",
    },
    {
      id: "fusion",
      shortTitle: "512-D SE Fusion",
      fullTitle: "Squeeze-and-Excitation Attention Fusion",
      tensorShape: "(1, 512) float32",
      clinicalRole:
        "Adaptively re-weights local CNN and global ViT channels so diagnostic lesion cues dominate over scanner acquisition noise.",
      telemetry: "Channel Gating • fusion_features",
      icon: Sparkles,
      branchTag: "FUSION",
    },
    {
      id: "gwo",
      shortTitle: gwoShort,
      fullTitle: "Grey Wolf Optimization Feature Selector",
      tensorShape: gwoTensor,
      clinicalRole:
        "Prunes redundant or noise-sensitive embeddings using Alpha/Beta/Delta swarm leadership, improving generalization under MRI artifacts.",
      telemetry: gwoTelemetry,
      icon: Cpu,
      branchTag: "OPTIMIZER",
    },
    {
      id: "output",
      shortTitle: "Grad-CAM & 4-Class",
      fullTitle: "Explainable Decision & Spatial Telemetry",
      tensorShape: "(1, 4) + 224×224 CAM",
      clinicalRole:
        "Computes calibrated probabilities across Glioma, Meningioma, Pituitary, and No-Tumor alongside peak activation, coverage %, and anatomical quadrant.",
      telemetry: "Single-Terminal In-Process Inference",
      icon: Eye,
      branchTag: "OUTPUT",
    },
  ];
}

export function ArchitectureNodeExplorer({
  selectedFeatures,
  totalFeatures,
  reductionPercent,
}: ArchitectureNodeExplorerProps = {}) {
  const [selectedId, setSelectedId] = useState<string>("gwo");
  const pipelineNodes = buildPipelineNodes(selectedFeatures, totalFeatures, reductionPercent);
  const activeNode =
    pipelineNodes.find((node) => node.id === selectedId) ?? pipelineNodes[0];
  const ActiveIcon = activeNode.icon;

  return (
    <div className="rounded-2xl border border-slate-200 bg-[#F8FAFC] p-4 sm:p-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-sm font-bold text-slate-900">
            Interactive Hybrid Architecture Inspector
          </h2>
          <p className="text-xs text-slate-600">
            Select or hover any stage to inspect tensor flow and clinical role
          </p>
        </div>
        <span className="rounded-md border border-teal-200 bg-teal-50 px-2 py-0.5 font-mono-telemetry text-[11px] font-semibold text-teal-900">
          {activeNode.branchTag}
        </span>
      </div>

      {/* Node Selector Grid */}
      <div
        role="group"
        aria-label="NeuroXAI Pipeline Stages"
        className="mt-4 grid grid-cols-2 gap-2 sm:grid-cols-3"
      >
        {pipelineNodes.map((node, index) => {
          const Icon = node.icon;
          const isSelected = node.id === activeNode.id;
          return (
            <button
              key={node.id}
              type="button"
              onClick={() => setSelectedId(node.id)}
              onMouseEnter={() => setSelectedId(node.id)}
              aria-pressed={isSelected}
              className={`flex min-h-[44px] cursor-pointer items-center gap-2 rounded-xl border px-3 py-2 text-left transition-colors duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] ${
                isSelected
                  ? "border-[#0D9488] bg-white text-slate-900 shadow-xs"
                  : "border-slate-200 bg-white/70 text-slate-700 hover:border-slate-300 hover:bg-white"
              }`}
            >
              <span
                className={`flex h-7 w-7 shrink-0 items-center justify-center rounded-lg font-mono-telemetry text-[11px] font-bold ${
                  isSelected
                    ? "bg-[#0F766E] text-white"
                    : "bg-slate-100 text-slate-700"
                }`}
              >
                {index + 1}
              </span>
              <span className="min-w-0 flex-1">
                <span className="flex items-center gap-1 text-xs font-semibold truncate">
                  <Icon
                    className={`h-3.5 w-3.5 shrink-0 ${
                      isSelected ? "text-[#0D9488]" : "text-slate-500"
                    }`}
                    aria-hidden="true"
                  />
                  <span className="truncate">{node.shortTitle}</span>
                </span>
              </span>
            </button>
          );
        })}
      </div>

      {/* Live Selected Node Telemetry Readout */}
      <AnimatePresence mode="wait" initial={false}>
        <motion.div
          key={activeNode.id}
          initial={{ opacity: 0, y: 4 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0, y: -4 }}
          transition={{ duration: 0.16, ease: "easeOut" }}
          className="mt-3.5 rounded-xl border border-slate-200 bg-white p-4"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <ActiveIcon className="h-4 w-4 text-[#0D9488]" aria-hidden="true" />
              <h3 className="text-sm font-bold text-slate-900">
                {activeNode.fullTitle}
              </h3>
            </div>
            <span className="rounded-md border border-slate-200 bg-slate-50 px-2 py-0.5 font-mono-telemetry text-[11px] font-medium text-slate-800">
              {activeNode.tensorShape}
            </span>
          </div>
          <p className="mt-2 text-xs leading-relaxed text-slate-600">
            {activeNode.clinicalRole}
          </p>
          <div className="mt-2.5 flex items-center justify-between border-t border-slate-100 pt-2 font-mono-telemetry text-[11px] text-[#0F766E]">
            <span>{activeNode.telemetry}</span>
          </div>
        </motion.div>
      </AnimatePresence>
    </div>
  );
}

import type { ScanRecord, TumorClassName } from "../types/api";

export function getTumorBadgeClass(predictedClass: TumorClassName): string {
  const key = predictedClass.trim().toLowerCase();
  if (key === "glioma") return "tumor-badge-glioma";
  if (key === "meningioma") return "tumor-badge-meningioma";
  if (key === "pituitary") return "tumor-badge-pituitary";
  return "tumor-badge-notumor";
}

export function getTumorBarColor(className: string): string {
  const key = className.trim().toLowerCase();
  if (key === "glioma") return "bg-rose-600";
  if (key === "meningioma") return "bg-amber-600";
  if (key === "pituitary") return "bg-[#0284C7]";
  return "bg-[#0D9488]";
}

export function isTumorDetected(predictedClass: TumorClassName): boolean {
  const key = predictedClass.trim().toLowerCase();
  return key !== "no-tumor" && key !== "notumor" && key !== "no_tumor";
}

/**
 * Sort scans by Clinical Urgency:
 * 1. Tumor detections (Glioma / Meningioma / Pituitary) ranked by highest confidence first.
 * 2. No-Tumor scans ranked by highest confidence.
 */
export function sortScansByUrgency(scans: ScanRecord[]): ScanRecord[] {
  return [...scans].sort((a, b) => {
    const aTumor = isTumorDetected(a.predicted_class) ? 1 : 0;
    const bTumor = isTumorDetected(b.predicted_class) ? 1 : 0;
    if (aTumor !== bTumor) {
      return bTumor - aTumor;
    }
    return b.confidence - a.confidence;
  });
}

export function formatClinicalTimestamp(isoString: string): string {
  const date = new Date(isoString);
  if (Number.isNaN(date.getTime())) return isoString;
  return date.toLocaleString(undefined, {
    year: "numeric",
    month: "short",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  });
}

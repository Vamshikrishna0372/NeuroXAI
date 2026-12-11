import { useCallback, useEffect, useState } from "react";
import { motion } from "framer-motion";
import {
  AlertCircle,
  AlertTriangle,
  Download,
  ExternalLink,
  Flag,
  History,
  Loader2,
  Search,
  Stethoscope,
  Trash2,
} from "lucide-react";
import { ApiError, apiClient, resolveAssetUrl } from "../lib/api";
import { formatClinicalTimestamp, getTumorBadgeClass } from "../lib/clinical";
import type { ScanRecord, UserResponse } from "../types/api";
import { TiltCard } from "./ui/TiltCard";

interface ScanHistoryBrowserProps {
  user: UserResponse;
  onOpenInWorkbench: (scanId: string) => void;
  onScanDeleted?: (scanId: string) => void;
}

const CLASS_FILTERS = ["All", "Glioma", "Meningioma", "Pituitary", "No-Tumor"] as const;

export function ScanHistoryBrowser({
  user,
  onOpenInWorkbench,
  onScanDeleted,
}: ScanHistoryBrowserProps) {
  const [scans, setScans] = useState<ScanRecord[]>([]);
  const [searchQuery, setSearchQuery] = useState("");
  const [selectedClass, setSelectedClass] = useState<(typeof CLASS_FILTERS)[number]>("All");
  const [flaggedOnly, setFlaggedOnly] = useState(false);

  const [isLoading, setIsLoading] = useState(true);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [pendingFlagId, setPendingFlagId] = useState<string | null>(null);
  const [pendingPdfId, setPendingPdfId] = useState<string | null>(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [deletingScanId, setDeletingScanId] = useState<string | null>(null);

  const loadHistory = useCallback(async () => {
    setIsLoading(true);
    setErrorMessage(null);
    try {
      const data = await apiClient.fetchScanHistory({
        tumor_class: selectedClass === "All" ? undefined : selectedClass,
        search: searchQuery.trim() || undefined,
        flagged_only: flaggedOnly,
        limit: 100,
      });
      setScans(data);
    } catch (err) {
      setErrorMessage(
        err instanceof ApiError
          ? err.detail
          : "Unable to load scan history from NeuroXAI backend."
      );
    } finally {
      setIsLoading(false);
    }
  }, [selectedClass, searchQuery, flaggedOnly]);

  useEffect(() => {
    const timer = window.setTimeout(() => {
      void loadHistory();
    }, 180);
    return () => window.clearTimeout(timer);
  }, [loadHistory]);

  const handleTogglePeerReview = async (scan: ScanRecord) => {
    setPendingFlagId(scan.scan_id);
    setErrorMessage(null);
    const nextFlagged = !Boolean(scan.peer_review_flagged);
    const autoNote =
      nextFlagged && scan.confidence < 80
        ? `Borderline confidence (${scan.confidence.toFixed(1)}%) — escalated for peer review.`
        : nextFlagged
          ? "Clinician requested secondary peer review."
          : null;

    // Optimistic UI update before network round-trip settles
    const snapshot = scans;
    const optimisticScan: ScanRecord = {
      ...scan,
      peer_review_flagged: nextFlagged,
      peer_review_note: autoNote,
    };
    setScans((prev) =>
      flaggedOnly && !nextFlagged
        ? prev.filter((item) => item.scan_id !== scan.scan_id)
        : prev.map((item) => (item.scan_id === scan.scan_id ? optimisticScan : item))
    );

    try {
      const updated = await apiClient.updateScanPeerReview(scan.scan_id, {
        flagged: nextFlagged,
        note: autoNote,
      });
      setScans((prev) =>
        flaggedOnly && !updated.peer_review_flagged
          ? prev.filter((item) => item.scan_id !== updated.scan_id)
          : prev.map((item) => (item.scan_id === updated.scan_id ? updated : item))
      );
    } catch (err) {
      setScans(snapshot);
      setErrorMessage(
        err instanceof ApiError ? err.detail : "Failed to update peer-review status."
      );
    } finally {
      setPendingFlagId(null);
    }
  };

  const handleDownloadPdf = async (scanId: string) => {
    setPendingPdfId(scanId);
    setErrorMessage(null);
    try {
      const { blob, filename } = await apiClient.downloadScanPdf(scanId);
      const url = window.URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = filename;
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
      window.URL.revokeObjectURL(url);
    } catch (err) {
      setErrorMessage(
        err instanceof ApiError ? err.detail : "Unable to export scan PDF."
      );
    } finally {
      setPendingPdfId(null);
    }
  };

  const handleDeleteScan = async (scanId: string) => {
    setDeletingScanId(scanId);
    setErrorMessage(null);
    try {
      await apiClient.deleteScan(scanId);
      setScans((prev) => prev.filter((item) => item.scan_id !== scanId));
      setConfirmDeleteId(null);
      onScanDeleted?.(scanId);
    } catch (err) {
      setErrorMessage(
        err instanceof ApiError ? err.detail : "Unable to delete scan from MongoDB."
      );
    } finally {
      setDeletingScanId(null);
    }
  };

  return (
    <div className="space-y-5">
      {/* Search & Filter Control Header */}
      <section
        aria-label="Scan History Filter Bar"
        className="glass-panel glass-card-hover rounded-2xl p-5 sm:p-6"
      >
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <History className="h-5 w-5 text-[#0D9488]" aria-hidden="true" />
            <div>
              <h1 className="text-lg font-bold text-slate-900">
                Scan History &amp; Peer-Review Queue
              </h1>
              <p className="text-xs text-slate-600">
                {user.role === "admin"
                  ? "Global clinical scan archive across all registered clinicians."
                  : "Role-isolated scan archive scoped exclusively to your uploaded MRI studies."}
              </p>
            </div>
          </div>

          <span className="inline-flex items-center gap-1.5 rounded-md border border-teal-200 bg-teal-50/90 px-2.5 py-1 font-mono-telemetry text-[11px] font-semibold text-[#0F766E]">
            {isLoading ? (
              <Loader2 className="h-3 w-3 animate-spin text-[#0D9488]" aria-hidden="true" />
            ) : (
              <span className="h-1.5 w-1.5 rounded-full bg-[#0D9488]" aria-hidden="true" />
            )}
            {scans.length} RECORD{scans.length === 1 ? "" : "S"} • {isLoading ? "SYNCING" : "LIVE SYNC"}
          </span>
        </div>

        {/* Search Input + Escalation Toggle */}
        <div className="mt-4 flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
          <div className="relative flex-1">
            <Search
              className="pointer-events-none absolute top-1/2 left-3.5 h-4 w-4 -translate-y-1/2 text-slate-400"
              aria-hidden="true"
            />
            <label htmlFor="history-search-input" className="sr-only">
              Search by Scan ID, Scan Code, Patient Label, or Doctor Name
            </label>
            <input
              id="history-search-input"
              type="search"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search Scan ID, Scan Code, Patient Label, or Doctor..."
              className="min-h-[44px] w-full rounded-xl border border-slate-300 bg-[#F8FAFC] pr-3.5 pl-10 text-sm text-slate-900 placeholder:text-slate-400 focus:border-[#0284C7] focus:bg-white focus:outline-none focus:ring-2 focus:ring-[#0284C7]/25"
            />
          </div>

          <button
            type="button"
            onClick={() => setFlaggedOnly((prev) => !prev)}
            aria-pressed={flaggedOnly}
            className={`inline-flex min-h-[44px] shrink-0 cursor-pointer items-center justify-center gap-2 rounded-xl border px-4 text-xs font-semibold transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] ${
              flaggedOnly
                ? "border-amber-300 bg-amber-50 text-amber-950 shadow-2xs"
                : "border-slate-300 bg-white text-slate-700 hover:bg-slate-50"
            }`}
          >
            <Flag
              className={`h-4 w-4 ${flaggedOnly ? "text-amber-700" : "text-slate-500"}`}
              aria-hidden="true"
            />
            <span>Escalated Peer-Review Only</span>
          </button>
        </div>

        {/* Class Filter Pills */}
        <div
          role="radiogroup"
          aria-label="Filter by Predicted Tumor Class"
          className="mt-3 flex flex-wrap gap-2"
        >
          {CLASS_FILTERS.map((cls) => {
            const active = selectedClass === cls;
            return (
              <button
                key={cls}
                type="button"
                role="radio"
                aria-checked={active}
                onClick={() => setSelectedClass(cls)}
                className={`min-h-[44px] cursor-pointer rounded-xl border px-3.5 text-xs font-semibold transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] ${
                  active
                    ? "border-[#0D9488] bg-slate-900 text-white shadow-2xs"
                    : "border-slate-200 bg-[#F8FAFC] text-slate-700 hover:border-slate-300 hover:bg-white"
                }`}
              >
                {cls}
              </button>
            );
          })}
        </div>
      </section>

      {errorMessage && (
        <div
          role="alert"
          className="flex items-center gap-2 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-900"
        >
          <AlertCircle className="h-4 w-4 shrink-0 text-rose-700" aria-hidden="true" />
          <span>{errorMessage}</span>
        </div>
      )}

      {/* Results List */}
      {isLoading && scans.length === 0 ? (
        <div className="glass-panel flex min-h-[260px] flex-col items-center justify-center rounded-2xl p-8 text-slate-600">
          <Loader2 className="h-6 w-6 animate-spin text-[#0D9488]" aria-hidden="true" />
          <p className="mt-2.5 text-sm font-medium">Loading persisted scan history...</p>
        </div>
      ) : scans.length === 0 ? (
        <div className="glass-panel flex min-h-[260px] flex-col items-center justify-center rounded-2xl p-8 text-center">
          <p className="text-base font-bold text-slate-900">No Matching Scan Records</p>
          <p className="mt-1 max-w-md text-xs text-slate-600">
            {flaggedOnly
              ? "No scans are currently escalated for peer review under the active filters."
              : "Adjust your search query or upload a new axial MRI slice in the Diagnosis Workbench."}
          </p>
        </div>
      ) : (
        <motion.div
          initial={{ opacity: 0, y: 6 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.18, ease: "easeOut" }}
          className="space-y-3"
        >
          {/* Desktop Clinical Table */}
          <div className="glass-panel hidden overflow-hidden rounded-2xl xl:block">
            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 bg-[#F8FAFC] text-slate-600">
                    <th className="px-4 py-3 font-semibold">CLAHE / Grad-CAM</th>
                    <th className="px-4 py-3 font-semibold">Study &amp; Patient</th>
                    {user.role === "admin" && (
                      <th className="px-4 py-3 font-semibold">Clinician</th>
                    )}
                    <th className="px-4 py-3 font-semibold">Diagnosis</th>
                    <th className="px-4 py-3 text-right font-semibold">Confidence</th>
                    <th className="px-4 py-3 text-right font-semibold">Hotspot</th>
                    <th className="px-4 py-3 font-semibold">Peer Review</th>
                    <th className="px-4 py-3 text-right font-semibold">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {scans.map((scan) => {
                    const isBorderline = scan.confidence < 80;
                    const isFlagged = Boolean(scan.peer_review_flagged);
                    return (
                      <tr
                        key={scan.scan_id}
                        className={`transition-colors hover:bg-slate-50/70 ${
                          isFlagged ? "bg-amber-50/30" : ""
                        }`}
                      >
                        <td className="px-4 py-3">
                          <div className="flex items-center gap-1.5">
                            <img
                              src={resolveAssetUrl(scan.clahe_image_url)}
                              alt={`${scan.scan_id} CLAHE`}
                              loading="lazy"
                              decoding="async"
                              className="h-11 w-11 rounded-lg border border-slate-200 bg-slate-950 object-cover"
                            />
                            <img
                              src={resolveAssetUrl(scan.gradcam_image_url)}
                              alt={`${scan.scan_id} Grad-CAM`}
                              loading="lazy"
                              decoding="async"
                              className="h-11 w-11 rounded-lg border border-slate-200 bg-slate-950 object-cover"
                            />
                          </div>
                        </td>
                        <td className="px-4 py-3">
                          <div className="font-mono-telemetry font-bold text-slate-900">
                            {scan.scan_id}
                          </div>
                          <div className="mt-0.5 text-slate-700">
                            {scan.patient_label} •{" "}
                            <span className="font-mono-telemetry">{scan.tesla_strength}</span>
                          </div>
                          <div className="mt-0.5 text-[11px] text-slate-500">
                            {formatClinicalTimestamp(scan.created_at)}
                          </div>
                        </td>
                        {user.role === "admin" && (
                          <td className="px-4 py-3">
                            <span className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-slate-50 px-2 py-0.5 font-medium text-slate-800">
                              <Stethoscope
                                className="h-3 w-3 text-[#0D9488]"
                                aria-hidden="true"
                              />
                              {scan.doctor_name}
                            </span>
                          </td>
                        )}
                        <td className="px-4 py-3">
                          <span
                            className={`inline-block rounded-md px-2.5 py-0.5 font-bold ${getTumorBadgeClass(
                              scan.predicted_class
                            )}`}
                          >
                            {scan.predicted_class}
                          </span>
                        </td>
                        <td className="px-4 py-3 text-right">
                          <div className="font-mono-telemetry font-bold text-slate-900">
                            {scan.confidence.toFixed(2)}%
                          </div>
                          {isBorderline && (
                            <span className="mt-0.5 inline-flex items-center gap-1 rounded bg-amber-100 px-1.5 py-0.5 text-[10px] font-bold text-amber-900">
                              <AlertTriangle className="h-3 w-3" aria-hidden="true" />
                              Borderline &lt;80%
                            </span>
                          )}
                        </td>
                        <td className="px-4 py-3 text-right font-mono-telemetry text-slate-800">
                          {scan.gradcam_metrics
                            ? `${scan.gradcam_metrics.hotspot_coverage_pct.toFixed(1)}%`
                            : "—"}
                        </td>
                        <td className="px-4 py-3">
                          <button
                            type="button"
                            disabled={pendingFlagId === scan.scan_id}
                            onClick={() => void handleTogglePeerReview(scan)}
                            aria-pressed={isFlagged}
                            className={`inline-flex min-h-[44px] cursor-pointer items-center gap-1.5 rounded-lg border px-3 text-xs font-semibold transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] ${
                              isFlagged
                                ? "border-amber-300 bg-amber-100 text-amber-950 hover:bg-amber-200"
                                : "border-slate-200 bg-white text-slate-700 hover:bg-slate-50"
                            }`}
                          >
                            <Flag className="h-3.5 w-3.5" aria-hidden="true" />
                            <span>{isFlagged ? "Escalated" : "Flag Review"}</span>
                          </button>
                        </td>
                        <td className="px-4 py-3 text-right">
                          <div className="inline-flex items-center gap-2">
                            <button
                              type="button"
                              onClick={() => onOpenInWorkbench(scan.scan_id)}
                              className="inline-flex min-h-[44px] cursor-pointer items-center gap-1.5 rounded-lg bg-[#0F766E] px-3 text-xs font-semibold text-white transition-colors hover:bg-[#115E59] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7]"
                            >
                              <ExternalLink className="h-3.5 w-3.5" aria-hidden="true" />
                              <span>Open in Workbench</span>
                            </button>
                            <button
                              type="button"
                              disabled={pendingPdfId === scan.scan_id}
                              onClick={() => void handleDownloadPdf(scan.scan_id)}
                              aria-label={`Download PDF report for ${scan.scan_id}`}
                              className="inline-flex min-h-[44px] cursor-pointer items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 text-xs font-semibold text-slate-800 transition-colors hover:bg-slate-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7]"
                            >
                              <Download className="h-3.5 w-3.5 text-[#0D9488]" aria-hidden="true" />
                              <span>{pendingPdfId === scan.scan_id ? "..." : "PDF"}</span>
                            </button>
                            {confirmDeleteId === scan.scan_id ? (
                              <button
                                type="button"
                                disabled={deletingScanId === scan.scan_id}
                                onClick={() => void handleDeleteScan(scan.scan_id)}
                                aria-label={`Confirm delete scan ${scan.scan_id}`}
                                className="inline-flex min-h-[44px] cursor-pointer items-center gap-1.5 rounded-lg bg-rose-600 px-3 text-xs font-semibold text-white transition-colors hover:bg-rose-700 disabled:opacity-60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7]"
                              >
                                <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                                <span>{deletingScanId === scan.scan_id ? "..." : "Confirm"}</span>
                              </button>
                            ) : (
                              <button
                                type="button"
                                onClick={() => setConfirmDeleteId(scan.scan_id)}
                                aria-label={`Delete scan ${scan.scan_id}`}
                                className="inline-flex min-h-[44px] min-w-[44px] cursor-pointer items-center justify-center rounded-lg border border-rose-200 bg-rose-50 px-2.5 text-xs font-semibold text-rose-700 transition-colors hover:bg-rose-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7]"
                              >
                                <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                              </button>
                            )}
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          {/* Mobile & Tablet Clinical Cards */}
          <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:hidden">
            {scans.map((scan) => {
              const isBorderline = scan.confidence < 80;
              const isFlagged = Boolean(scan.peer_review_flagged);
              return (
                <TiltCard key={scan.scan_id} maxTiltDeg={2.5} className="rounded-2xl">
                  <article
                    className={`glass-panel glass-card-hover h-full rounded-2xl p-4 ${
                      isFlagged ? "border-amber-300" : ""
                    }`}
                  >
                  <div className="flex items-start gap-3">
                    <img
                      src={resolveAssetUrl(scan.gradcam_image_url)}
                      alt={`${scan.scan_id} Grad-CAM`}
                      loading="lazy"
                      decoding="async"
                      className="h-16 w-16 shrink-0 rounded-xl border border-slate-200 bg-slate-950 object-cover"
                    />
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center justify-between gap-2">
                        <span className="truncate font-mono-telemetry text-xs font-bold text-slate-900">
                          {scan.scan_id}
                        </span>
                        <span
                          className={`shrink-0 rounded-md px-2 py-0.5 text-[11px] font-bold ${getTumorBadgeClass(
                            scan.predicted_class
                          )}`}
                        >
                          {scan.predicted_class}
                        </span>
                      </div>
                      <p className="mt-1 text-xs text-slate-700">
                        {scan.patient_label} • {scan.tesla_strength}
                      </p>
                      <div className="mt-1 flex flex-wrap items-center gap-2 text-xs">
                        <span className="font-mono-telemetry font-bold text-slate-900">
                          {scan.confidence.toFixed(2)}%
                        </span>
                        {scan.gradcam_metrics && (
                          <span className="font-mono-telemetry text-slate-600">
                            Hotspot {scan.gradcam_metrics.hotspot_coverage_pct.toFixed(1)}%
                          </span>
                        )}
                        {isBorderline && (
                          <span className="rounded bg-amber-100 px-1.5 py-0.5 text-[10px] font-bold text-amber-900">
                            Borderline &lt;80%
                          </span>
                        )}
                      </div>
                      {user.role === "admin" && (
                        <p className="mt-1 text-[11px] text-slate-600">
                          Clinician: {scan.doctor_name}
                        </p>
                      )}
                    </div>
                  </div>

                  <div className="mt-3 flex flex-wrap gap-2 border-t border-slate-100 pt-3">
                    <button
                      type="button"
                      disabled={pendingFlagId === scan.scan_id}
                      onClick={() => void handleTogglePeerReview(scan)}
                      aria-pressed={isFlagged}
                      className={`inline-flex min-h-[44px] flex-1 cursor-pointer items-center justify-center gap-1.5 rounded-lg border px-3 text-xs font-semibold ${
                        isFlagged
                          ? "border-amber-300 bg-amber-100 text-amber-950"
                          : "border-slate-200 bg-slate-50 text-slate-700"
                      }`}
                    >
                      <Flag className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>{isFlagged ? "Escalated" : "Flag"}</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => onOpenInWorkbench(scan.scan_id)}
                      className="inline-flex min-h-[44px] flex-1 cursor-pointer items-center justify-center gap-1.5 rounded-lg bg-[#0F766E] px-3 text-xs font-semibold text-white"
                    >
                      <ExternalLink className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>Open</span>
                    </button>
                    <button
                      type="button"
                      disabled={pendingPdfId === scan.scan_id}
                      onClick={() => void handleDownloadPdf(scan.scan_id)}
                      className="inline-flex min-h-[44px] cursor-pointer items-center justify-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 text-xs font-semibold text-slate-800"
                    >
                      <Download className="h-3.5 w-3.5 text-[#0D9488]" aria-hidden="true" />
                      <span>PDF</span>
                    </button>
                    {confirmDeleteId === scan.scan_id ? (
                      <button
                        type="button"
                        disabled={deletingScanId === scan.scan_id}
                        onClick={() => void handleDeleteScan(scan.scan_id)}
                        aria-label={`Confirm delete scan ${scan.scan_id}`}
                        className="inline-flex min-h-[44px] cursor-pointer items-center justify-center gap-1.5 rounded-lg bg-rose-600 px-3 text-xs font-semibold text-white hover:bg-rose-700 disabled:opacity-60"
                      >
                        <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                        <span>{deletingScanId === scan.scan_id ? "..." : "Confirm"}</span>
                      </button>
                    ) : (
                      <button
                        type="button"
                        onClick={() => setConfirmDeleteId(scan.scan_id)}
                        aria-label={`Delete scan ${scan.scan_id}`}
                        className="inline-flex min-h-[44px] min-w-[44px] cursor-pointer items-center justify-center rounded-lg border border-rose-200 bg-rose-50 px-3 text-xs font-semibold text-rose-700 hover:bg-rose-100"
                      >
                        <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                      </button>
                    )}
                  </div>
                  </article>
                </TiltCard>
              );
            })}
          </div>
        </motion.div>
      )}
    </div>
  );
}

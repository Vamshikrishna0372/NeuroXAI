import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  AlertCircle,
  CheckCircle2,
  Cpu,
  Download,
  ExternalLink,
  Flag,
  Gauge,
  Loader2,
  ShieldCheck,
  Users,
} from "lucide-react";
import { ApiError, apiClient } from "../lib/api";
import {
  formatClinicalTimestamp,
  getTumorBadgeClass,
  getTumorBarColor,
} from "../lib/clinical";
import type {
  AdminOverview,
  AdminUserItem,
  ScanRecord,
  UserResponse,
} from "../types/api";

interface AdminControlCenterProps {
  currentUser: UserResponse;
  onOpenInWorkbench: (scanId: string) => void;
}

export function AdminControlCenter({
  currentUser,
  onOpenInWorkbench,
}: AdminControlCenterProps) {
  const [overview, setOverview] = useState<AdminOverview | null>(null);
  const [users, setUsers] = useState<AdminUserItem[]>([]);
  const [flaggedScans, setFlaggedScans] = useState<ScanRecord[]>([]);
  const [auditScans, setAuditScans] = useState<ScanRecord[]>([]);

  const [isLoading, setIsLoading] = useState(true);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [statusNotice, setStatusNotice] = useState<string | null>(null);
  const [togglingUserId, setTogglingUserId] = useState<string | null>(null);
  const [resolvingScanId, setResolvingScanId] = useState<string | null>(null);
  const [downloadingPdfId, setDownloadingPdfId] = useState<string | null>(null);

  const loadGovernanceData = useCallback(async () => {
    setIsLoading(true);
    setErrorMessage(null);
    try {
      const [ov, userList, flagged, allScans] = await Promise.all([
        apiClient.getAdminOverview(),
        apiClient.getAdminUsers(),
        apiClient.fetchScanHistory({ flagged_only: true, limit: 50 }),
        apiClient.fetchScanHistory({ limit: 50 }),
      ]);
      setOverview(ov);
      setUsers(userList);
      setFlaggedScans(flagged);
      setAuditScans(allScans);
    } catch (err) {
      setErrorMessage(
        err instanceof ApiError
          ? err.detail
          : "Unable to load administrator governance data."
      );
    } finally {
      setIsLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadGovernanceData();
  }, [loadGovernanceData]);

  const handleToggleUser = async (target: AdminUserItem) => {
    if (target.id === currentUser.id) return;
    setTogglingUserId(target.id);
    setErrorMessage(null);
    setStatusNotice(null);

    const prevUsers = users;
    const optimisticActive = !target.is_active;
    setUsers((prev) =>
      prev.map((u) => (u.id === target.id ? { ...u, is_active: optimisticActive } : u))
    );

    try {
      const res = await apiClient.toggleAdminUser(target.id);
      setUsers((prev) =>
        prev.map((u) => (u.id === target.id ? { ...u, is_active: res.is_active } : u))
      );
      setStatusNotice(res.message);
      const ov = await apiClient.getAdminOverview();
      setOverview(ov);
    } catch (err) {
      setUsers(prevUsers);
      setErrorMessage(
        err instanceof ApiError ? err.detail : "Failed to toggle user status."
      );
    } finally {
      setTogglingUserId(null);
    }
  };

  const handleResolveFlag = async (scanId: string) => {
    setResolvingScanId(scanId);
    setErrorMessage(null);

    const prevFlagged = flaggedScans;
    const prevAudit = auditScans;
    setFlaggedScans((prev) => prev.filter((item) => item.scan_id !== scanId));
    setAuditScans((prev) =>
      prev.map((item) =>
        item.scan_id === scanId
          ? { ...item, peer_review_flagged: false, peer_review_note: null }
          : item
      )
    );

    try {
      await apiClient.updateScanPeerReview(scanId, { flagged: false });
      setStatusNotice(`Peer-review escalation resolved for ${scanId}.`);
    } catch (err) {
      setFlaggedScans(prevFlagged);
      setAuditScans(prevAudit);
      setErrorMessage(
        err instanceof ApiError ? err.detail : "Failed to resolve peer-review flag."
      );
    } finally {
      setResolvingScanId(null);
    }
  };

  const handleDownloadPdf = async (scanId: string) => {
    setDownloadingPdfId(scanId);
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
        err instanceof ApiError ? err.detail : "Failed to download scan PDF."
      );
    } finally {
      setDownloadingPdfId(null);
    }
  };

  if (currentUser.role !== "admin") {
    return (
      <div
        role="alert"
        className="rounded-2xl border border-rose-200 bg-rose-50 p-6 text-sm font-medium text-rose-900"
      >
        Administrator privileges are required to view the Admin Control Center.
      </div>
    );
  }

  if (isLoading) {
    return (
      <div className="glass-panel flex min-h-[340px] flex-col items-center justify-center rounded-2xl p-8 text-slate-600">
        <Loader2 className="h-7 w-7 animate-spin text-[#0D9488]" aria-hidden="true" />
        <p className="mt-3 text-sm font-medium">
          Loading system-wide governance &amp; audit telemetry...
        </p>
      </div>
    );
  }

  const totalClassScans = Math.max(
    1,
    Object.values(overview?.class_distribution ?? {}).reduce((a, b) => a + b, 0)
  );

  return (
    <div className="space-y-6">
      {/* Header Banner */}
      <section
        aria-label="Admin Control Center Header"
        className="glass-panel glass-card-hover rounded-2xl p-5 sm:p-6"
      >
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <ShieldCheck className="h-5 w-5 text-[#0284C7]" aria-hidden="true" />
            <div>
              <h1 className="text-lg font-bold text-slate-900">
                Admin Control Center &amp; Clinical Audit
              </h1>
              <p className="text-xs text-slate-600">
                System-wide scan oversight, peer-review escalation triage, and clinician
                account governance.
              </p>
            </div>
          </div>

          <span className="rounded-md border border-sky-200 bg-sky-50 px-2.5 py-1 font-mono-telemetry text-xs font-semibold text-sky-900">
            ADMIN: {currentUser.email}
          </span>
        </div>

        {errorMessage && (
          <div
            role="alert"
            className="mt-4 flex items-center gap-2 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs font-medium text-rose-900"
          >
            <AlertCircle className="h-4 w-4 shrink-0 text-rose-700" aria-hidden="true" />
            <span>{errorMessage}</span>
          </div>
        )}

        {statusNotice && (
          <div
            role="status"
            className="mt-4 flex items-center gap-2 rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-3 text-xs font-medium text-emerald-900"
          >
            <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-700" aria-hidden="true" />
            <span>{statusNotice}</span>
          </div>
        )}
      </section>

      {/* System-Wide KPI Cards */}
      {overview && (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
          <div className="glass-panel glass-card-hover rounded-2xl p-5">
            <div className="flex items-center justify-between text-xs font-semibold text-slate-600">
              <span>TOTAL PLATFORM SCANS</span>
              <Activity className="h-4 w-4 text-[#0D9488]" aria-hidden="true" />
            </div>
            <div className="mt-2 font-mono-telemetry text-2xl font-bold text-slate-900">
              {overview.total_scans}
            </div>
            <p className="mt-1 text-xs text-slate-600">
              Across all registered clinicians
            </p>
          </div>

          <div className="glass-panel glass-card-hover rounded-2xl p-5">
            <div className="flex items-center justify-between text-xs font-semibold text-slate-600">
              <span>ACTIVE CLINICIANS</span>
              <Users className="h-4 w-4 text-[#0284C7]" aria-hidden="true" />
            </div>
            <div className="mt-2 font-mono-telemetry text-2xl font-bold text-slate-900">
              {overview.active_doctors}
            </div>
            <p className="mt-1 font-mono-telemetry text-xs text-slate-600">
              {overview.active_users}/{overview.total_users} total active accounts
            </p>
          </div>

          <div className="glass-panel glass-card-hover rounded-2xl p-5">
            <div className="flex items-center justify-between text-xs font-semibold text-slate-600">
              <span>AVG DIAGNOSTIC CONFIDENCE</span>
              <Gauge className="h-4 w-4 text-[#0D9488]" aria-hidden="true" />
            </div>
            <div className="mt-2 font-mono-telemetry text-2xl font-bold text-slate-900">
              {overview.average_confidence.toFixed(2)}%
            </div>
            <p className="mt-1 text-xs text-slate-600">
              Mean GWO classifier certainty
            </p>
          </div>

          <div className="glass-panel glass-card-hover rounded-2xl p-5">
            <div className="flex items-center justify-between text-xs font-semibold text-slate-600">
              <span>IN-PROCESS AI MODEL</span>
              <Cpu className="h-4 w-4 text-[#0F766E]" aria-hidden="true" />
            </div>
            <div className="mt-2 font-mono-telemetry text-xl font-bold text-slate-900">
              {overview.model_loaded ? "Loaded & Ready" : "Pending Weights"}
            </div>
            <p className="mt-1 font-mono-telemetry text-xs text-slate-600">
              {overview.selected_features}/{overview.total_features} GWO dims
            </p>
          </div>
        </div>
      )}

      {/* Class Distribution & Escalated Peer-Review Queue */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <section
          aria-label="Platform Class Distribution"
          className="glass-panel glass-card-hover rounded-2xl p-5 lg:col-span-5"
        >
          <h2 className="text-sm font-bold text-slate-900">
            Platform Tumor Class Distribution
          </h2>
          <p className="mt-0.5 text-xs text-slate-600">
            Cumulative scan counts across all uploaded clinical studies
          </p>

          <div className="mt-4 space-y-3">
            {Object.entries(overview?.class_distribution ?? {}).map(([cls, count]) => {
              const pct = overview?.total_scans ? (count / totalClassScans) * 100 : 0;
              return (
                <div key={cls}>
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-semibold text-slate-800">{cls}</span>
                    <span className="font-mono-telemetry text-slate-700">
                      {count} ({pct.toFixed(1)}%)
                    </span>
                  </div>
                  <div className="mt-1.5 h-2.5 w-full overflow-hidden rounded-full bg-slate-100">
                    <div
                      style={{ width: `${Math.min(pct, 100)}%` }}
                      className={`h-full rounded-full ${getTumorBarColor(cls)}`}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </section>

        <section
          aria-label="Escalated Peer-Review Queue"
          className="glass-panel glass-card-hover rounded-2xl p-5 lg:col-span-7"
        >
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Flag className="h-4 w-4 text-amber-700" aria-hidden="true" />
              <h2 className="text-sm font-bold text-slate-900">
                Escalated Peer-Review Queue
              </h2>
            </div>
            <span className="rounded-md border border-amber-200 bg-amber-50 px-2 py-0.5 font-mono-telemetry text-xs font-semibold text-amber-900">
              {flaggedScans.length} ESCALATED
            </span>
          </div>

          {flaggedScans.length === 0 ? (
            <p className="mt-4 rounded-xl border border-slate-200 bg-[#F8FAFC] p-4 text-xs text-slate-600">
              No escalated peer-review scans are pending across the platform.
            </p>
          ) : (
            <div className="mt-3 max-h-[260px] space-y-2.5 overflow-y-auto pr-1">
              {flaggedScans.map((scan) => (
                <div
                  key={scan.scan_id}
                  className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber-200 bg-amber-50/40 p-3"
                >
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-mono-telemetry text-xs font-bold text-slate-900">
                        {scan.scan_id}
                      </span>
                      <span
                        className={`rounded-md px-2 py-0.5 text-[11px] font-bold ${getTumorBadgeClass(
                          scan.predicted_class
                        )}`}
                      >
                        {scan.predicted_class} ({scan.confidence.toFixed(1)}%)
                      </span>
                      <span className="text-xs text-slate-700">
                        by {scan.doctor_name}
                      </span>
                    </div>
                    {scan.peer_review_note && (
                      <p className="mt-1 text-xs text-slate-700">
                        {scan.peer_review_note}
                      </p>
                    )}
                  </div>

                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() => onOpenInWorkbench(scan.scan_id)}
                      className="inline-flex min-h-[44px] cursor-pointer items-center gap-1 rounded-lg border border-slate-300 bg-white px-3 text-xs font-semibold text-slate-800 hover:bg-slate-50"
                    >
                      <ExternalLink className="h-3.5 w-3.5 text-[#0D9488]" aria-hidden="true" />
                      <span>Inspect</span>
                    </button>
                    <button
                      type="button"
                      disabled={resolvingScanId === scan.scan_id}
                      onClick={() => void handleResolveFlag(scan.scan_id)}
                      className="inline-flex min-h-[44px] cursor-pointer items-center gap-1 rounded-lg bg-[#0F766E] px-3 text-xs font-semibold text-white hover:bg-[#115E59] disabled:opacity-60"
                    >
                      <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>Resolve Flag</span>
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>
      </div>

      {/* User & Role Governance Table */}
      <section
        aria-label="User and Role Governance"
        className="glass-panel glass-card-hover rounded-2xl p-5 sm:p-6"
      >
        <h2 className="text-sm font-bold text-slate-900">
          User &amp; Role Governance ({users.length})
        </h2>
        <p className="mt-0.5 text-xs text-slate-600">
          Activate or deactivate clinician accounts (self-deactivation is disabled for safety)
        </p>

        {/* Mobile Stacked User Governance Cards */}
        <div className="mt-4 grid grid-cols-1 gap-3 md:hidden">
          {users.map((u) => {
            const isSelf = u.id === currentUser.id;
            return (
              <div
                key={u.id}
                className="rounded-xl border border-slate-200/90 bg-white/85 p-3.5 shadow-2xs"
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <div className="truncate text-xs font-bold text-slate-900">
                      {u.full_name}
                    </div>
                    <div className="truncate font-mono-telemetry text-[11px] text-slate-600">
                      {u.email}
                    </div>
                  </div>
                  <span
                    className={`shrink-0 rounded-md px-2 py-0.5 font-mono-telemetry text-[10px] font-bold uppercase ${
                      u.role === "admin"
                        ? "border border-sky-200 bg-sky-50 text-sky-900"
                        : "border border-teal-200 bg-teal-50 text-teal-900"
                    }`}
                  >
                    {u.role}
                  </span>
                </div>

                <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-700">
                  <span className="truncate">{u.specialization}</span>
                  <span className="font-mono-telemetry font-bold text-slate-900">
                    {u.scan_count} scan{u.scan_count === 1 ? "" : "s"}
                  </span>
                </div>

                <div className="mt-3 flex items-center justify-between gap-2 border-t border-slate-100 pt-2.5">
                  <span
                    className={`rounded-md px-2 py-0.5 text-[11px] font-bold ${
                      u.is_active
                        ? "border border-emerald-200 bg-emerald-50 text-emerald-900"
                        : "border border-rose-200 bg-rose-50 text-rose-900"
                    }`}
                  >
                    {u.is_active ? "Active" : "Deactivated"}
                  </span>

                  <button
                    type="button"
                    disabled={isSelf || togglingUserId === u.id}
                    onClick={() => void handleToggleUser(u)}
                    className={`min-h-[44px] rounded-lg border px-3.5 text-xs font-semibold transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] ${
                      isSelf
                        ? "cursor-not-allowed border-slate-200 bg-slate-100 text-slate-400"
                        : u.is_active
                          ? "cursor-pointer border-rose-200 bg-rose-50 text-rose-900 hover:bg-rose-100"
                          : "cursor-pointer border-emerald-200 bg-emerald-50 text-emerald-900 hover:bg-emerald-100"
                    }`}
                  >
                    {isSelf
                      ? "Current Session"
                      : togglingUserId === u.id
                        ? "Updating..."
                        : u.is_active
                          ? "Deactivate"
                          : "Activate"}
                  </button>
                </div>
              </div>
            );
          })}
        </div>

        {/* Desktop User Governance Table */}
        <div className="mt-4 hidden overflow-x-auto md:block">
          <table className="w-full min-w-[680px] border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 bg-[#F8FAFC] text-slate-600">
                <th className="px-4 py-3 font-semibold">Clinician / Admin</th>
                <th className="px-4 py-3 font-semibold">Role</th>
                <th className="px-4 py-3 font-semibold">Specialization</th>
                <th className="px-4 py-3 text-right font-semibold">Scans</th>
                <th className="px-4 py-3 font-semibold">Status</th>
                <th className="px-4 py-3 text-right font-semibold">Governance</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {users.map((u) => {
                const isSelf = u.id === currentUser.id;
                return (
                  <tr key={u.id} className="hover:bg-slate-50/70">
                    <td className="px-4 py-3">
                      <div className="font-semibold text-slate-900">{u.full_name}</div>
                      <div className="font-mono-telemetry text-[11px] text-slate-600">
                        {u.email}
                      </div>
                    </td>
                    <td className="px-4 py-3">
                      <span
                        className={`rounded-md px-2 py-0.5 font-mono-telemetry text-[11px] font-semibold uppercase ${
                          u.role === "admin"
                            ? "border border-sky-200 bg-sky-50 text-sky-900"
                            : "border border-teal-200 bg-teal-50 text-teal-900"
                        }`}
                      >
                        {u.role}
                      </span>
                    </td>
                    <td className="px-4 py-3 text-slate-700">{u.specialization}</td>
                    <td className="px-4 py-3 text-right font-mono-telemetry font-bold text-slate-900">
                      {u.scan_count}
                    </td>
                    <td className="px-4 py-3">
                      <span
                        className={`rounded-md px-2 py-0.5 text-[11px] font-bold ${
                          u.is_active
                            ? "border border-emerald-200 bg-emerald-50 text-emerald-900"
                            : "border border-rose-200 bg-rose-50 text-rose-900"
                        }`}
                      >
                        {u.is_active ? "Active" : "Deactivated"}
                      </span>
                    </td>
                    <td className="px-4 py-3 text-right">
                      <button
                        type="button"
                        disabled={isSelf || togglingUserId === u.id}
                        title={
                          isSelf
                            ? "Cannot deactivate your own active administrator session"
                            : undefined
                        }
                        onClick={() => void handleToggleUser(u)}
                        className={`min-h-[44px] rounded-lg border px-3.5 text-xs font-semibold transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] ${
                          isSelf
                            ? "cursor-not-allowed border-slate-200 bg-slate-100 text-slate-400"
                            : u.is_active
                              ? "cursor-pointer border-rose-200 bg-rose-50 text-rose-900 hover:bg-rose-100"
                              : "cursor-pointer border-emerald-200 bg-emerald-50 text-emerald-900 hover:bg-emerald-100"
                        }`}
                      >
                        {isSelf
                          ? "Current Session"
                          : togglingUserId === u.id
                            ? "Updating..."
                            : u.is_active
                              ? "Deactivate"
                              : "Activate"}
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Global Scan Audit Ledger */}
      <section
        aria-label="Global Scan Audit Ledger"
        className="glass-panel glass-card-hover rounded-2xl p-5 sm:p-6"
      >
        <h2 className="text-sm font-bold text-slate-900">
          Global Scan Audit Ledger ({auditScans.length})
        </h2>
        <p className="mt-0.5 text-xs text-slate-600">
          System-wide diagnostic feed with uploader attribution and instant inspection
        </p>

        {auditScans.length === 0 ? (
          <p className="mt-4 text-xs text-slate-600">No scans recorded on the platform yet.</p>
        ) : (
          <>
            {/* Mobile Stacked Scan Audit Cards */}
            <div className="mt-4 grid grid-cols-1 gap-3 md:hidden">
              {auditScans.map((scan) => (
                <div
                  key={scan.scan_id}
                  className="rounded-xl border border-slate-200/90 bg-white/85 p-3.5 shadow-2xs"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono-telemetry text-xs font-bold text-slate-900">
                      {scan.scan_id}
                    </span>
                    <span
                      className={`rounded-md px-2 py-0.5 text-[11px] font-bold ${getTumorBadgeClass(
                        scan.predicted_class
                      )}`}
                    >
                      {scan.predicted_class}
                    </span>
                  </div>
                  <div className="mt-1.5 text-xs text-slate-700">
                    <span className="font-semibold text-slate-900">{scan.doctor_name}</span> •{" "}
                    <span>{scan.patient_label}</span>
                  </div>
                  <div className="mt-1 flex flex-wrap items-center justify-between gap-2 text-xs">
                    <span className="font-mono-telemetry font-bold text-slate-900">
                      {scan.confidence.toFixed(2)}%
                    </span>
                    <span className="font-mono-telemetry text-[11px] text-slate-500">
                      {formatClinicalTimestamp(scan.created_at)}
                    </span>
                  </div>
                  <div className="mt-3 flex items-center gap-2 border-t border-slate-100 pt-2.5">
                    <button
                      type="button"
                      onClick={() => onOpenInWorkbench(scan.scan_id)}
                      className="inline-flex min-h-[44px] flex-1 cursor-pointer items-center justify-center gap-1 rounded-lg bg-[#0F766E] px-3 text-xs font-semibold text-white hover:bg-[#115E59]"
                    >
                      <ExternalLink className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>Inspect</span>
                    </button>
                    <button
                      type="button"
                      disabled={downloadingPdfId === scan.scan_id}
                      onClick={() => void handleDownloadPdf(scan.scan_id)}
                      className="inline-flex min-h-[44px] cursor-pointer items-center justify-center gap-1 rounded-lg border border-slate-300 bg-white px-3 text-xs font-semibold text-slate-800 hover:bg-slate-50"
                    >
                      <Download className="h-3.5 w-3.5 text-[#0D9488]" aria-hidden="true" />
                      <span>{downloadingPdfId === scan.scan_id ? "..." : "PDF"}</span>
                    </button>
                  </div>
                </div>
              ))}
            </div>

            {/* Desktop Global Scan Audit Table */}
            <div className="mt-4 hidden overflow-x-auto md:block">
              <table className="w-full min-w-[700px] border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 bg-[#F8FAFC] text-slate-600">
                  <th className="px-4 py-3 font-semibold">Scan ID</th>
                  <th className="px-4 py-3 font-semibold">Uploaded By</th>
                  <th className="px-4 py-3 font-semibold">Patient</th>
                  <th className="px-4 py-3 font-semibold">Diagnosis</th>
                  <th className="px-4 py-3 text-right font-semibold">Confidence</th>
                  <th className="px-4 py-3 font-semibold">Timestamp</th>
                  <th className="px-4 py-3 text-right font-semibold">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {auditScans.map((scan) => (
                  <tr key={scan.scan_id} className="hover:bg-slate-50/70">
                    <td className="px-4 py-3 font-mono-telemetry font-bold text-slate-900">
                      {scan.scan_id}
                    </td>
                    <td className="px-4 py-3">
                      <div className="font-semibold text-slate-900">{scan.doctor_name}</div>
                      <div className="font-mono-telemetry text-[11px] text-slate-600">
                        {scan.doctor_email}
                      </div>
                    </td>
                    <td className="px-4 py-3 text-slate-700">{scan.patient_label}</td>
                    <td className="px-4 py-3">
                      <span
                        className={`rounded-md px-2 py-0.5 font-bold ${getTumorBadgeClass(
                          scan.predicted_class
                        )}`}
                      >
                        {scan.predicted_class}
                      </span>
                    </td>
                    <td className="px-4 py-3 text-right font-mono-telemetry font-bold text-slate-900">
                      {scan.confidence.toFixed(2)}%
                    </td>
                    <td className="px-4 py-3 font-mono-telemetry text-[11px] text-slate-600">
                      {formatClinicalTimestamp(scan.created_at)}
                    </td>
                    <td className="px-4 py-3 text-right">
                      <div className="inline-flex items-center gap-2">
                        <button
                          type="button"
                          onClick={() => onOpenInWorkbench(scan.scan_id)}
                          className="inline-flex min-h-[44px] cursor-pointer items-center gap-1 rounded-lg bg-[#0F766E] px-3 text-xs font-semibold text-white hover:bg-[#115E59]"
                        >
                          <ExternalLink className="h-3.5 w-3.5" aria-hidden="true" />
                          <span>Inspect</span>
                        </button>
                        <button
                          type="button"
                          disabled={downloadingPdfId === scan.scan_id}
                          onClick={() => void handleDownloadPdf(scan.scan_id)}
                          className="inline-flex min-h-[44px] cursor-pointer items-center gap-1 rounded-lg border border-slate-300 bg-white px-3 text-xs font-semibold text-slate-800 hover:bg-slate-50"
                        >
                          <Download className="h-3.5 w-3.5 text-[#0D9488]" aria-hidden="true" />
                          <span>{downloadingPdfId === scan.scan_id ? "..." : "PDF"}</span>
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          </>
        )}
      </section>
    </div>
  );
}

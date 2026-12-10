import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertCircle,
  ArrowUpDown,
  CheckCircle2,
  Cpu,
  Download,
  ExternalLink,
  Flag,
  Gauge,
  HardDrive,
  Loader2,
  RefreshCw,
  Search,
  ShieldCheck,
  Trash2,
  Users,
} from "lucide-react";
import { ApiError, apiClient } from "../lib/api";
import {
  formatClinicalTimestamp,
  getTumorBadgeClass,
  getTumorBarColor,
} from "../lib/clinical";
import type {
  AdminArtifactsStatusResponse,
  AdminOverview,
  AdminUserItem,
  ScanRecord,
  UserResponse,
  UserRole,
} from "../types/api";
import { TiltCard } from "./ui/TiltCard";

interface AdminControlCenterProps {
  currentUser: UserResponse;
  onOpenInWorkbench: (scanId: string) => void;
}

function formatFileSize(bytes: number): string {
  if (bytes <= 0) return "Pending";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function AdminControlCenter({
  currentUser,
  onOpenInWorkbench,
}: AdminControlCenterProps) {
  const [overview, setOverview] = useState<AdminOverview | null>(null);
  const [users, setUsers] = useState<AdminUserItem[]>([]);
  const [flaggedScans, setFlaggedScans] = useState<ScanRecord[]>([]);
  const [auditScans, setAuditScans] = useState<ScanRecord[]>([]);
  const [artifactsStatus, setArtifactsStatus] =
    useState<AdminArtifactsStatusResponse | null>(null);

  const [userSearch, setUserSearch] = useState("");
  const [scanSearch, setScanSearch] = useState("");

  const [isLoading, setIsLoading] = useState(true);
  const [isReloadingArtifacts, setIsReloadingArtifacts] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [statusNotice, setStatusNotice] = useState<string | null>(null);

  const [togglingUserId, setTogglingUserId] = useState<string | null>(null);
  const [updatingRoleUserId, setUpdatingRoleUserId] = useState<string | null>(null);
  const [resolvingScanId, setResolvingScanId] = useState<string | null>(null);
  const [confirmDeleteScanId, setConfirmDeleteScanId] = useState<string | null>(null);
  const [deletingScanId, setDeletingScanId] = useState<string | null>(null);
  const [downloadingPdfId, setDownloadingPdfId] = useState<string | null>(null);

  const loadGovernanceData = useCallback(async () => {
    setIsLoading(true);
    setErrorMessage(null);
    try {
      const [ov, userList, flagged, allScans, artifacts] = await Promise.all([
        apiClient.getAdminOverview(),
        apiClient.getAdminUsers(),
        apiClient.fetchScanHistory({ flagged_only: true, limit: 50 }),
        apiClient.fetchScanHistory({ limit: 100 }),
        apiClient.getAdminArtifacts(),
      ]);
      setOverview(ov);
      setUsers(userList);
      setFlaggedScans(flagged);
      setAuditScans(allScans);
      setArtifactsStatus(artifacts);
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

  const filteredUsers = useMemo(() => {
    const q = userSearch.trim().toLowerCase();
    if (!q) return users;
    return users.filter(
      (u) =>
        u.full_name.toLowerCase().includes(q) ||
        u.email.toLowerCase().includes(q) ||
        u.specialization.toLowerCase().includes(q) ||
        u.role.toLowerCase().includes(q)
    );
  }, [users, userSearch]);

  const filteredAuditScans = useMemo(() => {
    const q = scanSearch.trim().toLowerCase();
    if (!q) return auditScans;
    return auditScans.filter(
      (s) =>
        s.scan_id.toLowerCase().includes(q) ||
        s.scan_code.toLowerCase().includes(q) ||
        s.patient_label.toLowerCase().includes(q) ||
        s.doctor_name.toLowerCase().includes(q) ||
        s.doctor_email.toLowerCase().includes(q) ||
        s.predicted_class.toLowerCase().includes(q)
    );
  }, [auditScans, scanSearch]);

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

  const handleToggleRole = async (target: AdminUserItem) => {
    if (target.id === currentUser.id) return;
    const nextRole: UserRole = target.role === "admin" ? "doctor" : "admin";
    setUpdatingRoleUserId(target.id);
    setErrorMessage(null);
    setStatusNotice(null);

    const prevUsers = users;
    setUsers((prev) =>
      prev.map((u) => (u.id === target.id ? { ...u, role: nextRole } : u))
    );

    try {
      const res = await apiClient.updateAdminUserRole(target.id, nextRole);
      setUsers((prev) =>
        prev.map((u) => (u.id === target.id ? { ...u, role: res.role } : u))
      );
      setStatusNotice(res.message);
      const ov = await apiClient.getAdminOverview();
      setOverview(ov);
    } catch (err) {
      setUsers(prevUsers);
      setErrorMessage(
        err instanceof ApiError ? err.detail : "Failed to update user role."
      );
    } finally {
      setUpdatingRoleUserId(null);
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

  const handleDeleteScan = async (scanId: string) => {
    setDeletingScanId(scanId);
    setErrorMessage(null);
    setStatusNotice(null);
    try {
      const res = await apiClient.deleteAdminScan(scanId);
      setAuditScans((prev) => prev.filter((s) => s.scan_id !== scanId));
      setFlaggedScans((prev) => prev.filter((s) => s.scan_id !== scanId));
      setConfirmDeleteScanId(null);
      setStatusNotice(res.message);
      const [ov, userList] = await Promise.all([
        apiClient.getAdminOverview(),
        apiClient.getAdminUsers(),
      ]);
      setOverview(ov);
      setUsers(userList);
    } catch (err) {
      setErrorMessage(
        err instanceof ApiError ? err.detail : `Failed to delete scan ${scanId}.`
      );
    } finally {
      setDeletingScanId(null);
    }
  };

  const handleReloadArtifacts = async () => {
    setIsReloadingArtifacts(true);
    setErrorMessage(null);
    setStatusNotice(null);
    try {
      const res = await apiClient.reloadAdminArtifacts();
      setArtifactsStatus(res);
      const ov = await apiClient.getAdminOverview();
      setOverview(ov);
      setStatusNotice(
        res.model_loaded
          ? `Model artifacts reloaded in-process (${res.selected_features}/${res.total_features} GWO dims active).`
          : "Artifact directory scanned; model weights remain pending training export."
      );
    } catch (err) {
      setErrorMessage(
        err instanceof ApiError ? err.detail : "Failed to reload model artifacts."
      );
    } finally {
      setIsReloadingArtifacts(false);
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
              <div className="flex flex-wrap items-center gap-2">
                <h1 className="text-lg font-bold text-slate-900">
                  Admin Control Center &amp; Clinical Audit
                </h1>
                <span className="inline-flex items-center gap-1.5 rounded-full border border-sky-200 bg-sky-50 px-2.5 py-0.5 font-mono-telemetry text-[10px] font-bold text-sky-900">
                  <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-[#0284C7]" aria-hidden="true" />
                  RBAC GOVERNED
                </span>
              </div>
              <p className="text-xs text-slate-600">
                System-wide scan oversight, peer-review escalation triage, artifact governance,
                and clinician RBAC management.
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <span className="rounded-md border border-sky-200 bg-sky-50 px-2.5 py-1 font-mono-telemetry text-xs font-semibold text-sky-900">
              ADMIN: {currentUser.email}
            </span>
            <button
              type="button"
              onClick={() => void loadGovernanceData()}
              className="inline-flex min-h-[44px] cursor-pointer items-center gap-1.5 rounded-xl border border-slate-300 bg-white px-3.5 text-xs font-semibold text-slate-800 transition-colors hover:bg-slate-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7]"
            >
              <RefreshCw className="h-3.5 w-3.5 text-[#0D9488]" aria-hidden="true" />
              <span>Refresh Audit</span>
            </button>
          </div>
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
          <TiltCard maxTiltDeg={3.5} className="rounded-2xl">
            <div className="glass-panel glass-card-hover h-full rounded-2xl p-5">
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
          </TiltCard>

          <TiltCard maxTiltDeg={3.5} className="rounded-2xl">
            <div className="glass-panel glass-card-hover h-full rounded-2xl p-5">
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
          </TiltCard>

          <TiltCard maxTiltDeg={3.5} className="rounded-2xl">
            <div className="glass-panel glass-card-hover h-full rounded-2xl p-5">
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
          </TiltCard>

          <TiltCard maxTiltDeg={3.5} className="rounded-2xl">
            <div className="glass-panel glass-card-hover h-full rounded-2xl p-5">
              <div className="flex items-center justify-between text-xs font-semibold text-slate-600">
                <span>IN-PROCESS AI MODEL</span>
                <Cpu className="h-4 w-4 text-[#0F766E]" aria-hidden="true" />
              </div>
              <div className="mt-2 font-mono-telemetry text-xl font-bold text-slate-900">
                {overview.model_loaded ? "Model Live" : "Model Pending"}
              </div>
              <p className="mt-1 font-mono-telemetry text-xs text-slate-600">
                {overview.selected_features}/{overview.total_features} GWO dims
              </p>
            </div>
          </TiltCard>
        </div>
      )}

      {/* Model Artifacts & Benchmark Telemetry Inspection */}
      {artifactsStatus && (
        <section
          aria-label="Model Artifacts and Runtime Inspector"
          className="glass-panel glass-card-hover rounded-2xl p-5 sm:p-6"
        >
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              <HardDrive className="h-4 w-4 text-[#0F766E]" aria-hidden="true" />
              <div>
                <h2 className="text-sm font-bold text-slate-900">
                  Model Artifacts &amp; In-Process Runtime Status
                </h2>
                <p className="text-xs text-slate-600">
                  Verifies exported weights in <code className="font-mono-telemetry">{artifactsStatus.artifacts_dir}/</code> alongside local PNG disk persistence.
                </p>
              </div>
            </div>

            <button
              type="button"
              disabled={isReloadingArtifacts}
              onClick={() => void handleReloadArtifacts()}
              className="inline-flex min-h-[44px] cursor-pointer items-center gap-2 rounded-xl bg-slate-900 px-4 text-xs font-semibold text-white transition-colors hover:bg-slate-800 disabled:opacity-60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7]"
            >
              {isReloadingArtifacts ? (
                <Loader2 className="h-4 w-4 animate-spin text-[#2DD4BF]" aria-hidden="true" />
              ) : (
                <RefreshCw className="h-4 w-4 text-[#2DD4BF]" aria-hidden="true" />
              )}
              <span>{isReloadingArtifacts ? "Reloading..." : "Reload Model Artifacts"}</span>
            </button>
          </div>

          <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
            {artifactsStatus.files.map((item) => (
              <div
                key={item.filename}
                className="rounded-xl border border-slate-200/90 bg-[#F8FAFC] p-3.5"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="truncate font-mono-telemetry text-xs font-bold text-slate-900">
                    {item.filename}
                  </span>
                  <span
                    className={`shrink-0 rounded px-2 py-0.5 font-mono-telemetry text-[10px] font-bold uppercase ${
                      item.exists
                        ? "border border-emerald-200 bg-emerald-50 text-emerald-900"
                        : "border border-amber-200 bg-amber-50 text-amber-900"
                    }`}
                  >
                    {item.exists ? "Ready" : "Pending"}
                  </span>
                </div>
                <div className="mt-1.5 font-mono-telemetry text-xs text-slate-600">
                  {item.exists ? formatFileSize(item.size_bytes) : "Awaiting training/train.py"}
                </div>
              </div>
            ))}
          </div>
        </section>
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

      {/* User & Role Governance Table / Mobile Cards */}
      <section
        aria-label="User and Role Governance"
        className="glass-panel glass-card-hover rounded-2xl p-5 sm:p-6"
      >
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h2 className="text-sm font-bold text-slate-900">
              User &amp; Role Governance ({filteredUsers.length}/{users.length})
            </h2>
            <p className="mt-0.5 text-xs text-slate-600">
              Promote/demote roles and activate or deactivate clinician accounts (self-lockout disabled)
            </p>
          </div>

          <div className="relative w-full sm:max-w-xs">
            <Search
              className="pointer-events-none absolute top-1/2 left-3.5 h-4 w-4 -translate-y-1/2 text-slate-400"
              aria-hidden="true"
            />
            <label htmlFor="admin-user-search" className="sr-only">
              Search users by name, email, role, or specialization
            </label>
            <input
              id="admin-user-search"
              type="search"
              value={userSearch}
              onChange={(e) => setUserSearch(e.target.value)}
              placeholder="Filter clinicians or roles..."
              className="min-h-[44px] w-full rounded-xl border border-slate-300 bg-[#F8FAFC] pr-3.5 pl-10 text-xs text-slate-900 placeholder:text-slate-400 focus:border-[#0284C7] focus:bg-white focus:outline-none focus:ring-2 focus:ring-[#0284C7]/25"
            />
          </div>
        </div>

        {/* Mobile Stacked User Governance Cards */}
        <div className="mt-4 grid grid-cols-1 gap-3 md:hidden">
          {filteredUsers.map((u) => {
            const isSelf = u.id === currentUser.id;
            const roleLabel = u.role === "admin" ? "Demote Doctor" : "Promote Admin";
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

                <div className="mt-3 flex flex-wrap items-center gap-2 border-t border-slate-100 pt-2.5">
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
                    disabled={isSelf || updatingRoleUserId === u.id}
                    onClick={() => void handleToggleRole(u)}
                    className={`inline-flex min-h-[44px] flex-1 items-center justify-center gap-1 rounded-lg border px-3 text-xs font-semibold transition-colors ${
                      isSelf
                        ? "cursor-not-allowed border-slate-200 bg-slate-100 text-slate-400"
                        : "cursor-pointer border-sky-200 bg-sky-50 text-sky-950 hover:bg-sky-100"
                    }`}
                  >
                    <ArrowUpDown className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>{isSelf ? "Self Protected" : roleLabel}</span>
                  </button>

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
          <table className="w-full min-w-[760px] border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 bg-[#F8FAFC] text-slate-600">
                <th className="px-4 py-3 font-semibold">Clinician / Admin</th>
                <th className="px-4 py-3 font-semibold">Auth / Role</th>
                <th className="px-4 py-3 font-semibold">Specialization</th>
                <th className="px-4 py-3 text-right font-semibold">Scans</th>
                <th className="px-4 py-3 font-semibold">Status</th>
                <th className="px-4 py-3 text-right font-semibold">Governance</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {filteredUsers.map((u) => {
                const isSelf = u.id === currentUser.id;
                const roleLabel = u.role === "admin" ? "Demote Doctor" : "Promote Admin";
                return (
                  <tr key={u.id} className="hover:bg-slate-50/70">
                    <td className="px-4 py-3">
                      <div className="font-semibold text-slate-900">{u.full_name}</div>
                      <div className="font-mono-telemetry text-[11px] text-slate-600">
                        {u.email}
                      </div>
                    </td>
                    <td className="px-4 py-3">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span
                          className={`rounded-md px-2 py-0.5 font-mono-telemetry text-[11px] font-semibold uppercase ${
                            u.role === "admin"
                              ? "border border-sky-200 bg-sky-50 text-sky-900"
                              : "border border-teal-200 bg-teal-50 text-teal-900"
                          }`}
                        >
                          {u.role}
                        </span>
                        <span className="rounded border border-slate-200 bg-slate-50 px-1.5 py-0.5 text-[10px] font-medium text-slate-600">
                          {u.auth_provider === "google" ? "Google" : "Local"}
                        </span>
                      </div>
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
                      <div className="inline-flex items-center gap-2">
                        <button
                          type="button"
                          disabled={isSelf || updatingRoleUserId === u.id}
                          title={
                            isSelf
                              ? "Cannot demote your own active administrator session"
                              : undefined
                          }
                          onClick={() => void handleToggleRole(u)}
                          className={`inline-flex min-h-[44px] items-center gap-1 rounded-lg border px-3 text-xs font-semibold transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] ${
                            isSelf
                              ? "cursor-not-allowed border-slate-200 bg-slate-100 text-slate-400"
                              : "cursor-pointer border-sky-200 bg-sky-50 text-sky-950 hover:bg-sky-100"
                          }`}
                        >
                          <ArrowUpDown className="h-3.5 w-3.5" aria-hidden="true" />
                          <span>
                            {updatingRoleUserId === u.id ? "Saving..." : roleLabel}
                          </span>
                        </button>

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
                      </div>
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
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h2 className="text-sm font-bold text-slate-900">
              Global Scan Audit Ledger ({filteredAuditScans.length}/{auditScans.length})
            </h2>
            <p className="mt-0.5 text-xs text-slate-600">
              System-wide diagnostic feed with inspection, PDF export, and MongoDB + local disk cleanup
            </p>
          </div>

          <div className="relative w-full sm:max-w-xs">
            <Search
              className="pointer-events-none absolute top-1/2 left-3.5 h-4 w-4 -translate-y-1/2 text-slate-400"
              aria-hidden="true"
            />
            <label htmlFor="admin-scan-search" className="sr-only">
              Search audit scans by Scan ID, patient, clinician, or diagnosis
            </label>
            <input
              id="admin-scan-search"
              type="search"
              value={scanSearch}
              onChange={(e) => setScanSearch(e.target.value)}
              placeholder="Search Scan ID, patient, or clinician..."
              className="min-h-[44px] w-full rounded-xl border border-slate-300 bg-[#F8FAFC] pr-3.5 pl-10 text-xs text-slate-900 placeholder:text-slate-400 focus:border-[#0284C7] focus:bg-white focus:outline-none focus:ring-2 focus:ring-[#0284C7]/25"
            />
          </div>
        </div>

        {filteredAuditScans.length === 0 ? (
          <p className="mt-4 text-xs text-slate-600">No matching scans recorded on the platform.</p>
        ) : (
          <>
            {/* Mobile Stacked Scan Audit Cards */}
            <div className="mt-4 grid grid-cols-1 gap-3 md:hidden">
              {filteredAuditScans.map((scan) => {
                const isConfirming = confirmDeleteScanId === scan.scan_id;
                return (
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
                    <div className="mt-3 flex flex-wrap items-center gap-2 border-t border-slate-100 pt-2.5">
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

                      {isConfirming ? (
                        <button
                          type="button"
                          disabled={deletingScanId === scan.scan_id}
                          onClick={() => void handleDeleteScan(scan.scan_id)}
                          aria-label={`Confirm delete scan ${scan.scan_id}`}
                          className="inline-flex min-h-[44px] cursor-pointer items-center justify-center gap-1 rounded-lg bg-rose-600 px-3 text-xs font-semibold text-white hover:bg-rose-700"
                        >
                          <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                          <span>{deletingScanId === scan.scan_id ? "..." : "Confirm"}</span>
                        </button>
                      ) : (
                        <button
                          type="button"
                          onClick={() => setConfirmDeleteScanId(scan.scan_id)}
                          aria-label={`Delete scan ${scan.scan_id}`}
                          className="inline-flex min-h-[44px] min-w-[44px] cursor-pointer items-center justify-center rounded-lg border border-rose-200 bg-rose-50 px-3 text-xs font-semibold text-rose-700 hover:bg-rose-100"
                        >
                          <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                        </button>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>

            {/* Desktop Global Scan Audit Table */}
            <div className="mt-4 hidden overflow-x-auto md:block">
              <table className="w-full min-w-[760px] border-collapse text-left text-xs">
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
                  {filteredAuditScans.map((scan) => {
                    const isConfirming = confirmDeleteScanId === scan.scan_id;
                    return (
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
                            {isConfirming ? (
                              <>
                                <button
                                  type="button"
                                  disabled={deletingScanId === scan.scan_id}
                                  onClick={() => void handleDeleteScan(scan.scan_id)}
                                  aria-label={`Confirm delete scan ${scan.scan_id}`}
                                  className="inline-flex min-h-[44px] cursor-pointer items-center gap-1 rounded-lg bg-rose-600 px-3 text-xs font-semibold text-white hover:bg-rose-700"
                                >
                                  <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                                  <span>
                                    {deletingScanId === scan.scan_id ? "Deleting..." : "Confirm Delete"}
                                  </span>
                                </button>
                                <button
                                  type="button"
                                  onClick={() => setConfirmDeleteScanId(null)}
                                  className="inline-flex min-h-[44px] cursor-pointer items-center rounded-lg border border-slate-300 bg-white px-3 text-xs font-semibold text-slate-700 hover:bg-slate-50"
                                >
                                  Cancel
                                </button>
                              </>
                            ) : (
                              <button
                                type="button"
                                onClick={() => setConfirmDeleteScanId(scan.scan_id)}
                                aria-label={`Delete scan ${scan.scan_id}`}
                                className="inline-flex min-h-[44px] cursor-pointer items-center gap-1 rounded-lg border border-rose-200 bg-rose-50 px-3 text-xs font-semibold text-rose-700 hover:bg-rose-100"
                              >
                                <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                                <span>Delete</span>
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
          </>
        )}
      </section>
    </div>
  );
}

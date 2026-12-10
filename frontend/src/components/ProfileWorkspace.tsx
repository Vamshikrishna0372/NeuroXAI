import React, { useEffect, useState } from "react";
import {
  Activity,
  AlertCircle,
  BadgeCheck,
  Calendar,
  CheckCircle2,
  ExternalLink,
  Flag,
  Gauge,
  KeyRound,
  Loader2,
  Lock,
  Save,
  Shield,
  ShieldCheck,
} from "lucide-react";
import { ApiError, apiClient } from "../lib/api";
import { formatClinicalTimestamp, isTumorDetected } from "../lib/clinical";
import type { ScanRecord, UserResponse } from "../types/api";
import { getInitials } from "./SidebarRail";
import { TiltCard } from "./ui/TiltCard";

interface ProfileWorkspaceProps {
  user: UserResponse;
  onProfileUpdated: (updatedUser: UserResponse) => void;
}

export function ProfileWorkspace({ user, onProfileUpdated }: ProfileWorkspaceProps) {
  const [fullName, setFullName] = useState(user.full_name);
  const [specialization, setSpecialization] = useState(user.specialization);
  const [profileSaving, setProfileSaving] = useState(false);
  const [profileMessage, setProfileMessage] = useState<{
    type: "success" | "error";
    text: string;
  } | null>(null);

  const [currentPassword, setCurrentPassword] = useState("");
  const [newPassword, setNewPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [passwordSaving, setPasswordSaving] = useState(false);
  const [passwordMessage, setPasswordMessage] = useState<{
    type: "success" | "error";
    text: string;
  } | null>(null);

  const [scans, setScans] = useState<ScanRecord[]>([]);
  const [loadingStats, setLoadingStats] = useState(true);

  useEffect(() => {
    setFullName(user.full_name);
    setSpecialization(user.specialization);
  }, [user.id, user.full_name, user.specialization]);

  useEffect(() => {
    let active = true;
    const loadPersonalActivity = async () => {
      setLoadingStats(true);
      try {
        const records = await apiClient.getHistory({ limit: 500 });
        if (!active) return;
        const ownRecords =
          user.role === "admin"
            ? records.filter((r) => r.user_id === user.id || r.doctor_email === user.email)
            : records;
        setScans(ownRecords.length > 0 || user.role !== "admin" ? ownRecords : records);
      } catch {
        if (active) setScans([]);
      } finally {
        if (active) setLoadingStats(false);
      }
    };
    void loadPersonalActivity();
    return () => {
      active = false;
    };
  }, [user.id, user.email, user.role]);

  const totalScans = scans.length;
  const tumorPositiveCount = scans.filter((s) => isTumorDetected(s.predicted_class)).length;
  const clearCount = totalScans - tumorPositiveCount;
  const avgConfidence =
    totalScans > 0
      ? scans.reduce((acc, item) => acc + item.confidence, 0) / totalScans
      : 0;
  const escalatedCount = scans.filter((s) => Boolean(s.peer_review_flagged)).length;

  const isGoogleAccount = user.auth_provider === "google";

  const handleSaveProfile = async (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    setProfileMessage(null);
    if (fullName.trim().length < 2) {
      setProfileMessage({
        type: "error",
        text: "Full name must be at least 2 characters.",
      });
      return;
    }

    setProfileSaving(true);
    try {
      const updated = await apiClient.updateUserProfile({
        full_name: fullName.trim(),
        specialization: specialization.trim() || "Neuroradiology",
      });
      onProfileUpdated(updated);
      setProfileMessage({
        type: "success",
        text: "Clinician profile updated in MongoDB.",
      });
    } catch (err) {
      setProfileMessage({
        type: "error",
        text: err instanceof ApiError ? err.detail : "Failed to update profile.",
      });
    } finally {
      setProfileSaving(false);
    }
  };

  const handleChangePassword = async (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    setPasswordMessage(null);

    if (newPassword.length < 8) {
      setPasswordMessage({
        type: "error",
        text: "New password must be at least 8 characters.",
      });
      return;
    }
    if (newPassword !== confirmPassword) {
      setPasswordMessage({
        type: "error",
        text: "New password and confirmation do not match.",
      });
      return;
    }

    setPasswordSaving(true);
    try {
      const res = await apiClient.changeUserPassword({
        current_password: currentPassword,
        new_password: newPassword,
      });
      setCurrentPassword("");
      setNewPassword("");
      setConfirmPassword("");
      setPasswordMessage({
        type: "success",
        text: res.message,
      });
    } catch (err) {
      setPasswordMessage({
        type: "error",
        text: err instanceof ApiError ? err.detail : "Failed to update password.",
      });
    } finally {
      setPasswordSaving(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Identity & Credential Hero Card */}
      <section
        aria-label="Clinician Identity and Credentials"
        className="glass-panel glass-card-hover rounded-2xl p-6"
      >
        <div className="flex flex-col gap-5 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex items-center gap-4">
            <div className="flex h-16 w-16 shrink-0 items-center justify-center rounded-2xl bg-slate-900 font-mono-telemetry text-xl font-bold text-[#2DD4BF] shadow-sm">
              {getInitials(user.full_name)}
            </div>
            <div className="min-w-0">
              <h1 className="truncate text-xl font-bold text-slate-900">
                {user.full_name}
              </h1>
              <p className="mt-0.5 truncate font-mono-telemetry text-xs text-slate-600">
                {user.email}
              </p>
              <p className="mt-1 text-xs font-medium text-slate-700">
                {user.specialization}
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <span
              className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 font-mono-telemetry text-xs font-bold uppercase ${
                user.role === "admin"
                  ? "border-sky-200 bg-sky-50 text-sky-900"
                  : "border-teal-200 bg-teal-50 text-teal-900"
              }`}
            >
              <Shield className="h-3.5 w-3.5" aria-hidden="true" />
              <span>{user.role}</span>
            </span>

            <span className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-[#F8FAFC] px-3 py-1.5 text-xs font-semibold text-slate-800">
              <BadgeCheck className="h-3.5 w-3.5 text-[#0284C7]" aria-hidden="true" />
              <span>{isGoogleAccount ? "Google OAuth" : "Local Credentials"}</span>
            </span>

            <span
              className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-semibold ${
                user.is_active
                  ? "border-emerald-200 bg-emerald-50 text-emerald-900"
                  : "border-rose-200 bg-rose-50 text-rose-900"
              }`}
            >
              <span>{user.is_active ? "Active Account" : "Deactivated"}</span>
            </span>
          </div>
        </div>

        <div className="mt-4 flex flex-wrap items-center gap-4 border-t border-slate-200/75 pt-3 text-xs text-slate-600">
          <span className="inline-flex items-center gap-1.5">
            <Calendar className="h-3.5 w-3.5 text-[#0D9488]" aria-hidden="true" />
            <span>Registered: {formatClinicalTimestamp(user.created_at)}</span>
          </span>
          <span className="font-mono-telemetry text-[11px] text-slate-500">
            USER ID: {user.id}
          </span>
        </div>
      </section>

      {/* Personal Clinical Activity Telemetry */}
      <section aria-label="Personal Clinical Activity Telemetry">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2.5">
            <h2 className="text-sm font-bold text-slate-900">
              Personal Clinical Activity Telemetry
            </h2>
            <span className="inline-flex items-center gap-1.5 rounded-full border border-teal-200 bg-teal-50/90 px-2.5 py-0.5 font-mono-telemetry text-[10px] font-bold text-[#0F766E]">
              <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-[#0D9488]" aria-hidden="true" />
              LIVE ATLAS SYNC
            </span>
          </div>
          {loadingStats && (
            <span className="inline-flex items-center gap-1.5 text-xs text-slate-600">
              <Loader2 className="h-3.5 w-3.5 animate-spin text-[#0D9488]" aria-hidden="true" />
              <span>Syncing MongoDB stats...</span>
            </span>
          )}
        </div>

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
          <TiltCard maxTiltDeg={3.5} className="rounded-2xl">
            <div className="glass-panel glass-card-hover h-full rounded-2xl p-5">
              <div className="flex items-center justify-between text-xs font-semibold text-slate-600">
                <span>SCANS ANALYZED</span>
                <Activity className="h-4 w-4 text-[#0D9488]" aria-hidden="true" />
              </div>
              <div className="mt-2 font-mono-telemetry text-2xl font-bold text-slate-900">
                {totalScans}
              </div>
              <p className="mt-1 text-xs text-slate-600">
                Persisted in MongoDB scans collection
              </p>
            </div>
          </TiltCard>

          <TiltCard maxTiltDeg={3.5} className="rounded-2xl">
            <div className="glass-panel glass-card-hover h-full rounded-2xl p-5">
              <div className="flex items-center justify-between text-xs font-semibold text-slate-600">
                <span>TUMOR VS. CLEAR</span>
                <ShieldCheck className="h-4 w-4 text-[#0284C7]" aria-hidden="true" />
              </div>
              <div className="mt-2 font-mono-telemetry text-2xl font-bold text-slate-900">
                {tumorPositiveCount} / {clearCount}
              </div>
              <p className="mt-1 text-xs text-slate-600">
                Tumor-positive vs. No-Tumor studies
              </p>
            </div>
          </TiltCard>

          <TiltCard maxTiltDeg={3.5} className="rounded-2xl">
            <div className="glass-panel glass-card-hover h-full rounded-2xl p-5">
              <div className="flex items-center justify-between text-xs font-semibold text-slate-600">
                <span>AVG CONFIDENCE</span>
                <Gauge className="h-4 w-4 text-[#0F766E]" aria-hidden="true" />
              </div>
              <div className="mt-2 font-mono-telemetry text-2xl font-bold text-slate-900">
                {avgConfidence.toFixed(2)}%
              </div>
              <p className="mt-1 text-xs text-slate-600">
                Mean Hybrid + GWO certainty
              </p>
            </div>
          </TiltCard>

          <TiltCard maxTiltDeg={3.5} className="rounded-2xl">
            <div className="glass-panel glass-card-hover h-full rounded-2xl p-5">
              <div className="flex items-center justify-between text-xs font-semibold text-slate-600">
                <span>PEER-REVIEW FLAGS</span>
                <Flag className="h-4 w-4 text-amber-700" aria-hidden="true" />
              </div>
              <div className="mt-2 font-mono-telemetry text-2xl font-bold text-slate-900">
                {escalatedCount}
              </div>
              <p className="mt-1 text-xs text-slate-600">
                Active diagnostic escalations
              </p>
            </div>
          </TiltCard>
        </div>
      </section>

      {/* Profile Attribution + Password Security Forms */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* Card 1: Profile Details */}
        <section
          aria-label="Clinical Attribution Profile Form"
          className="glass-panel glass-card-hover rounded-2xl p-6 lg:col-span-6"
        >
          <h2 className="text-base font-bold text-slate-900">
            Clinical Attribution Profile
          </h2>
          <p className="mt-1 text-xs text-slate-600">
            Updates persist in MongoDB and appear on exported ReportLab clinical PDF reports.
          </p>

          <form onSubmit={handleSaveProfile} className="mt-5 space-y-4">
            <div>
              <label
                htmlFor="profile-full-name"
                className="block text-xs font-semibold text-slate-800"
              >
                Full Name
              </label>
              <input
                id="profile-full-name"
                type="text"
                required
                minLength={2}
                value={fullName}
                onChange={(e) => {
                  setFullName(e.target.value);
                  setProfileMessage(null);
                }}
                className="mt-1.5 min-h-[44px] w-full rounded-xl border border-slate-300 bg-[#F8FAFC] px-3.5 text-sm text-slate-900 focus:border-[#0284C7] focus:bg-white focus:outline-none focus:ring-2 focus:ring-[#0284C7]/25"
              />
            </div>

            <div>
              <label
                htmlFor="profile-specialization"
                className="block text-xs font-semibold text-slate-800"
              >
                Clinical Specialization
              </label>
              <input
                id="profile-specialization"
                type="text"
                minLength={2}
                value={specialization}
                onChange={(e) => {
                  setSpecialization(e.target.value);
                  setProfileMessage(null);
                }}
                className="mt-1.5 min-h-[44px] w-full rounded-xl border border-slate-300 bg-[#F8FAFC] px-3.5 text-sm text-slate-900 focus:border-[#0284C7] focus:bg-white focus:outline-none focus:ring-2 focus:ring-[#0284C7]/25"
              />
            </div>

            {profileMessage && (
              <div
                role={profileMessage.type === "error" ? "alert" : "status"}
                className={`flex items-center gap-2 rounded-xl border px-3.5 py-2.5 text-xs font-medium ${
                  profileMessage.type === "success"
                    ? "border-emerald-200 bg-emerald-50 text-emerald-900"
                    : "border-rose-200 bg-rose-50 text-rose-900"
                }`}
              >
                {profileMessage.type === "success" ? (
                  <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-700" aria-hidden="true" />
                ) : (
                  <AlertCircle className="h-4 w-4 shrink-0 text-rose-700" aria-hidden="true" />
                )}
                <span>{profileMessage.text}</span>
              </div>
            )}

            <button
              type="submit"
              disabled={profileSaving}
              className="inline-flex min-h-[44px] cursor-pointer items-center gap-2 rounded-xl bg-[#0F766E] px-5 text-xs font-semibold text-white transition-colors hover:bg-[#115E59] disabled:opacity-60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7]"
            >
              <Save className="h-4 w-4" aria-hidden="true" />
              <span>{profileSaving ? "Saving Profile..." : "Save Profile Changes"}</span>
            </button>
          </form>
        </section>

        {/* Card 2: Security & Authentication Governance */}
        <section
          aria-label={isGoogleAccount ? "Google OAuth Managed Security" : "Password Security Management"}
          className="glass-panel glass-card-hover rounded-2xl p-6 lg:col-span-6"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              {isGoogleAccount ? (
                <ShieldCheck className="h-4 w-4 text-[#0284C7]" aria-hidden="true" />
              ) : (
                <KeyRound className="h-4 w-4 text-[#0284C7]" aria-hidden="true" />
              )}
              <h2 className="text-base font-bold text-slate-900">
                {isGoogleAccount
                  ? "Google Workspace / OAuth Managed Security"
                  : "Account Password & Security"}
              </h2>
            </div>

            {isGoogleAccount && (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-sky-200 bg-sky-50 px-2.5 py-0.5 font-mono-telemetry text-[10px] font-bold text-sky-900">
                <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-[#0284C7]" aria-hidden="true" />
                SSO PROTECTED
              </span>
            )}
          </div>

          <p className="mt-1 text-xs text-slate-600">
            {isGoogleAccount
              ? "Identity verification and credential custody are enforced cryptographically via Google OAuth 2.0."
              : "Update your local NeuroXAI login password using bcrypt verification."}
          </p>

          {isGoogleAccount ? (
            <div className="mt-5 space-y-4">
              {/* Verified Google Identity Badge */}
              <div className="rounded-xl border border-sky-200/90 bg-sky-50/80 p-4 text-xs leading-relaxed text-sky-950">
                <div className="flex items-start gap-2.5">
                  <BadgeCheck className="mt-0.5 h-4 w-4 shrink-0 text-[#0284C7]" aria-hidden="true" />
                  <div>
                    <strong className="block font-bold text-slate-900">
                      Authenticated via Google OAuth 2.0 — Password &amp; 2-Step Verification Managed by Google Account
                    </strong>
                    <p className="mt-1 text-slate-700">
                      NeuroXAI does not store a local password hash for Google federated sessions.
                      Password changes, passkeys, and multi-factor verification are governed centrally
                      in your Google Account security settings.
                    </p>
                  </div>
                </div>
              </div>

              {/* Session & Identity Protection Telemetry */}
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                <div className="rounded-xl border border-slate-200 bg-[#F8FAFC] p-3">
                  <div className="font-mono-telemetry text-[10px] font-bold uppercase text-slate-500">
                    Verified Email
                  </div>
                  <div className="mt-1 truncate font-mono-telemetry text-xs font-semibold text-slate-900">
                    {user.email}
                  </div>
                </div>

                <div className="rounded-xl border border-slate-200 bg-[#F8FAFC] p-3">
                  <div className="font-mono-telemetry text-[10px] font-bold uppercase text-slate-500">
                    JWT Protection
                  </div>
                  <div className="mt-1 flex items-center gap-1.5 font-mono-telemetry text-xs font-semibold text-[#0F766E]">
                    <span className="h-2 w-2 animate-pulse rounded-full bg-[#0D9488]" aria-hidden="true" />
                    <span>HS256 Bearer Active</span>
                  </div>
                </div>

                <div className="rounded-xl border border-slate-200 bg-[#F8FAFC] p-3">
                  <div className="font-mono-telemetry text-[10px] font-bold uppercase text-slate-500">
                    RBAC Role Lock
                  </div>
                  <div className="mt-1 flex items-center gap-1.5 font-mono-telemetry text-xs font-bold uppercase text-slate-900">
                    <Lock className="h-3.5 w-3.5 text-[#0284C7]" aria-hidden="true" />
                    <span>{user.role}</span>
                  </div>
                </div>
              </div>

              <a
                href="https://myaccount.google.com/security"
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex min-h-[44px] items-center gap-2 rounded-xl border border-sky-200 bg-white px-4 text-xs font-semibold text-sky-950 transition-colors hover:border-sky-300 hover:bg-sky-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7]"
              >
                <span>Open Google Account Security</span>
                <ExternalLink className="h-3.5 w-3.5 text-[#0284C7]" aria-hidden="true" />
              </a>
            </div>
          ) : (
            <form onSubmit={handleChangePassword} className="mt-5 space-y-4">
              <div>
                <label
                  htmlFor="profile-current-password"
                  className="block text-xs font-semibold text-slate-800"
                >
                  Current Password
                </label>
                <input
                  id="profile-current-password"
                  type="password"
                  required
                  value={currentPassword}
                  onChange={(e) => {
                    setCurrentPassword(e.target.value);
                    setPasswordMessage(null);
                  }}
                  className="mt-1.5 min-h-[44px] w-full rounded-xl border border-slate-300 bg-[#F8FAFC] px-3.5 text-sm text-slate-900 focus:border-[#0284C7] focus:bg-white focus:outline-none focus:ring-2 focus:ring-[#0284C7]/25"
                />
              </div>

              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <div>
                  <label
                    htmlFor="profile-new-password"
                    className="block text-xs font-semibold text-slate-800"
                  >
                    New Password (min 8 chars)
                  </label>
                  <input
                    id="profile-new-password"
                    type="password"
                    required
                    minLength={8}
                    value={newPassword}
                    onChange={(e) => {
                      setNewPassword(e.target.value);
                      setPasswordMessage(null);
                    }}
                    className="mt-1.5 min-h-[44px] w-full rounded-xl border border-slate-300 bg-[#F8FAFC] px-3.5 text-sm text-slate-900 focus:border-[#0284C7] focus:bg-white focus:outline-none focus:ring-2 focus:ring-[#0284C7]/25"
                  />
                </div>

                <div>
                  <label
                    htmlFor="profile-confirm-password"
                    className="block text-xs font-semibold text-slate-800"
                  >
                    Confirm New Password
                  </label>
                  <input
                    id="profile-confirm-password"
                    type="password"
                    required
                    minLength={8}
                    value={confirmPassword}
                    onChange={(e) => {
                      setConfirmPassword(e.target.value);
                      setPasswordMessage(null);
                    }}
                    className="mt-1.5 min-h-[44px] w-full rounded-xl border border-slate-300 bg-[#F8FAFC] px-3.5 text-sm text-slate-900 focus:border-[#0284C7] focus:bg-white focus:outline-none focus:ring-2 focus:ring-[#0284C7]/25"
                  />
                </div>
              </div>

              {passwordMessage && (
                <div
                  role={passwordMessage.type === "error" ? "alert" : "status"}
                  className={`flex items-center gap-2 rounded-xl border px-3.5 py-2.5 text-xs font-medium ${
                    passwordMessage.type === "success"
                      ? "border-emerald-200 bg-emerald-50 text-emerald-900"
                      : "border-rose-200 bg-rose-50 text-rose-900"
                  }`}
                >
                  {passwordMessage.type === "success" ? (
                    <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-700" aria-hidden="true" />
                  ) : (
                    <AlertCircle className="h-4 w-4 shrink-0 text-rose-700" aria-hidden="true" />
                  )}
                  <span>{passwordMessage.text}</span>
                </div>
              )}

              <button
                type="submit"
                disabled={passwordSaving}
                className="inline-flex min-h-[44px] cursor-pointer items-center gap-2 rounded-xl border border-slate-300 bg-white px-5 text-xs font-semibold text-slate-900 transition-colors hover:bg-slate-50 disabled:opacity-60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7]"
              >
                <KeyRound className="h-4 w-4 text-[#0284C7]" aria-hidden="true" />
                <span>{passwordSaving ? "Updating Password..." : "Update Password"}</span>
              </button>
            </form>
          )}
        </section>
      </div>
    </div>
  );
}

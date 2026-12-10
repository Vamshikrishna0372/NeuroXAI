import React, { useEffect, useState } from "react";
import { AnimatePresence, motion, useReducedMotion } from "framer-motion";
import {
  BarChart3,
  Database,
  GitCompareArrows,
  History,
  LogOut,
  PanelLeftClose,
  PanelLeftOpen,
  ShieldCheck,
  Stethoscope,
  UserCog,
  X,
} from "lucide-react";
import { apiClient, subscribeServerWakeState } from "../lib/api";
import type { HealthStatus, UserResponse, WorkspaceTab } from "../types/api";

interface SidebarRailProps {
  user: UserResponse;
  activeTab: WorkspaceTab;
  collapsed: boolean;
  mobileOpen: boolean;
  onToggleCollapse: () => void;
  onCloseMobile: () => void;
  onSelectTab: (tab: WorkspaceTab) => void;
  onLogout: () => void;
}

interface SidebarNavItem {
  id: WorkspaceTab;
  label: string;
  shortLabel: string;
  icon: React.ComponentType<{ className?: string }>;
  adminOnly?: boolean;
}

const SIDEBAR_ITEMS: SidebarNavItem[] = [
  { id: "workbench", label: "Diagnosis Workbench", shortLabel: "Workbench", icon: Stethoscope },
  { id: "longitudinal", label: "Longitudinal Compare", shortLabel: "Compare", icon: GitCompareArrows },
  { id: "history", label: "Scan History", shortLabel: "History", icon: History },
  { id: "benchmarks", label: "Model Benchmarks", shortLabel: "Benchmarks", icon: BarChart3 },
  { id: "admin", label: "Admin Control", shortLabel: "Admin", icon: ShieldCheck, adminOnly: true },
  { id: "profile", label: "Profile & Security", shortLabel: "Profile", icon: UserCog },
];

export function getInitials(fullName: string): string {
  const parts = fullName.trim().split(/\s+/).filter(Boolean);
  if (parts.length === 0) return "NX";
  if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
  return `${parts[0][0]}${parts[parts.length - 1][0]}`.toUpperCase();
}

function NeuroXaiEmblem() {
  return (
    <svg
      viewBox="0 0 36 36"
      className="h-9 w-9 shrink-0 rounded-xl bg-slate-900 p-1.5 shadow-sm"
      role="img"
      aria-label="NeuroXAI Neural Emblem"
    >
      <path
        d="M17.2 7.5C12.2 7.5 8.5 11.4 8.5 16.5c0 2.6.9 4.9 2.3 6.6.7.9 1.1 2 1.2 3.1.1 1.4 1.2 2.3 2.6 2.3h2.6V7.5Z"
        fill="rgba(45, 212, 191, 0.22)"
        stroke="#2DD4BF"
        strokeWidth="1.6"
        strokeLinejoin="round"
      />
      <path
        d="M18.8 7.5c5 0 8.7 3.9 8.7 9 0 2.6-.9 4.9-2.3 6.6-.7.9-1.1 2-1.2 3.1-.1 1.4-1.2 2.3-2.6 2.3h-2.6V7.5Z"
        fill="rgba(56, 189, 248, 0.22)"
        stroke="#38BDF8"
        strokeWidth="1.6"
        strokeLinejoin="round"
      />
      <circle cx="13.5" cy="14.8" r="1.7" fill="#2DD4BF" />
      <circle cx="22.5" cy="14.8" r="1.7" fill="#38BDF8" />
      <circle cx="18" cy="19.8" r="1.9" fill="#FFFFFF" />
    </svg>
  );
}

export function SidebarRail({
  user,
  activeTab,
  collapsed,
  mobileOpen,
  onToggleCollapse,
  onCloseMobile,
  onSelectTab,
  onLogout,
}: SidebarRailProps) {
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [healthOffline, setHealthOffline] = useState(false);
  const [serverWaking, setServerWaking] = useState(false);
  const shouldReduceMotion = useReducedMotion();

  useEffect(() => {
    return subscribeServerWakeState((state) => {
      setServerWaking(state.status === "waking");
    });
  }, []);

  useEffect(() => {
    let mounted = true;

    const checkHealth = async () => {
      try {
        const res = await apiClient.getHealth();
        if (!mounted) return;
        setHealth(res);
        setHealthOffline(false);
      } catch {
        if (!mounted) return;
        setHealthOffline(true);
      }
    };

    void checkHealth();
    const timer = window.setInterval(() => {
      void checkHealth();
    }, 30000);

    return () => {
      mounted = false;
      window.clearInterval(timer);
    };
  }, []);

  useEffect(() => {
    if (!mobileOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onCloseMobile();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [mobileOpen, onCloseMobile]);

  const visibleTabs = SIDEBAR_ITEMS.filter(
    (item) => !item.adminOnly || user.role === "admin"
  );

  const healthDotClass = serverWaking
    ? "bg-sky-500 animate-pulse"
    : healthOffline
      ? "bg-rose-600"
      : health?.model_loaded
        ? "bg-[#0D9488]"
        : "bg-amber-500";

  const storageTag =
    health?.storage_mode === "mongodb_atlas"
      ? "Atlas"
      : health?.storage_mode === "local_mongo"
        ? "Mongo"
        : "Mem";

  const modelStatusText = serverWaking
    ? "Waking Inference Server..."
    : healthOffline
      ? "API Offline"
      : health?.model_loaded
        ? `Model Ready (${health.selected_features}/${health.total_features})`
        : "API Online • Model Pending";

  const dbPingText =
    !healthOffline && health?.database_connected && typeof health.db_ping_ms === "number"
      ? `DB ${health.db_ping_ms.toFixed(1)}ms (${storageTag})`
      : !healthOffline && health && !health.database_connected
        ? "DB Offline"
        : "DB Checking...";

  const renderSidebarBody = (isCollapsed: boolean, isMobileDrawer: boolean) => (
    <div className="flex h-full flex-col justify-between">
      {/* Top Brand Header + Collapse Control */}
      <div>
        <div
          className={`flex items-center border-b border-slate-200/80 px-3 py-3.5 ${
            isCollapsed ? "flex-col gap-2.5" : "justify-between gap-2"
          }`}
        >
          <div className="flex min-w-0 items-center gap-2.5">
            <NeuroXaiEmblem />
            {!isCollapsed && (
              <div className="min-w-0">
                <div className="truncate text-base font-bold tracking-tight text-slate-900">
                  NeuroXAI
                </div>
                <div className="font-mono-telemetry text-[11px] font-medium text-slate-600">
                  MRI-CDSS v2.6
                </div>
              </div>
            )}
          </div>

          {isMobileDrawer ? (
            <button
              type="button"
              onClick={onCloseMobile}
              aria-label="Close navigation drawer"
              className="inline-flex min-h-[44px] min-w-[44px] cursor-pointer items-center justify-center rounded-xl border border-slate-200 bg-white/90 text-slate-700 transition-colors hover:bg-slate-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7]"
            >
              <X className="h-4 w-4" aria-hidden="true" />
            </button>
          ) : (
            <button
              type="button"
              onClick={onToggleCollapse}
              aria-label={isCollapsed ? "Expand sidebar navigation" : "Collapse sidebar navigation"}
              title={isCollapsed ? "Expand sidebar" : "Collapse sidebar"}
              className="inline-flex min-h-[44px] min-w-[44px] cursor-pointer items-center justify-center rounded-xl border border-slate-200/90 bg-white/80 text-slate-600 transition-colors hover:border-[#0D9488]/50 hover:bg-white hover:text-slate-900 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7]"
            >
              {isCollapsed ? (
                <PanelLeftOpen className="h-4 w-4" aria-hidden="true" />
              ) : (
                <PanelLeftClose className="h-4 w-4" aria-hidden="true" />
              )}
            </button>
          )}
        </div>

        {/* Vertical Primary Navigation */}
        <nav
          aria-label="Sidebar Workspace Navigation"
          className="mt-3 space-y-1.5 px-2.5"
        >
          {visibleTabs.map((item) => {
            const Icon = item.icon;
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                title={isCollapsed ? item.label : undefined}
                aria-label={item.label}
                aria-current={isActive ? "page" : undefined}
                onClick={() => {
                  onSelectTab(item.id);
                  if (isMobileDrawer) onCloseMobile();
                }}
                className={`relative flex min-h-[44px] w-full cursor-pointer items-center rounded-xl px-3 py-2 text-sm font-semibold transition-colors duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] ${
                  isCollapsed ? "justify-center" : "gap-3"
                } ${
                  isActive
                    ? "text-white"
                    : "text-slate-700 hover:bg-white/85 hover:text-slate-900"
                }`}
              >
                {isActive && (
                  <motion.span
                    layoutId={isMobileDrawer ? "sidebar-active-pill-mobile" : "sidebar-active-pill"}
                    transition={{ type: "spring", stiffness: 380, damping: 32 }}
                    className="absolute inset-0 rounded-xl bg-slate-900 shadow-[0_6px_18px_-6px_rgba(13,148,136,0.55)] ring-1 ring-[#0D9488]/45"
                    aria-hidden="true"
                  />
                )}
                <Icon
                  className={`relative z-10 h-4 w-4 shrink-0 ${
                    isActive ? "text-[#2DD4BF]" : "text-slate-500"
                  }`}
                  aria-hidden="true"
                />
                {!isCollapsed && (
                  <span className="relative z-10 truncate">{item.label}</span>
                )}
              </button>
            );
          })}
        </nav>
      </div>

      {/* Bottom Docked Telemetry & Clinician Identity Card */}
      <div className="space-y-2.5 border-t border-slate-200/80 p-2.5">
        {isCollapsed ? (
          <div
            title={`${modelStatusText} • ${dbPingText}`}
            className="flex min-h-[44px] flex-col items-center justify-center gap-1 rounded-xl border border-slate-200/80 bg-white/80 p-1.5"
          >
            <span className={`h-2.5 w-2.5 rounded-full ${healthDotClass}`} aria-hidden="true" />
            <Database className="h-3.5 w-3.5 text-[#0F766E]" aria-hidden="true" />
          </div>
        ) : (
          <div className="rounded-xl border border-slate-200/90 bg-white/85 p-3 shadow-2xs">
            <div className="flex items-center gap-2 text-xs font-semibold text-slate-800">
              <span className={`h-2 w-2 shrink-0 rounded-full ${healthDotClass}`} aria-hidden="true" />
              <span className="truncate font-mono-telemetry text-[11px]">{modelStatusText}</span>
            </div>
            <div className="mt-1.5 inline-flex items-center gap-1.5 rounded-md border border-teal-200/90 bg-teal-50/90 px-2 py-0.5 font-mono-telemetry text-[11px] font-semibold text-[#0F766E]">
              <Database className="h-3 w-3 shrink-0" aria-hidden="true" />
              <span>{dbPingText}</span>
            </div>
          </div>
        )}

        {/* Compact Clinician Identity Card */}
        <div className="rounded-xl border border-slate-200/90 bg-white/90 p-2.5 shadow-2xs">
          {!isCollapsed && (
            <div className="mb-2 flex items-center gap-2.5">
              <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-slate-900 font-mono-telemetry text-xs font-bold text-[#2DD4BF]">
                {getInitials(user.full_name)}
              </div>
              <div className="min-w-0 flex-1">
                <div className="truncate text-xs font-bold text-slate-900">
                  {user.full_name}
                </div>
                <div className="mt-0.5 flex items-center gap-1.5">
                  <span
                    className={`rounded px-1.5 py-0.2 font-mono-telemetry text-[10px] font-bold uppercase ${
                      user.role === "admin"
                        ? "border border-sky-200 bg-sky-50 text-sky-900"
                        : "border border-teal-200 bg-teal-50 text-teal-900"
                    }`}
                  >
                    {user.role}
                  </span>
                </div>
              </div>
            </div>
          )}

          <motion.button
            type="button"
            whileTap={shouldReduceMotion ? undefined : { scale: 0.97 }}
            onClick={onLogout}
            title={isCollapsed ? "Sign Out" : undefined}
            aria-label="Sign Out"
            className={`group flex min-h-[44px] w-full cursor-pointer items-center rounded-xl border border-rose-500/30 bg-gradient-to-r from-rose-500/10 via-red-500/10 to-rose-600/15 px-3 text-xs font-semibold tracking-tight text-rose-700 transition-all duration-200 hover:border-rose-600 hover:from-rose-600 hover:to-red-700 hover:text-white hover:shadow-[0_10px_24px_-6px_rgba(225,29,72,0.5)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-rose-500 ${
              isCollapsed ? "justify-center" : "justify-between gap-2"
            }`}
          >
            {!isCollapsed && <span>Sign Out</span>}
            <span className="flex items-center justify-center rounded-lg bg-rose-500/15 p-1 transition-colors duration-200 group-hover:bg-white/20">
              <LogOut
                className={`h-3.5 w-3.5 shrink-0 transition-transform duration-200 ${
                  isCollapsed ? "group-hover:scale-110" : "group-hover:translate-x-[3px]"
                }`}
                aria-hidden="true"
              />
            </span>
          </motion.button>
        </div>
      </div>
    </div>
  );

  return (
    <>
      {/* Desktop Sticky Collapsible Rail */}
      <aside
        aria-label="Primary Clinical Sidebar"
        className={`glass-panel sticky top-0 hidden h-screen shrink-0 flex-col border-y-0 border-l-0 transition-[width] duration-200 lg:flex ${
          collapsed ? "w-[76px]" : "w-[248px]"
        }`}
      >
        {renderSidebarBody(collapsed, false)}
      </aside>

      {/* Mobile Slide-Over Drawer */}
      <AnimatePresence>
        {mobileOpen && (
          <div className="fixed inset-0 z-50 flex lg:hidden" role="dialog" aria-modal="true" aria-label="Mobile Navigation Drawer">
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.16 }}
              onClick={onCloseMobile}
              className="fixed inset-0 bg-slate-900/45 backdrop-blur-xs"
            />
            <motion.aside
              initial={{ x: "-100%" }}
              animate={{ x: 0 }}
              exit={{ x: "-100%" }}
              transition={{ type: "spring", stiffness: 360, damping: 34 }}
              className="glass-panel relative z-10 h-full w-[272px] max-w-[85vw] bg-white/95 shadow-2xl"
            >
              {renderSidebarBody(false, true)}
            </motion.aside>
          </div>
        )}
      </AnimatePresence>
    </>
  );
}

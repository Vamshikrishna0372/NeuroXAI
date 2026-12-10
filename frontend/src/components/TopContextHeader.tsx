import { useEffect, useRef, useState } from "react";
import { AnimatePresence, motion, useReducedMotion } from "framer-motion";
import {
  ChevronDown,
  Command,
  FlaskConical,
  LogOut,
  Menu,
  Search,
  ShieldCheck,
  UserCog,
} from "lucide-react";
import type { UserResponse, WorkspaceTab } from "../types/api";
import { getInitials } from "./SidebarRail";

interface TopContextHeaderProps {
  user: UserResponse;
  activeTab: WorkspaceTab;
  activeScanId: string | null;
  onOpenMobileDrawer: () => void;
  onOpenCommandPalette: () => void;
  onLaunchPhantoms: () => void;
  onSelectTab: (tab: WorkspaceTab) => void;
  onLogout: () => void;
}

const TAB_CONTEXT_META: Record<
  WorkspaceTab,
  { title: string; breadcrumb: string }
> = {
  workbench: {
    title: "Diagnosis Workbench",
    breadcrumb: "Active Command Stage",
  },
  longitudinal: {
    title: "Longitudinal Compare",
    breadcrumb: "Baseline vs. Follow-Up Delta",
  },
  history: {
    title: "Scan History",
    breadcrumb: "Archive & Peer-Review Queue",
  },
  benchmarks: {
    title: "Model Benchmarks",
    breadcrumb: "Hybrid CNN-ViT + GWO Telemetry",
  },
  admin: {
    title: "Admin Control",
    breadcrumb: "Global Clinical Audit & Governance",
  },
  profile: {
    title: "Profile & Security",
    breadcrumb: "Clinician Account & Activity",
  },
};

export function TopContextHeader({
  user,
  activeTab,
  activeScanId,
  onOpenMobileDrawer,
  onOpenCommandPalette,
  onLaunchPhantoms,
  onSelectTab,
  onLogout,
}: TopContextHeaderProps) {
  const meta = TAB_CONTEXT_META[activeTab] ?? TAB_CONTEXT_META.workbench;
  const shouldReduceMotion = useReducedMotion();
  const [menuOpen, setMenuOpen] = useState(false);
  const dropdownRef = useRef<HTMLDivElement | null>(null);
  const triggerRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    if (!menuOpen) return;

    const handlePointerDown = (e: MouseEvent | TouchEvent) => {
      if (
        dropdownRef.current &&
        e.target instanceof Node &&
        !dropdownRef.current.contains(e.target)
      ) {
        setMenuOpen(false);
      }
    };

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setMenuOpen(false);
        triggerRef.current?.focus();
      }
    };

    document.addEventListener("mousedown", handlePointerDown);
    document.addEventListener("touchstart", handlePointerDown);
    window.addEventListener("keydown", handleKeyDown);
    return () => {
      document.removeEventListener("mousedown", handlePointerDown);
      document.removeEventListener("touchstart", handlePointerDown);
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, [menuOpen]);

  const isGoogleAccount = user.auth_provider === "google";

  return (
    <header className="sticky top-0 z-40 overflow-visible border-b border-slate-200/80 bg-white/80 backdrop-blur-xl">
      <div className="mx-auto flex min-h-[56px] max-w-7xl items-center justify-between gap-2 px-3 py-1.5 sm:gap-3 sm:px-6 lg:px-8">
        {/* Left: Mobile Drawer Trigger + Workspace Breadcrumb */}
        <div className="flex min-w-0 items-center gap-2 sm:gap-2.5">
          <button
            type="button"
            onClick={onOpenMobileDrawer}
            aria-label="Open navigation sidebar"
            className="inline-flex min-h-[44px] min-w-[44px] cursor-pointer items-center justify-center rounded-xl border border-slate-200 bg-white text-slate-700 transition-colors hover:bg-slate-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] lg:hidden"
          >
            <Menu className="h-5 w-5" aria-hidden="true" />
          </button>

          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <span className="truncate text-sm font-bold text-slate-900 sm:text-base">
                {meta.title}
              </span>
              {activeTab === "workbench" && activeScanId && (
                <span className="hidden rounded-md border border-teal-200 bg-teal-50 px-2 py-0.5 font-mono-telemetry text-[11px] font-semibold text-[#0F766E] sm:inline-block">
                  {activeScanId}
                </span>
              )}
            </div>
            <div className="hidden items-center gap-1.5 text-xs text-slate-600 sm:flex">
              <span className="font-medium text-slate-500">NeuroXAI</span>
              <span className="text-slate-300">/</span>
              <span>{meta.breadcrumb}</span>
            </div>
          </div>
        </div>

        {/* Right: Ctrl+K Command Trigger, Phantoms Shortcut & Clinician Dropdown */}
        <div className="flex shrink-0 items-center gap-1.5 sm:gap-2">
          <button
            type="button"
            onClick={onOpenCommandPalette}
            aria-label="Open clinical command palette (Ctrl+K)"
            className="inline-flex min-h-[44px] min-w-[44px] cursor-pointer items-center justify-center gap-2 rounded-xl border border-slate-300 bg-white/95 px-2.5 text-xs font-semibold text-slate-700 transition-colors hover:border-[#0D9488] hover:text-slate-900 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] sm:px-3"
          >
            <Search className="h-4 w-4 shrink-0 text-[#0D9488]" aria-hidden="true" />
            <span className="hidden sm:inline">Search</span>
            <kbd className="hidden rounded border border-slate-200 bg-slate-100 px-1.5 py-0.5 font-mono-telemetry text-[10px] font-semibold text-slate-600 md:inline-block">
              Ctrl+K
            </kbd>
          </button>

          <button
            type="button"
            onClick={onLaunchPhantoms}
            aria-label="Open MRI calibration phantoms command stage"
            className="inline-flex min-h-[44px] min-w-[44px] cursor-pointer items-center justify-center gap-1.5 rounded-xl border border-sky-200 bg-sky-50/90 px-2.5 text-xs font-semibold text-sky-950 transition-colors hover:bg-sky-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] sm:px-3"
          >
            <FlaskConical className="h-4 w-4 shrink-0 text-[#0284C7]" aria-hidden="true" />
            <span className="hidden sm:inline">Phantoms</span>
          </button>

          {/* Interactive Top-Right Clinician Dropdown */}
          <div ref={dropdownRef} className="relative overflow-visible">
            <button
              ref={triggerRef}
              type="button"
              onClick={() => setMenuOpen((prev) => !prev)}
              aria-expanded={menuOpen}
              aria-haspopup="menu"
              aria-label="Open clinician account menu"
              className={`inline-flex min-h-[44px] cursor-pointer items-center gap-2 rounded-xl border px-2.5 py-1 text-left transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] ${
                menuOpen || activeTab === "profile"
                  ? "border-[#0D9488] bg-teal-50/80"
                  : "border-slate-200 bg-white/95 hover:border-[#0D9488]/60"
              }`}
            >
              <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-slate-900 font-mono-telemetry text-[11px] font-bold text-[#2DD4BF]">
                {getInitials(user.full_name)}
              </span>
              <span className="hidden max-w-[140px] truncate text-xs font-semibold text-slate-900 md:inline">
                {user.full_name}
              </span>
              <span
                className={`hidden rounded px-1.5 py-0.5 font-mono-telemetry text-[10px] font-bold uppercase sm:inline-block ${
                  user.role === "admin"
                    ? "border border-sky-200 bg-sky-50 text-sky-900"
                    : "border border-teal-200 bg-teal-50 text-teal-900"
                }`}
              >
                {user.role}
              </span>
              <ChevronDown
                className={`h-3.5 w-3.5 text-slate-500 transition-transform duration-200 ${
                  menuOpen ? "rotate-180 text-[#0F766E]" : ""
                }`}
                aria-hidden="true"
              />
            </button>

            <AnimatePresence>
              {menuOpen && (
                <motion.div
                  role="menu"
                  aria-label="Clinician Account Menu"
                  initial={
                    shouldReduceMotion
                      ? { opacity: 0 }
                      : { opacity: 0, y: -6 }
                  }
                  animate={
                    shouldReduceMotion
                      ? { opacity: 1 }
                      : { opacity: 1, y: 0 }
                  }
                  exit={
                    shouldReduceMotion
                      ? { opacity: 0 }
                      : { opacity: 0, y: -6 }
                  }
                  transition={{ type: "spring", stiffness: 420, damping: 30 }}
                  className="absolute right-0 z-50 mt-2 w-72 max-w-[calc(100vw-1.5rem)] origin-top-right rounded-2xl border border-slate-200/90 bg-white/95 p-2 shadow-[0_20px_44px_-12px_rgba(15,23,42,0.22)] backdrop-blur-xl"
                >
                  {/* Clinician Identity Header */}
                  <div className="rounded-xl border border-slate-200/75 bg-slate-50/85 p-3">
                    <div className="flex items-center gap-2.5">
                      <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-slate-900 font-mono-telemetry text-xs font-bold text-[#2DD4BF] shadow-2xs">
                        {getInitials(user.full_name)}
                      </div>
                      <div className="min-w-0 flex-1">
                        <div className="truncate text-xs font-bold text-slate-900">
                          {user.full_name}
                        </div>
                        <div className="truncate font-mono-telemetry text-[11px] text-slate-600">
                          {user.email}
                        </div>
                      </div>
                    </div>

                    <div className="mt-2.5 flex flex-wrap items-center gap-1.5">
                      <span
                        className={`rounded px-2 py-0.5 font-mono-telemetry text-[10px] font-bold uppercase ${
                          user.role === "admin"
                            ? "border border-sky-200 bg-sky-50 text-sky-900"
                            : "border border-teal-200 bg-teal-50 text-teal-900"
                        }`}
                      >
                        {user.role}
                      </span>
                      <span className="rounded border border-slate-200 bg-white px-2 py-0.5 text-[10px] font-semibold text-slate-700">
                        {isGoogleAccount ? "Google OAuth" : "Local Credentials"}
                      </span>
                    </div>
                  </div>

                  {/* Quick Navigation Items */}
                  <div className="mt-1.5 space-y-1">
                    <button
                      type="button"
                      role="menuitem"
                      onClick={() => {
                        setMenuOpen(false);
                        onSelectTab("profile");
                      }}
                      className="flex min-h-[44px] w-full cursor-pointer items-center gap-2.5 rounded-xl px-3 text-left text-xs font-semibold text-slate-800 transition-colors hover:bg-slate-100 hover:text-slate-950 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7]"
                    >
                      <UserCog className="h-4 w-4 text-[#0D9488]" aria-hidden="true" />
                      <span>Profile &amp; Security</span>
                    </button>

                    <button
                      type="button"
                      role="menuitem"
                      onClick={() => {
                        setMenuOpen(false);
                        onOpenCommandPalette();
                      }}
                      className="flex min-h-[44px] w-full cursor-pointer items-center justify-between gap-2.5 rounded-xl px-3 text-left text-xs font-semibold text-slate-800 transition-colors hover:bg-slate-100 hover:text-slate-950 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7]"
                    >
                      <span className="inline-flex items-center gap-2.5">
                        <Command className="h-4 w-4 text-[#0284C7]" aria-hidden="true" />
                        <span>Command Palette</span>
                      </span>
                      <kbd className="rounded border border-slate-200 bg-slate-100 px-1.5 py-0.5 font-mono-telemetry text-[10px] font-semibold text-slate-600">
                        Ctrl+K
                      </kbd>
                    </button>

                    {user.role === "admin" && (
                      <button
                        type="button"
                        role="menuitem"
                        onClick={() => {
                          setMenuOpen(false);
                          onSelectTab("admin");
                        }}
                        className="flex min-h-[44px] w-full cursor-pointer items-center gap-2.5 rounded-xl px-3 text-left text-xs font-semibold text-slate-800 transition-colors hover:bg-slate-100 hover:text-slate-950 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7]"
                      >
                        <ShieldCheck className="h-4 w-4 text-[#0284C7]" aria-hidden="true" />
                        <span>Admin Control Center</span>
                      </button>
                    )}
                  </div>

                  {/* Divider + Executive Clinical Crimson Animated Sign Out */}
                  <div className="my-1.5 h-px bg-slate-200/80" />

                  <motion.button
                    type="button"
                    role="menuitem"
                    whileTap={shouldReduceMotion ? undefined : { scale: 0.97 }}
                    onClick={() => {
                      setMenuOpen(false);
                      onLogout();
                    }}
                    className="group flex min-h-[44px] w-full cursor-pointer items-center justify-between rounded-xl border border-rose-500/30 bg-gradient-to-r from-rose-500/10 via-red-500/10 to-rose-600/15 px-3 text-xs font-semibold tracking-tight text-rose-700 transition-all duration-200 hover:border-rose-600 hover:from-rose-600 hover:to-red-700 hover:text-white hover:shadow-[0_10px_24px_-6px_rgba(225,29,72,0.5)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-rose-500"
                  >
                    <span>Sign Out</span>
                    <span className="flex items-center justify-center rounded-lg bg-rose-500/15 p-1 transition-colors duration-200 group-hover:bg-white/20">
                      <LogOut
                        className="h-3.5 w-3.5 shrink-0 transition-transform duration-200 group-hover:translate-x-[3px]"
                        aria-hidden="true"
                      />
                    </span>
                  </motion.button>
                </motion.div>
              )}
            </AnimatePresence>
          </div>
        </div>
      </div>
    </header>
  );
}

import { useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  Activity,
  BarChart3,
  Download,
  FileSearch,
  GitCompareArrows,
  History,
  Search,
  Settings,
  ShieldCheck,
  Stethoscope,
  X,
} from "lucide-react";
import { apiClient } from "../../lib/api";
import { getTumorBadgeClass } from "../../lib/clinical";
import type { ScanRecord, UserResponse, WorkspaceTab } from "../../types/api";

interface CommandPaletteProps {
  isOpen: boolean;
  user: UserResponse;
  onClose: () => void;
  onNavigateTab: (tab: WorkspaceTab) => void;
  onOpenScanInWorkbench: (scanId: string) => void;
  onOpenProfileModal: () => void;
}

interface NavCommandItem {
  id: string;
  label: string;
  description: string;
  action: () => void;
  icon: typeof Stethoscope;
  shortcut?: string;
}

export function CommandPalette({
  isOpen,
  user,
  onClose,
  onNavigateTab,
  onOpenScanInWorkbench,
  onOpenProfileModal,
}: CommandPaletteProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [query, setQuery] = useState("");
  const [scans, setScans] = useState<ScanRecord[]>([]);
  const [isSearching, setIsSearching] = useState(false);
  const [downloadingId, setDownloadingId] = useState<string | null>(null);

  useEffect(() => {
    if (!isOpen) return;
    setQuery("");
    const timer = window.setTimeout(() => inputRef.current?.focus(), 20);
    return () => window.clearTimeout(timer);
  }, [isOpen]);

  useEffect(() => {
    if (!isOpen) return;
    let active = true;
    const timer = window.setTimeout(async () => {
      setIsSearching(true);
      try {
        const results = await apiClient.getHistory({
          search: query.trim() || undefined,
          limit: 8,
        });
        if (active) setScans(results);
      } catch {
        if (active) setScans([]);
      } finally {
        if (active) setIsSearching(false);
      }
    }, 120);

    return () => {
      active = false;
      window.clearTimeout(timer);
    };
  }, [isOpen, query]);

  const navCommands = useMemo<NavCommandItem[]>(() => {
    const base: NavCommandItem[] = [
      {
        id: "nav-workbench",
        label: "Diagnosis Workbench",
        description: "Upload axial MRI slices, inspect 4-stage pipeline & Grad-CAM",
        icon: Stethoscope,
        shortcut: "G W",
        action: () => {
          onNavigateTab("workbench");
          onClose();
        },
      },
      {
        id: "nav-longitudinal",
        label: "Longitudinal Follow-Up Compare",
        description: "Side-by-side Scan A vs Scan B hotspot trajectory",
        icon: GitCompareArrows,
        shortcut: "G L",
        action: () => {
          onNavigateTab("longitudinal");
          onClose();
        },
      },
      {
        id: "nav-history",
        label: "Scan History & Peer-Review Queue",
        description: "Browse clinical archive, filter classes & flag borderline studies",
        icon: History,
        shortcut: "G H",
        action: () => {
          onNavigateTab("history");
          onClose();
        },
      },
      {
        id: "nav-benchmarks",
        label: "Model Benchmarks & GWO Telemetry",
        description: "Inspect EfficientNet-B0 + ViT + GWO evaluation charts",
        icon: BarChart3,
        shortcut: "G B",
        action: () => {
          onNavigateTab("benchmarks");
          onClose();
        },
      },
    ];

    if (user.role === "admin") {
      base.push({
        id: "nav-admin",
        label: "Admin Control Center",
        description: "Global scan oversight & user account governance",
        icon: ShieldCheck,
        shortcut: "G A",
        action: () => {
          onNavigateTab("admin");
          onClose();
        },
      });
    }

    base.push({
      id: "open-profile",
      label: "Profile & Security Workspace",
      description: "Inspect personal activity telemetry and update profile or password",
      icon: Settings,
      shortcut: "G P",
      action: () => {
        onClose();
        onOpenProfileModal();
      },
    });

    const trimmed = query.trim().toLowerCase();
    if (!trimmed) return base;
    return base.filter(
      (item) =>
        item.label.toLowerCase().includes(trimmed) ||
        item.description.toLowerCase().includes(trimmed)
    );
  }, [user.role, query, onNavigateTab, onClose, onOpenProfileModal]);

  const handleQuickPdf = async (scanId: string) => {
    setDownloadingId(scanId);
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
    } finally {
      setDownloadingId(null);
    }
  };

  return (
    <AnimatePresence>
      {isOpen && (
        <div
          className="fixed inset-0 z-50 flex items-start justify-center bg-slate-900/45 px-4 pt-14 pb-8 backdrop-blur-sm sm:pt-20"
          role="dialog"
          aria-modal="true"
          aria-label="NeuroXAI Clinical Command Palette"
          onClick={(e) => {
            if (e.target === e.currentTarget) onClose();
          }}
        >
          <motion.div
            initial={{ opacity: 0, scale: 0.97, y: -8 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.97, y: -6 }}
            transition={{ duration: 0.16, ease: "easeOut" }}
            className="glass-panel w-full max-w-2xl overflow-hidden rounded-2xl border border-slate-200/90 bg-white/95 shadow-2xl"
          >
            {/* Search Input Header */}
            <div className="flex items-center gap-3 border-b border-slate-200 px-4 py-3">
              <Search className="h-5 w-5 shrink-0 text-[#0D9488]" aria-hidden="true" />
              <label htmlFor="command-palette-search" className="sr-only">
                Search workspace views or scans
              </label>
              <input
                ref={inputRef}
                id="command-palette-search"
                type="search"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Escape") {
                    e.preventDefault();
                    onClose();
                  } else if (e.key === "Enter") {
                    if (scans.length > 0 && query.trim()) {
                      e.preventDefault();
                      onOpenScanInWorkbench(scans[0].scan_id);
                      onClose();
                    } else if (navCommands.length > 0) {
                      e.preventDefault();
                      navCommands[0].action();
                    }
                  }
                }}
                placeholder="Jump to workspace, Scan ID, Patient Label, or Doctor..."
                className="min-h-[44px] w-full bg-transparent text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none"
              />
              <button
                type="button"
                onClick={onClose}
                aria-label="Close command palette"
                className="inline-flex min-h-[44px] min-w-[44px] cursor-pointer items-center justify-center rounded-xl border border-slate-200 bg-slate-50 text-slate-600 transition-colors hover:bg-slate-100 hover:text-slate-900 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7]"
              >
                <X className="h-4 w-4" aria-hidden="true" />
              </button>
            </div>

            {/* Scrollable Commands & Scan Matches */}
            <div className="max-h-[65vh] divide-y divide-slate-100 overflow-y-auto p-3">
              {navCommands.length > 0 && (
                <div className="pb-3">
                  <div className="px-2 pb-1.5 text-[11px] font-bold uppercase tracking-wider text-slate-500">
                    Clinical Navigation &amp; Tools
                  </div>
                  <div className="space-y-1">
                    {navCommands.map((cmd) => {
                      const Icon = cmd.icon;
                      return (
                        <button
                          key={cmd.id}
                          type="button"
                          onClick={cmd.action}
                          className="flex min-h-[46px] w-full cursor-pointer items-center justify-between gap-3 rounded-xl px-3 py-2 text-left transition-colors hover:bg-teal-50/75 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7]"
                        >
                          <div className="flex min-w-0 items-center gap-3">
                            <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-slate-200 bg-white text-[#0D9488]">
                              <Icon className="h-4 w-4" aria-hidden="true" />
                            </span>
                            <div className="min-w-0">
                              <div className="truncate text-sm font-semibold text-slate-900">
                                {cmd.label}
                              </div>
                              <div className="truncate text-xs text-slate-600">
                                {cmd.description}
                              </div>
                            </div>
                          </div>
                          {cmd.shortcut && (
                            <span className="hidden shrink-0 rounded-md border border-slate-200 bg-slate-50 px-2 py-0.5 font-mono-telemetry text-[11px] font-medium text-slate-600 sm:inline-block">
                              {cmd.shortcut}
                            </span>
                          )}
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}

              <div className="pt-3">
                <div className="flex items-center justify-between px-2 pb-1.5">
                  <span className="text-[11px] font-bold uppercase tracking-wider text-slate-500">
                    Recent &amp; Matching MRI Scans
                  </span>
                  {isSearching && (
                    <span className="font-mono-telemetry text-[11px] text-[#0F766E]">
                      Searching...
                    </span>
                  )}
                </div>

                {scans.length === 0 ? (
                  <div className="flex items-center gap-2.5 rounded-xl bg-slate-50 px-3 py-3 text-xs text-slate-600">
                    <FileSearch className="h-4 w-4 text-slate-400" aria-hidden="true" />
                    <span>
                      {query.trim()
                        ? `No persisted scans matching "${query.trim()}".`
                        : "No MRI scans analyzed yet."}
                    </span>
                  </div>
                ) : (
                  <div className="space-y-1.5">
                    {scans.map((scan) => (
                      <div
                        key={scan.scan_id}
                        className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-200/80 bg-[#F8FAFC]/80 px-3 py-2 transition-colors hover:border-[#0D9488]/40 hover:bg-white"
                      >
                        <button
                          type="button"
                          onClick={() => {
                            onOpenScanInWorkbench(scan.scan_id);
                            onClose();
                          }}
                          className="flex min-h-[44px] min-w-0 flex-1 cursor-pointer items-center gap-3 text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] rounded-lg"
                        >
                          <Activity className="h-4 w-4 shrink-0 text-[#0D9488]" aria-hidden="true" />
                          <div className="min-w-0 flex-1">
                            <div className="flex flex-wrap items-center gap-2">
                              <span className="font-mono-telemetry text-xs font-bold text-slate-900">
                                {scan.scan_id}
                              </span>
                              <span
                                className={`rounded px-1.5 py-0.5 text-[10px] font-bold ${getTumorBadgeClass(
                                  scan.predicted_class
                                )}`}
                              >
                                {scan.predicted_class} ({scan.confidence.toFixed(1)}%)
                              </span>
                            </div>
                            <div className="truncate text-xs text-slate-600">
                              {scan.patient_label} • {scan.tesla_strength} • {scan.doctor_name}
                            </div>
                          </div>
                        </button>

                        <button
                          type="button"
                          disabled={downloadingId === scan.scan_id}
                          onClick={() => void handleQuickPdf(scan.scan_id)}
                          className="inline-flex min-h-[44px] shrink-0 cursor-pointer items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 text-xs font-semibold text-slate-800 transition-colors hover:bg-slate-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7]"
                        >
                          <Download className="h-3.5 w-3.5 text-[#0D9488]" aria-hidden="true" />
                          <span>{downloadingId === scan.scan_id ? "..." : "PDF"}</span>
                        </button>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>

            <div className="flex items-center justify-between border-t border-slate-200 bg-slate-50/90 px-4 py-2 text-[11px] text-slate-600">
              <span>Press Enter to open top match</span>
              <span className="font-mono-telemetry">Esc to close • Ctrl/Cmd+K</span>
            </div>
          </motion.div>
        </div>
      )}
    </AnimatePresence>
  );
}

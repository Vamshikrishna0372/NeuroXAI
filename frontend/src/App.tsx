import { Suspense, lazy, useEffect, useState } from "react";
import { AnimatePresence, MotionConfig, motion } from "framer-motion";
import { Loader2 } from "lucide-react";
import { AuthPortal } from "./components/AuthPortal";
import { DiagnosisWorkbench } from "./components/DiagnosisWorkbench";
import { LandingExperience } from "./components/LandingExperience";
import { SidebarRail } from "./components/SidebarRail";
import { TopContextHeader } from "./components/TopContextHeader";
import { CommandPalette } from "./components/ui/CommandPalette";
import { AuthProvider, useAuth } from "./context/AuthContext";
import { apiClient } from "./lib/api";
import { sessionStorageSync } from "./lib/storage";
import type { WorkspaceTab } from "./types/api";

const LongitudinalComparator = lazy(() =>
  import("./components/LongitudinalComparator").then((m) => ({
    default: m.LongitudinalComparator,
  }))
);
const ScanHistoryBrowser = lazy(() =>
  import("./components/ScanHistoryBrowser").then((m) => ({
    default: m.ScanHistoryBrowser,
  }))
);
const ModelBenchmarksDashboard = lazy(() =>
  import("./components/ModelBenchmarksDashboard").then((m) => ({
    default: m.ModelBenchmarksDashboard,
  }))
);
const AdminControlCenter = lazy(() =>
  import("./components/AdminControlCenter").then((m) => ({
    default: m.AdminControlCenter,
  }))
);
const ProfileWorkspace = lazy(() =>
  import("./components/ProfileWorkspace").then((m) => ({
    default: m.ProfileWorkspace,
  }))
);

function WorkspaceRouteFallback() {
  return (
    <div className="glass-panel flex min-h-[320px] flex-col items-center justify-center rounded-2xl p-8 text-slate-600">
      <Loader2 className="h-6 w-6 animate-spin text-[#0D9488]" aria-hidden="true" />
      <p className="mt-2.5 text-xs font-medium">Loading clinical workspace module...</p>
    </div>
  );
}

function WorkspaceShell() {
  const { user, isAuthenticated, isValidatingSession, authError, refreshUser, logout } = useAuth();
  const [activeTab, setActiveTab] = useState<WorkspaceTab>(() =>
    sessionStorageSync.getActiveTab()
  );
  const [activeScanId, setActiveScanId] = useState<string | null>(() =>
    sessionStorageSync.getActiveScanId()
  );
  const [sidebarCollapsed, setSidebarCollapsed] = useState<boolean>(() =>
    sessionStorageSync.getSidebarCollapsed()
  );
  const [mobileDrawerOpen, setMobileDrawerOpen] = useState(false);
  const [isPaletteOpen, setIsPaletteOpen] = useState(false);
  const [phantomStageSignal, setPhantomStageSignal] = useState(0);
  const [unauthView, setUnauthView] = useState<"landing" | "auth">(() =>
    typeof window !== "undefined" && (window.location.hash === "#auth" || Boolean(authError))
      ? "auth"
      : "landing"
  );
  const [initialAuthMode, setInitialAuthMode] = useState<"login" | "register">("login");

  useEffect(() => {
    if (authError && !isAuthenticated) {
      setUnauthView("auth");
    }
  }, [authError, isAuthenticated]);

  // Global Ctrl+K / Cmd+K Clinical Command Palette shortcut
  useEffect(() => {
    if (!isAuthenticated) return;
    const handleKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setIsPaletteOpen((prev) => !prev);
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [isAuthenticated]);

  // Enforce role boundary on restored localStorage tab
  useEffect(() => {
    if (user && user.role !== "admin" && activeTab === "admin") {
      setActiveTab("workbench");
      sessionStorageSync.setActiveTab("workbench");
    }
  }, [user, activeTab]);

  const handleSelectTab = (tab: WorkspaceTab) => {
    if (tab === "admin" && user?.role !== "admin") return;
    setActiveTab(tab);
    sessionStorageSync.setActiveTab(tab);
  };

  const handleToggleSidebar = () => {
    setSidebarCollapsed((prev) => {
      const next = !prev;
      sessionStorageSync.setSidebarCollapsed(next);
      return next;
    });
  };

  const handleLaunchPhantoms = () => {
    handleSelectTab("workbench");
    setPhantomStageSignal((n) => n + 1);
  };

  const handleLogout = () => {
    apiClient.clearCache();
    setIsPaletteOpen(false);
    setMobileDrawerOpen(false);
    setActiveScanId(null);
    setInitialAuthMode("login");
    setUnauthView("auth");
    logout();
  };

  if (isValidatingSession) {
    return (
      <div className="flex min-h-screen flex-col items-center justify-center bg-transparent text-slate-700">
        <Loader2 className="h-7 w-7 animate-spin text-[#0D9488]" aria-hidden="true" />
        <p className="mt-3 text-sm font-medium">Validating NeuroXAI clinical session...</p>
      </div>
    );
  }

  if (!isAuthenticated || !user) {
    return (
      <AnimatePresence mode="wait">
        {unauthView === "landing" ? (
          <motion.div
            key="landing"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.18 }}
          >
            <LandingExperience
              onEnterAuth={(mode = "login") => {
                setInitialAuthMode(mode);
                setUnauthView("auth");
              }}
            />
          </motion.div>
        ) : (
          <motion.div
            key="auth"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.18 }}
          >
            <AuthPortal
              initialMode={initialAuthMode}
              onBackToLanding={() => setUnauthView("landing")}
            />
          </motion.div>
        )}
      </AnimatePresence>
    );
  }

  return (
    <div className="flex min-h-screen bg-transparent text-slate-900">
      <SidebarRail
        user={user}
        activeTab={activeTab}
        collapsed={sidebarCollapsed}
        mobileOpen={mobileDrawerOpen}
        onToggleCollapse={handleToggleSidebar}
        onCloseMobile={() => setMobileDrawerOpen(false)}
        onSelectTab={handleSelectTab}
        onLogout={handleLogout}
      />

      <div className="flex min-w-0 flex-1 flex-col">
        <TopContextHeader
          user={user}
          activeTab={activeTab}
          activeScanId={activeScanId}
          onOpenMobileDrawer={() => setMobileDrawerOpen(true)}
          onOpenCommandPalette={() => setIsPaletteOpen(true)}
          onLaunchPhantoms={handleLaunchPhantoms}
          onSelectTab={handleSelectTab}
          onLogout={handleLogout}
        />

        <CommandPalette
          isOpen={isPaletteOpen}
          user={user}
          onClose={() => setIsPaletteOpen(false)}
          onNavigateTab={handleSelectTab}
          onOpenScanInWorkbench={(scanId) => {
            setActiveScanId(scanId);
            sessionStorageSync.setActiveScanId(scanId);
            handleSelectTab("workbench");
          }}
          onOpenProfileModal={() => handleSelectTab("profile")}
        />

        <main className="mx-auto w-full max-w-7xl flex-1 px-3.5 pt-3 pb-28 sm:px-6 lg:px-7 lg:py-3.5">
          <AnimatePresence mode="wait">
            <motion.section
              key={activeTab}
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -6 }}
              transition={{ duration: 0.2, ease: "easeOut" }}
            >
              {activeTab === "workbench" && (
                <DiagnosisWorkbench
                  activeScanId={activeScanId}
                  phantomStageSignal={phantomStageSignal}
                  onActiveScanChange={(scanId) => {
                    setActiveScanId(scanId);
                    sessionStorageSync.setActiveScanId(scanId);
                  }}
                  onCompareLongitudinal={(scanId) => {
                    setActiveScanId(scanId);
                    sessionStorageSync.setActiveScanId(scanId);
                    handleSelectTab("longitudinal");
                  }}
                />
              )}

              {activeTab === "longitudinal" && (
                <Suspense fallback={<WorkspaceRouteFallback />}>
                  <LongitudinalComparator
                    activeScanId={activeScanId}
                    onSelectWorkbenchScan={(scanId) => {
                      setActiveScanId(scanId);
                      sessionStorageSync.setActiveScanId(scanId);
                      handleSelectTab("workbench");
                    }}
                  />
                </Suspense>
              )}

              {activeTab === "history" && (
                <Suspense fallback={<WorkspaceRouteFallback />}>
                  <ScanHistoryBrowser
                    user={user}
                    onOpenInWorkbench={(scanId) => {
                      setActiveScanId(scanId);
                      sessionStorageSync.setActiveScanId(scanId);
                      handleSelectTab("workbench");
                    }}
                    onScanDeleted={(deletedScanId) => {
                      if (activeScanId === deletedScanId) {
                        setActiveScanId(null);
                        sessionStorageSync.setActiveScanId(null);
                        sessionStorageSync.setActiveScanCache(null);
                      }
                    }}
                  />
                </Suspense>
              )}

              {activeTab === "benchmarks" && (
                <Suspense fallback={<WorkspaceRouteFallback />}>
                  <ModelBenchmarksDashboard />
                </Suspense>
              )}

              {activeTab === "admin" && user.role === "admin" && (
                <Suspense fallback={<WorkspaceRouteFallback />}>
                  <AdminControlCenter
                    currentUser={user}
                    onOpenInWorkbench={(scanId) => {
                      setActiveScanId(scanId);
                      sessionStorageSync.setActiveScanId(scanId);
                      handleSelectTab("workbench");
                    }}
                  />
                </Suspense>
              )}

              {activeTab === "profile" && (
                <Suspense fallback={<WorkspaceRouteFallback />}>
                  <ProfileWorkspace user={user} onProfileUpdated={refreshUser} />
                </Suspense>
              )}
            </motion.section>
          </AnimatePresence>
        </main>
      </div>
    </div>
  );
}

export function App() {
  return (
    <MotionConfig reducedMotion="user">
      <AuthProvider>
        <WorkspaceShell />
      </AuthProvider>
    </MotionConfig>
  );
}

export default App;

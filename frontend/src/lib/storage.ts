import type { UserResponse, WorkspaceTab } from "../types/api";

export const STORAGE_KEYS = {
  TOKEN: "neuroxai_token",
  USER: "neuroxai_user",
  ACTIVE_SCAN_ID: "neuroxai_active_scan_id",
  ACTIVE_TAB: "neuroxai_active_tab",
  SIDEBAR_COLLAPSED: "neuroxai_sidebar_collapsed",
} as const;

const VALID_TABS: ReadonlySet<WorkspaceTab> = new Set([
  "workbench",
  "longitudinal",
  "history",
  "benchmarks",
  "admin",
  "profile",
]);

function safeGet(key: string): string | null {
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

function safeSet(key: string, value: string): void {
  try {
    window.localStorage.setItem(key, value);
  } catch {
    // Ignore storage quota or private browsing errors cleanly
  }
}

function safeRemove(key: string): void {
  try {
    window.localStorage.removeItem(key);
  } catch {
    // Ignore storage removal errors cleanly
  }
}

export const sessionStorageSync = {
  getToken(): string | null {
    return safeGet(STORAGE_KEYS.TOKEN);
  },

  setToken(token: string): void {
    safeSet(STORAGE_KEYS.TOKEN, token);
  },

  getUser(): UserResponse | null {
    const raw = safeGet(STORAGE_KEYS.USER);
    if (!raw) return null;
    try {
      const parsed = JSON.parse(raw) as UserResponse;
      if (!parsed || typeof parsed.email !== "string" || typeof parsed.role !== "string") {
        return null;
      }
      return parsed;
    } catch {
      return null;
    }
  },

  setUser(user: UserResponse): void {
    safeSet(STORAGE_KEYS.USER, JSON.stringify(user));
  },

  getActiveScanId(): string | null {
    const value = safeGet(STORAGE_KEYS.ACTIVE_SCAN_ID);
    return value && value.trim() ? value.trim() : null;
  },

  setActiveScanId(scanId: string | null): void {
    if (!scanId || !scanId.trim()) {
      safeRemove(STORAGE_KEYS.ACTIVE_SCAN_ID);
      return;
    }
    safeSet(STORAGE_KEYS.ACTIVE_SCAN_ID, scanId.trim());
  },

  getActiveTab(): WorkspaceTab {
    const raw = safeGet(STORAGE_KEYS.ACTIVE_TAB) as WorkspaceTab | null;
    if (raw && VALID_TABS.has(raw)) {
      return raw;
    }
    return "workbench";
  },

  setActiveTab(tab: WorkspaceTab): void {
    safeSet(STORAGE_KEYS.ACTIVE_TAB, tab);
  },

  getSidebarCollapsed(): boolean {
    return safeGet(STORAGE_KEYS.SIDEBAR_COLLAPSED) === "true";
  },

  setSidebarCollapsed(collapsed: boolean): void {
    safeSet(STORAGE_KEYS.SIDEBAR_COLLAPSED, collapsed ? "true" : "false");
  },

  clearAuthSession(): void {
    safeRemove(STORAGE_KEYS.TOKEN);
    safeRemove(STORAGE_KEYS.USER);
    safeRemove(STORAGE_KEYS.ACTIVE_SCAN_ID);
    safeRemove(STORAGE_KEYS.ACTIVE_TAB);
  },
};

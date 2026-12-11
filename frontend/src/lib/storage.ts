import type { ScanRecord, UserResponse, WorkspaceTab } from "../types/api";

export const STORAGE_KEYS = {
  TOKEN: "neuroxai_token",
  USER: "neuroxai_user",
  ACTIVE_SCAN_ID: "neuroxai_active_scan_id",
  ACTIVE_SCAN_CACHE: "neuroxai_active_scan_cache",
  ACTIVE_TAB: "neuroxai_active_tab",
  SIDEBAR_COLLAPSED: "neuroxai_sidebar_collapsed",
} as const;

export interface ActiveScanCacheSnapshot {
  scan_id: string;
  filename: string;
  image_url: string;
  clahe_url: string;
  gradcam_url: string;
  predicted_class: string;
  confidence: number;
  probabilities: Record<string, number>;
  tesla_strength: string;
  scan_code: string;
  patient_label: string;
  doctor_name: string;
  selected_features: number;
  total_features: number;
  inference_time_ms: number;
  created_at: string;
  thumbnail_data_url?: string;
}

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

function safeSet(key: string, value: string): boolean {
  try {
    window.localStorage.setItem(key, value);
    return true;
  } catch {
    // Handle QuotaExceededError or private browsing storage restrictions gracefully
    return false;
  }
}

async function compressImageToThumbnailDataUrl(sourceUrl: string): Promise<string | undefined> {
  if (typeof window === "undefined" || !sourceUrl) return undefined;
  return await new Promise<string | undefined>((resolve) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    const timer = window.setTimeout(() => resolve(undefined), 2500);
    img.onload = () => {
      window.clearTimeout(timer);
      try {
        const canvas = document.createElement("canvas");
        canvas.width = 112;
        canvas.height = 112;
        const ctx = canvas.getContext("2d");
        if (!ctx) {
          resolve(undefined);
          return;
        }
        ctx.drawImage(img, 0, 0, 112, 112);
        resolve(canvas.toDataURL("image/jpeg", 0.68));
      } catch {
        resolve(undefined);
      }
    };
    img.onerror = () => {
      window.clearTimeout(timer);
      resolve(undefined);
    };
    img.src = sourceUrl;
  });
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

  getActiveScanCache(): ActiveScanCacheSnapshot | null {
    const raw = safeGet(STORAGE_KEYS.ACTIVE_SCAN_CACHE);
    if (!raw) return null;
    try {
      const parsed = JSON.parse(raw) as ActiveScanCacheSnapshot;
      if (!parsed || typeof parsed.scan_id !== "string" || typeof parsed.predicted_class !== "string") {
        return null;
      }
      return parsed;
    } catch {
      return null;
    }
  },

  setActiveScanCache(snapshot: ActiveScanCacheSnapshot | null): void {
    if (!snapshot) {
      safeRemove(STORAGE_KEYS.ACTIVE_SCAN_CACHE);
      return;
    }
    const ok = safeSet(STORAGE_KEYS.ACTIVE_SCAN_CACHE, JSON.stringify(snapshot));
    if (!ok && snapshot.thumbnail_data_url) {
      // Retry without compressed thumbnail if browser storage quota is nearly full
      const slim = { ...snapshot, thumbnail_data_url: undefined };
      safeSet(STORAGE_KEYS.ACTIVE_SCAN_CACHE, JSON.stringify(slim));
    }
  },

  async cacheScanSnapshot(scan: ScanRecord, resolvedPreviewUrl?: string): Promise<void> {
    const baseSnapshot: ActiveScanCacheSnapshot = {
      scan_id: scan.scan_id,
      filename: scan.original_filename,
      image_url: scan.raw_image_url,
      clahe_url: scan.clahe_image_url,
      gradcam_url: scan.gradcam_image_url,
      predicted_class: scan.predicted_class,
      confidence: scan.confidence,
      probabilities: scan.probabilities,
      tesla_strength: scan.tesla_strength,
      scan_code: scan.scan_code,
      patient_label: scan.patient_label,
      doctor_name: scan.doctor_name,
      selected_features: scan.selected_features,
      total_features: scan.total_features,
      inference_time_ms: scan.inference_time_ms,
      created_at: scan.created_at,
    };
    this.setActiveScanCache(baseSnapshot);

    if (resolvedPreviewUrl) {
      const thumb = await compressImageToThumbnailDataUrl(resolvedPreviewUrl);
      if (thumb) {
        this.setActiveScanCache({ ...baseSnapshot, thumbnail_data_url: thumb });
      }
    }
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
    safeRemove(STORAGE_KEYS.ACTIVE_SCAN_CACHE);
    safeRemove(STORAGE_KEYS.ACTIVE_TAB);
  },
};

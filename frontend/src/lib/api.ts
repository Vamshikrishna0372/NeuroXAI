import type {
  AdminArtifactsStatusResponse,
  AdminOverview,
  AdminScanDeleteResponse,
  AdminUserItem,
  BenchmarksData,
  ClinicalNotesUpdateRequest,
  HealthStatus,
  LesionAnnotation,
  PasswordChangePayload,
  PasswordChangeResponse,
  PeerReviewUpdateRequest,
  ProfileUpdatePayload,
  ScanRecord,
  StressTestRequest,
  StressTestResponse,
  TokenResponse,
  UserLoginPayload,
  UserRegisterPayload,
  UserResponse,
  UserRole,
  UserRoleUpdateResponse,
  UserStatusToggleResponse,
} from "../types/api";
import { sessionStorageSync } from "./storage";

const DEFAULT_PRODUCTION_API_URL = "https://neuroxai-v0vt.onrender.com";

function resolveApiBaseUrl(): string {
  const configured = (import.meta.env.VITE_API_BASE_URL ?? "").trim().replace(/\/+$/, "");
  const isLocalBrowser =
    typeof window !== "undefined" &&
    (window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1");
  const pointsToLocalBackend = /^https?:\/\/(localhost|127\.0\.0\.1)(:\d+)?$/i.test(configured);

  if (isLocalBrowser) {
    // Route local dev/preview cleanly through Vite's /api and /uploads proxy unless overridden to remote
    return !configured || pointsToLocalBackend ? "" : configured;
  }

  // Non-localhost deployments (Vercel production & previews): never target localhost
  if (configured && !pointsToLocalBackend) {
    return configured;
  }
  return DEFAULT_PRODUCTION_API_URL;
}

export const API_BASE_URL = resolveApiBaseUrl();

export type ServerWakeStatus = "idle" | "waking" | "ready" | "offline";
type ServerWakeListener = (state: { status: ServerWakeStatus; message: string | null }) => void;
const wakeListeners = new Set<ServerWakeListener>();
let currentWakeState: { status: ServerWakeStatus; message: string | null } = {
  status: "idle",
  message: null,
};

function notifyWakeState(status: ServerWakeStatus, message: string | null): void {
  if (currentWakeState.status === status && currentWakeState.message === message) return;
  currentWakeState = { status, message };
  for (const listener of wakeListeners) {
    listener(currentWakeState);
  }
}

export function subscribeServerWakeState(listener: ServerWakeListener): () => void {
  wakeListeners.add(listener);
  listener(currentWakeState);
  return () => {
    wakeListeners.delete(listener);
  };
}

export class ApiError extends Error {
  readonly status: number;
  readonly detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

type UnauthorizedHandler = () => void;
let unauthorizedHandler: UnauthorizedHandler | null = null;

export function setUnauthorizedHandler(handler: UnauthorizedHandler | null): void {
  unauthorizedHandler = handler;
}

export function buildApiUrl(path: string): string {
  const normalized = path.startsWith("/") ? path : `/${path}`;
  return API_BASE_URL ? `${API_BASE_URL}${normalized}` : normalized;
}

export function resolveMediaUrl(relativeOrAbsoluteUrl: string): string {
  if (!relativeOrAbsoluteUrl) return "";
  if (
    relativeOrAbsoluteUrl.startsWith("http://") ||
    relativeOrAbsoluteUrl.startsWith("https://") ||
    relativeOrAbsoluteUrl.startsWith("data:")
  ) {
    return relativeOrAbsoluteUrl;
  }
  const normalized = relativeOrAbsoluteUrl.startsWith("/")
    ? relativeOrAbsoluteUrl
    : `/${relativeOrAbsoluteUrl}`;
  return API_BASE_URL ? `${API_BASE_URL}${normalized}` : normalized;
}

export const resolveAssetUrl = resolveMediaUrl;

async function extractErrorDetail(response: Response): Promise<string> {
  try {
    const data = (await response.json()) as {
      detail?: string | Array<{ msg?: string; loc?: Array<string | number> }>;
    };
    if (typeof data.detail === "string" && data.detail.trim()) {
      return data.detail;
    }
    if (Array.isArray(data.detail) && data.detail.length > 0) {
      return data.detail
        .map((item) => item.msg || "Validation error")
        .join("; ");
    }
  } catch {
    // Fallback to HTTP status text
  }
  return response.statusText || `Request failed with status ${response.status}`;
}

interface CacheEntry {
  expiresAt: number;
  data: unknown;
}

const inflightGets = new Map<string, Promise<unknown>>();
const responseCache = new Map<string, CacheEntry>();

function invalidateCacheByPrefix(prefix: string): void {
  for (const key of responseCache.keys()) {
    if (key.startsWith(prefix)) {
      responseCache.delete(key);
    }
  }
}

export function clearApiCache(): void {
  responseCache.clear();
  inflightGets.clear();
}

interface RequestOptions extends RequestInit {
  skipAuth?: boolean;
  skipUnauthorizedCallback?: boolean;
  cacheTtlMs?: number;
}

async function requestJson<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const {
    skipAuth = false,
    skipUnauthorizedCallback = false,
    cacheTtlMs = 0,
    headers,
    ...rest
  } = options;
  const method = (rest.method ?? "GET").toUpperCase();
  const token = !skipAuth ? sessionStorageSync.getToken() : null;
  const cacheKey = `${method}:${path}:${token ? token.slice(-12) : "anon"}`;

  if (method === "GET" && cacheTtlMs > 0) {
    const cached = responseCache.get(cacheKey);
    if (cached && Date.now() < cached.expiresAt) {
      return cached.data as T;
    }
    const existingInflight = inflightGets.get(cacheKey);
    if (existingInflight) {
      return (await existingInflight) as T;
    }
  }

  const execute = async (): Promise<T> => {
    const mergedHeaders = new Headers(headers);

    if (!(rest.body instanceof FormData) && !mergedHeaders.has("Content-Type")) {
      mergedHeaders.set("Content-Type", "application/json");
    }

    if (!skipAuth && token) {
      mergedHeaders.set("Authorization", `Bearer ${token}`);
    }

    let response: Response | null = null;
    const isIdempotentGet = method === "GET";
    const retryDelaysMs = isIdempotentGet ? [3000, 6000, 9000] : [3000];
    const maxAttempts = retryDelaysMs.length + 1;

    for (let attempt = 0; attempt < maxAttempts; attempt += 1) {
      try {
        const res = await fetch(buildApiUrl(path), {
          ...rest,
          headers: mergedHeaders,
        });
        if ((res.status === 502 || res.status === 503 || res.status === 504) && attempt < retryDelaysMs.length) {
          notifyWakeState(
            "waking",
            "Waking clinical inference server (cold start may take 30–50s on first request)..."
          );
          await new Promise((resolve) => window.setTimeout(resolve, retryDelaysMs[attempt]));
          continue;
        }
        response = res;
        notifyWakeState("ready", null);
        break;
      } catch {
        if (attempt < retryDelaysMs.length) {
          notifyWakeState(
            "waking",
            "Waking clinical inference server (cold start may take 30–50s on first request)..."
          );
          await new Promise((resolve) => window.setTimeout(resolve, retryDelaysMs[attempt]));
          continue;
        }
        notifyWakeState("offline", "Clinical server unavailable");
        const hint =
          typeof window !== "undefined" &&
          (window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1")
            ? "Unable to reach NeuroXAI backend server. Ensure uvicorn is running on port 8000 or wait for startup."
            : "Unable to reach NeuroXAI clinical server (cold start can take 30–50s). Please retry in a few seconds.";
        throw new ApiError(0, hint);
      }
    }

    if (!response) {
      throw new ApiError(503, "NeuroXAI backend did not respond in time.");
    }

    if (!response.ok) {
      const detail = await extractErrorDetail(response);
      if (response.status === 401 && !skipUnauthorizedCallback) {
        clearApiCache();
        sessionStorageSync.clearAuthSession();
        unauthorizedHandler?.();
      }
      throw new ApiError(response.status, detail);
    }

    const parsed = (await response.json()) as T;
    if (method === "GET" && cacheTtlMs > 0) {
      responseCache.set(cacheKey, {
        expiresAt: Date.now() + cacheTtlMs,
        data: parsed,
      });
    }
    return parsed;
  };

  if (method === "GET" && cacheTtlMs > 0) {
    const pending = execute().finally(() => {
      inflightGets.delete(cacheKey);
    });
    inflightGets.set(cacheKey, pending);
    return (await pending) as T;
  }

  return execute();
}

export const apiClient = {
  clearCache(): void {
    clearApiCache();
  },

  getHealth(): Promise<HealthStatus> {
    return requestJson<HealthStatus>("/api/health", {
      method: "GET",
      skipAuth: true,
      skipUnauthorizedCallback: true,
    });
  },

  warmupServer(): void {
    if (typeof window === "undefined") return;
    const isLocal =
      window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1";
    if (isLocal && !API_BASE_URL) {
      return;
    }
    void fetch(buildApiUrl("/api/health"), { method: "GET" }).catch(() => {});
  },

  login(payload: UserLoginPayload): Promise<TokenResponse> {
    return requestJson<TokenResponse>("/api/auth/login", {
      method: "POST",
      body: JSON.stringify(payload),
      skipAuth: true,
      skipUnauthorizedCallback: true,
    });
  },

  register(payload: UserRegisterPayload): Promise<TokenResponse> {
    return requestJson<TokenResponse>("/api/auth/register", {
      method: "POST",
      body: JSON.stringify(payload),
      skipAuth: true,
      skipUnauthorizedCallback: true,
    });
  },

  loginWithGoogle(
    payload: string | { credential?: string; access_token?: string }
  ): Promise<TokenResponse> {
    const body = typeof payload === "string" ? { credential: payload } : payload;
    return requestJson<TokenResponse>("/api/auth/google", {
      method: "POST",
      body: JSON.stringify(body),
      skipAuth: true,
      skipUnauthorizedCallback: true,
    });
  },

  getMe(): Promise<UserResponse> {
    return requestJson<UserResponse>("/api/auth/me", {
      method: "GET",
    });
  },

  async updateUserProfile(payload: ProfileUpdatePayload): Promise<UserResponse> {
    const res = await requestJson<UserResponse>("/api/auth/profile", {
      method: "PATCH",
      body: JSON.stringify(payload),
    });
    invalidateCacheByPrefix("GET:/api/admin/");
    return res;
  },

  changeUserPassword(payload: PasswordChangePayload): Promise<PasswordChangeResponse> {
    return requestJson<PasswordChangeResponse>("/api/auth/password", {
      method: "PATCH",
      body: JSON.stringify(payload),
    });
  },

  async analyzeScan(formData: FormData): Promise<ScanRecord> {
    const res = await requestJson<ScanRecord>("/api/analyze", {
      method: "POST",
      body: formData,
    });
    invalidateCacheByPrefix("GET:/api/history");
    invalidateCacheByPrefix("GET:/api/admin/");
    return res;
  },

  getHistory(params?: {
    tumor_class?: string;
    search?: string;
    flagged_only?: boolean;
    limit?: number;
  }): Promise<ScanRecord[]> {
    const searchParams = new URLSearchParams();
    if (params?.tumor_class) searchParams.set("tumor_class", params.tumor_class);
    if (params?.search) searchParams.set("search", params.search);
    if (params?.flagged_only) searchParams.set("flagged_only", "true");
    if (params?.limit) searchParams.set("limit", String(params.limit));
    const qs = searchParams.toString();
    return requestJson<ScanRecord[]>(`/api/history${qs ? `?${qs}` : ""}`, {
      method: "GET",
      cacheTtlMs: 10_000,
    });
  },

  fetchScanHistory(params?: {
    tumor_class?: string;
    search?: string;
    flagged_only?: boolean;
    limit?: number;
  }): Promise<ScanRecord[]> {
    return this.getHistory(params);
  },

  async updateScanPeerReview(
    scanId: string,
    payload: PeerReviewUpdateRequest
  ): Promise<ScanRecord> {
    const res = await requestJson<ScanRecord>(
      `/api/scans/${encodeURIComponent(scanId)}/peer-review`,
      {
        method: "PATCH",
        body: JSON.stringify(payload),
      }
    );
    invalidateCacheByPrefix("GET:/api/history");
    invalidateCacheByPrefix("GET:/api/scans/");
    invalidateCacheByPrefix("GET:/api/admin/");
    return res;
  },

  getScanDetail(scanId: string): Promise<ScanRecord> {
    return requestJson<ScanRecord>(`/api/scans/${encodeURIComponent(scanId)}`, {
      method: "GET",
    });
  },

  runStressTest(scanId: string, payload: StressTestRequest): Promise<StressTestResponse> {
    return requestJson<StressTestResponse>(
      `/api/scans/${encodeURIComponent(scanId)}/stress-test`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      }
    );
  },

  async updateScanNotes(scanId: string, payload: ClinicalNotesUpdateRequest): Promise<ScanRecord> {
    const res = await requestJson<ScanRecord>(`/api/scans/${encodeURIComponent(scanId)}/notes`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    });
    invalidateCacheByPrefix("GET:/api/history");
    invalidateCacheByPrefix("GET:/api/scans/");
    return res;
  },

  async updateScanAnnotations(
    scanId: string,
    annotations: LesionAnnotation[]
  ): Promise<ScanRecord> {
    const res = await requestJson<ScanRecord>(
      `/api/scans/${encodeURIComponent(scanId)}/annotations`,
      {
        method: "PATCH",
        body: JSON.stringify({ annotations }),
      }
    );
    invalidateCacheByPrefix("GET:/api/history");
    invalidateCacheByPrefix("GET:/api/scans/");
    return res;
  },

  async deleteScan(scanId: string): Promise<AdminScanDeleteResponse> {
    const res = await requestJson<AdminScanDeleteResponse>(
      `/api/scans/${encodeURIComponent(scanId)}`,
      {
        method: "DELETE",
      }
    );
    invalidateCacheByPrefix("GET:/api/history");
    invalidateCacheByPrefix("GET:/api/scans/");
    invalidateCacheByPrefix("GET:/api/admin/");
    return res;
  },

  async downloadScanPdf(scanId: string): Promise<{ blob: Blob; filename: string }> {
    const token = sessionStorageSync.getToken();
    const headers = new Headers();
    if (token) {
      headers.set("Authorization", `Bearer ${token}`);
    }

    const response = await fetch(buildApiUrl(`/api/scans/${encodeURIComponent(scanId)}/pdf`), {
      method: "GET",
      headers,
    });
    if (!response.ok) {
      const detail = await extractErrorDetail(response);
      if (response.status === 401) {
        sessionStorageSync.clearAuthSession();
        unauthorizedHandler?.();
      }
      throw new ApiError(response.status, detail);
    }

    const disposition = response.headers.get("Content-Disposition") ?? "";
    const match = disposition.match(/filename="?([^"]+)"?/i);
    const filename = match?.[1] ?? `NeuroXAI_Report_${scanId}.pdf`;
    const blob = await response.blob();
    return { blob, filename };
  },

  async downloadCaseBundleZip(scanId: string): Promise<{ blob: Blob; filename: string }> {
    const token = sessionStorageSync.getToken();
    const headers = new Headers();
    if (token) {
      headers.set("Authorization", `Bearer ${token}`);
    }

    const response = await fetch(
      buildApiUrl(`/api/scans/${encodeURIComponent(scanId)}/bundle`),
      {
        method: "GET",
        headers,
      }
    );
    if (!response.ok) {
      const detail = await extractErrorDetail(response);
      if (response.status === 401) {
        clearApiCache();
        sessionStorageSync.clearAuthSession();
        unauthorizedHandler?.();
      }
      throw new ApiError(response.status, detail);
    }

    const disposition = response.headers.get("Content-Disposition") ?? "";
    const match = disposition.match(/filename="?([^"]+)"?/i);
    const filename = match?.[1] ?? `NeuroXAI_CaseBundle_${scanId}.zip`;
    const blob = await response.blob();
    return { blob, filename };
  },

  getBenchmarks(options?: { skipAuth?: boolean }): Promise<BenchmarksData> {
    const skipAuth = Boolean(options?.skipAuth);
    return requestJson<BenchmarksData>("/api/benchmarks", {
      method: "GET",
      skipAuth,
      skipUnauthorizedCallback: skipAuth,
      cacheTtlMs: 60_000,
    });
  },

  getAdminOverview(): Promise<AdminOverview> {
    return requestJson<AdminOverview>("/api/admin/overview", {
      method: "GET",
    });
  },

  getAdminUsers(): Promise<AdminUserItem[]> {
    return requestJson<AdminUserItem[]>("/api/admin/users", {
      method: "GET",
    });
  },

  async toggleAdminUser(userId: string): Promise<UserStatusToggleResponse> {
    const res = await requestJson<UserStatusToggleResponse>(
      `/api/admin/users/${encodeURIComponent(userId)}/toggle`,
      { method: "PATCH" }
    );
    invalidateCacheByPrefix("GET:/api/admin/");
    return res;
  },

  async updateAdminUserRole(
    userId: string,
    role: UserRole
  ): Promise<UserRoleUpdateResponse> {
    const res = await requestJson<UserRoleUpdateResponse>(
      `/api/admin/users/${encodeURIComponent(userId)}/role`,
      {
        method: "PATCH",
        body: JSON.stringify({ role }),
      }
    );
    invalidateCacheByPrefix("GET:/api/admin/");
    return res;
  },

  async deleteAdminScan(scanId: string): Promise<AdminScanDeleteResponse> {
    const res = await requestJson<AdminScanDeleteResponse>(
      `/api/admin/scans/${encodeURIComponent(scanId)}`,
      { method: "DELETE" }
    );
    invalidateCacheByPrefix("GET:/api/history");
    invalidateCacheByPrefix("GET:/api/scans/");
    invalidateCacheByPrefix("GET:/api/admin/");
    return res;
  },

  getAdminArtifacts(): Promise<AdminArtifactsStatusResponse> {
    return requestJson<AdminArtifactsStatusResponse>("/api/admin/artifacts", {
      method: "GET",
    });
  },

  async reloadAdminArtifacts(): Promise<AdminArtifactsStatusResponse> {
    const res = await requestJson<AdminArtifactsStatusResponse>("/api/admin/artifacts/reload", {
      method: "POST",
    });
    invalidateCacheByPrefix("GET:/api/admin/");
    invalidateCacheByPrefix("GET:/api/benchmarks");
    return res;
  },
};

import React, { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";
import { ApiError, apiClient, setUnauthorizedHandler } from "../lib/api";
import { sessionStorageSync } from "../lib/storage";
import type { UserLoginPayload, UserRegisterPayload, UserResponse } from "../types/api";

type GoogleLoginInput = string | { credential?: string; access_token?: string };

interface AuthContextValue {
  user: UserResponse | null;
  token: string | null;
  isAuthenticated: boolean;
  isValidatingSession: boolean;
  authError: string | null;
  clearAuthError: () => void;
  login: (payload: UserLoginPayload) => Promise<UserResponse>;
  register: (payload: UserRegisterPayload) => Promise<UserResponse>;
  loginWithGoogle: (payload: GoogleLoginInput) => Promise<UserResponse>;
  refreshUser: (updatedUser: UserResponse) => void;
  logout: () => void;
}

const AuthContext = createContext<AuthContextValue | undefined>(undefined);

const OAUTH_STATE_KEY = "neuroxai_oauth_state";

function extractOAuthRedirectParams(): {
  accessToken: string | null;
  error: string | null;
  errorDescription: string | null;
  state: string | null;
} {
  if (typeof window === "undefined") {
    return { accessToken: null, error: null, errorDescription: null, state: null };
  }
  const hashRaw = window.location.hash.startsWith("#")
    ? window.location.hash.slice(1)
    : window.location.hash;
  const hashParams = new URLSearchParams(hashRaw);
  const queryParams = new URLSearchParams(window.location.search);

  const accessToken = hashParams.get("access_token");
  const error = hashParams.get("error") ?? queryParams.get("error");
  const errorDescription =
    hashParams.get("error_description") ?? queryParams.get("error_description");
  const state = hashParams.get("state") ?? queryParams.get("state");

  if (accessToken || error) {
    window.history.replaceState(null, "", window.location.pathname);
  }
  return { accessToken, error, errorDescription, state };
}

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [token, setToken] = useState<string | null>(() => sessionStorageSync.getToken());
  const [user, setUser] = useState<UserResponse | null>(() => sessionStorageSync.getUser());
  const [authError, setAuthError] = useState<string | null>(null);
  const [isValidatingSession, setIsValidatingSession] = useState<boolean>(() => {
    if (typeof window !== "undefined" && window.location.hash.includes("access_token=")) {
      return true;
    }
    return Boolean(sessionStorageSync.getToken());
  });

  const clearAuthError = useCallback(() => {
    setAuthError(null);
  }, []);

  const logout = useCallback(() => {
    sessionStorageSync.clearAuthSession();
    setToken(null);
    setUser(null);
  }, []);

  useEffect(() => {
    setUnauthorizedHandler(logout);
    return () => setUnauthorizedHandler(null);
  }, [logout]);

  useEffect(() => {
    let active = true;
    const oauthRedirect = extractOAuthRedirectParams();
    const storedToken = sessionStorageSync.getToken();

    if (oauthRedirect.error) {
      sessionStorage.removeItem(OAUTH_STATE_KEY);
      const readable = oauthRedirect.errorDescription
        ? `${oauthRedirect.error}: ${oauthRedirect.errorDescription}`
        : `Google OAuth redirect returned ${oauthRedirect.error}. Ensure ${window.location.origin} is added under Authorised Redirect URIs.`;
      setAuthError(readable);
      setIsValidatingSession(false);
      return;
    }

    if (oauthRedirect.accessToken) {
      const expectedState = sessionStorage.getItem(OAUTH_STATE_KEY);
      sessionStorage.removeItem(OAUTH_STATE_KEY);
      if (expectedState && oauthRedirect.state && expectedState !== oauthRedirect.state) {
        setAuthError("Google OAuth state verification failed. Please retry Sign In.");
        setIsValidatingSession(false);
        return;
      }

      setIsValidatingSession(true);
      (async () => {
        try {
          const res = await apiClient.loginWithGoogle({
            access_token: oauthRedirect.accessToken ?? undefined,
          });
          if (!active) return;
          sessionStorageSync.setToken(res.access_token);
          sessionStorageSync.setUser(res.user);
          setToken(res.access_token);
          setUser(res.user);
          setAuthError(null);
        } catch (err) {
          if (!active) return;
          setAuthError(
            err instanceof ApiError
              ? err.detail
              : "Google authentication redirect failed. Please retry."
          );
        } finally {
          if (active) setIsValidatingSession(false);
        }
      })();

      return () => {
        active = false;
      };
    }

    if (!storedToken) {
      setIsValidatingSession(false);
      return;
    }

    (async () => {
      try {
        const freshUser = await apiClient.getMe();
        if (!active) return;
        sessionStorageSync.setUser(freshUser);
        setUser(freshUser);
        setToken(storedToken);
      } catch (err) {
        if (!active) return;
        if (err instanceof ApiError && (err.status === 401 || err.status === 403)) {
          sessionStorageSync.clearAuthSession();
          setToken(null);
          setUser(null);
        }
      } finally {
        if (active) {
          setIsValidatingSession(false);
        }
      }
    })();

    return () => {
      active = false;
    };
  }, []);

  const login = useCallback(async (payload: UserLoginPayload): Promise<UserResponse> => {
    const res = await apiClient.login(payload);
    sessionStorageSync.setToken(res.access_token);
    sessionStorageSync.setUser(res.user);
    setToken(res.access_token);
    setUser(res.user);
    return res.user;
  }, []);

  const register = useCallback(async (payload: UserRegisterPayload): Promise<UserResponse> => {
    const res = await apiClient.register(payload);
    sessionStorageSync.setToken(res.access_token);
    sessionStorageSync.setUser(res.user);
    setToken(res.access_token);
    setUser(res.user);
    return res.user;
  }, []);

  const loginWithGoogle = useCallback(async (payload: GoogleLoginInput): Promise<UserResponse> => {
    const res = await apiClient.loginWithGoogle(payload);
    sessionStorageSync.setToken(res.access_token);
    sessionStorageSync.setUser(res.user);
    setToken(res.access_token);
    setUser(res.user);
    return res.user;
  }, []);

  const refreshUser = useCallback((updatedUser: UserResponse) => {
    sessionStorageSync.setUser(updatedUser);
    setUser(updatedUser);
  }, []);

  const value = useMemo<AuthContextValue>(
    () => ({
      user,
      token,
      isAuthenticated: Boolean(token && user),
      isValidatingSession,
      authError,
      clearAuthError,
      login,
      register,
      loginWithGoogle,
      refreshUser,
      logout,
    }),
    [
      user,
      token,
      isValidatingSession,
      authError,
      clearAuthError,
      login,
      register,
      loginWithGoogle,
      refreshUser,
      logout,
    ]
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error("useAuth must be used inside an AuthProvider.");
  }
  return ctx;
}

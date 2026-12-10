import React, { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";
import { ApiError, apiClient, setUnauthorizedHandler } from "../lib/api";
import { sessionStorageSync } from "../lib/storage";
import type { UserLoginPayload, UserRegisterPayload, UserResponse } from "../types/api";

interface AuthContextValue {
  user: UserResponse | null;
  token: string | null;
  isAuthenticated: boolean;
  isValidatingSession: boolean;
  login: (payload: UserLoginPayload) => Promise<UserResponse>;
  register: (payload: UserRegisterPayload) => Promise<UserResponse>;
  loginWithGoogle: (credential: string) => Promise<UserResponse>;
  refreshUser: (updatedUser: UserResponse) => void;
  logout: () => void;
}

const AuthContext = createContext<AuthContextValue | undefined>(undefined);

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [token, setToken] = useState<string | null>(() => sessionStorageSync.getToken());
  const [user, setUser] = useState<UserResponse | null>(() => sessionStorageSync.getUser());
  const [isValidatingSession, setIsValidatingSession] = useState<boolean>(() =>
    Boolean(sessionStorageSync.getToken())
  );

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
    const storedToken = sessionStorageSync.getToken();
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

  const loginWithGoogle = useCallback(async (credential: string): Promise<UserResponse> => {
    const res = await apiClient.loginWithGoogle(credential);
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
      login,
      register,
      loginWithGoogle,
      refreshUser,
      logout,
    }),
    [user, token, isValidatingSession, login, register, loginWithGoogle, refreshUser, logout]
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

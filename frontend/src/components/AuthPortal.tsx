import React, { useEffect, useRef, useState } from "react";
import { useGoogleOAuth, type CredentialResponse } from "@react-oauth/google";
import { AnimatePresence, motion, useReducedMotion } from "framer-motion";
import {
  Activity,
  AlertCircle,
  ArrowLeft,
  ArrowRight,
  Eye,
  EyeOff,
  Loader2,
  Lock,
  LogIn,
  Mail,
  ShieldCheck,
  Stethoscope,
  User,
  UserPlus,
} from "lucide-react";
import { useAuth } from "../context/AuthContext";
import { ApiError, apiClient, subscribeServerWakeState } from "../lib/api";
import { ArchitectureNodeExplorer } from "./ui/ArchitectureNodeExplorer";
import { Brain3DLocalizationStage } from "./ui/Brain3DLocalizationStage";
import { SpatialTiltStage } from "./ui/SpatialTiltStage";

type AuthMode = "login" | "register";

interface AuthPortalProps {
  initialMode?: AuthMode;
  onBackToLanding?: () => void;
}

const GOOGLE_CLIENT_ID = (import.meta.env.VITE_GOOGLE_CLIENT_ID ?? "").trim();

interface GoogleAccountsIdApi {
  initialize: (config: {
    client_id: string;
    callback: (response: CredentialResponse) => void;
    ux_mode?: "popup" | "redirect";
  }) => void;
  renderButton: (
    parent: HTMLElement,
    options: {
      type?: "standard" | "icon";
      theme?: "outline" | "filled_blue" | "filled_black";
      size?: "large" | "medium" | "small";
      text?: "signin_with" | "signup_with" | "continue_with" | "signin";
      shape?: "rectangular" | "pill" | "circle" | "square";
      width?: string | number;
    }
  ) => void;
}

declare global {
  interface Window {
    google?: {
      accounts?: {
        id?: GoogleAccountsIdApi;
      };
    };
  }
}

let gsiInitializedClientId: string | null = null;
let activeGoogleCredentialHandler: ((response: CredentialResponse) => void) | null = null;

function SingleInitGoogleButton({
  onSuccess,
  onError,
}: {
  onSuccess: (response: CredentialResponse) => void;
  onError: () => void;
}) {
  const { clientId, scriptLoadedSuccessfully } = useGoogleOAuth();
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    activeGoogleCredentialHandler = (response: CredentialResponse) => {
      if (!response?.credential) {
        onError();
        return;
      }
      onSuccess(response);
    };
  }, [onSuccess, onError]);

  useEffect(() => {
    if (!scriptLoadedSuccessfully || !clientId || clientId === "unconfigured") return;
    const gsi = window.google?.accounts?.id;
    const container = containerRef.current;
    if (!gsi || !container) return;

    // Guard against React StrictMode double-mounts and Sign In / Landing toggles
    if (gsiInitializedClientId !== clientId) {
      gsi.initialize({
        client_id: clientId,
        callback: (response) => {
          activeGoogleCredentialHandler?.(response);
        },
        ux_mode: "popup",
      });
      gsiInitializedClientId = clientId;
    }

    container.replaceChildren();
    gsi.renderButton(container, {
      type: "standard",
      theme: "outline",
      size: "large",
      text: "continue_with",
      shape: "rectangular",
      width: 384,
    });
  }, [clientId, scriptLoadedSuccessfully]);

  return (
    <div
      ref={containerRef}
      className="flex min-h-[48px] w-full items-center justify-center overflow-hidden rounded-xl"
    />
  );
}

function detectMobileOAuthViewport(): boolean {
  if (typeof window === "undefined") return false;
  return window.matchMedia("(max-width: 767px), (pointer: coarse)").matches;
}

export function AuthPortal({ initialMode = "login", onBackToLanding }: AuthPortalProps) {
  const { login, register, loginWithGoogle, authError, clearAuthError } = useAuth();
  const shouldReduceMotion = useReducedMotion();
  const [mode, setMode] = useState<AuthMode>(initialMode);

  const [fullName, setFullName] = useState("");
  const [specialization, setSpecialization] = useState("Neuroradiology");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);

  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [showGoogleOriginTip, setShowGoogleOriginTip] = useState(false);
  const [wakeMessage, setWakeMessage] = useState<string | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [isMobileOAuth, setIsMobileOAuth] = useState<boolean>(detectMobileOAuthViewport);

  useEffect(() => {
    if (authError) {
      setErrorMessage(authError);
      setShowGoogleOriginTip(true);
    }
  }, [authError]);

  useEffect(() => {
    if (typeof window === "undefined") return;
    const mq = window.matchMedia("(max-width: 767px), (pointer: coarse)");
    const sync = () => setIsMobileOAuth(mq.matches);
    sync();
    mq.addEventListener("change", sync);
    return () => mq.removeEventListener("change", sync);
  }, []);

  useEffect(() => {
    setMode(initialMode);
  }, [initialMode]);

  useEffect(() => {
    const unsubscribe = subscribeServerWakeState((state) => {
      setWakeMessage(state.status === "waking" ? state.message : null);
    });
    // Defer optional remote Render warm-up after first paint so local UI renders instantaneously
    const timer = window.setTimeout(() => {
      apiClient.warmupServer();
    }, 150);
    return () => {
      window.clearTimeout(timer);
      unsubscribe();
    };
  }, []);

  const handleModeSwitch = (nextMode: AuthMode) => {
    setMode(nextMode);
    setErrorMessage(null);
    setShowGoogleOriginTip(false);
    clearAuthError();
  };

  const handleSubmit = async (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    setErrorMessage(null);

    const trimmedEmail = email.trim();
    if (!trimmedEmail) {
      setErrorMessage("Please enter your clinical email address.");
      return;
    }
    if (!password) {
      setErrorMessage("Please enter your password.");
      return;
    }

    if (mode === "register") {
      if (fullName.trim().length < 2) {
        setErrorMessage("Full name must be at least 2 characters.");
        return;
      }
      if (password.length < 8) {
        setErrorMessage("Password must be at least 8 characters long.");
        return;
      }
    }

    setIsSubmitting(true);
    try {
      if (mode === "login") {
        await login({ email: trimmedEmail, password });
      } else {
        await register({
          full_name: fullName.trim(),
          email: trimmedEmail,
          password,
          specialization: specialization.trim() || "Neuroradiology",
        });
      }
    } catch (err) {
      if (err instanceof ApiError) {
        setErrorMessage(err.detail);
      } else {
        setErrorMessage("Authentication request failed. Please try again.");
      }
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleGoogleSuccess = async (credentialResponse: CredentialResponse) => {
    setErrorMessage(null);
    if (!credentialResponse.credential) {
      setErrorMessage("Google did not return a valid ID credential.");
      return;
    }

    setIsSubmitting(true);
    setShowGoogleOriginTip(false);
    clearAuthError();
    try {
      await loginWithGoogle(credentialResponse.credential);
    } catch (err) {
      if (err instanceof ApiError) {
        setErrorMessage(err.detail);
      } else {
        setErrorMessage("Google authentication failed. Please try again.");
      }
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleMobileGoogleRedirect = () => {
    if (!GOOGLE_CLIENT_ID || typeof window === "undefined") return;
    setErrorMessage(null);
    clearAuthError();
    setShowGoogleOriginTip(false);

    const stateBytes = new Uint8Array(16);
    if (window.crypto?.getRandomValues) {
      window.crypto.getRandomValues(stateBytes);
    }
    const oauthState = Array.from(stateBytes, (b) => b.toString(16).padStart(2, "0")).join("");
    sessionStorage.setItem("neuroxai_oauth_state", oauthState);

    const params = new URLSearchParams({
      client_id: GOOGLE_CLIENT_ID,
      redirect_uri: window.location.origin,
      response_type: "token",
      scope: "openid email profile",
      include_granted_scopes: "true",
      prompt: "select_account",
      state: oauthState,
    });
    window.location.assign(`https://accounts.google.com/o/oauth2/v2/auth?${params.toString()}`);
  };

  return (
    <div className="relative min-h-screen overflow-hidden text-slate-900">
      {/* Subtle floating clinical ambient orbs behind frosted surfaces */}
      <div
        aria-hidden="true"
        className="animate-float-slow pointer-events-none fixed -top-24 -left-24 h-80 w-80 rounded-full bg-[#0D9488]/10 blur-3xl"
      />
      <div
        aria-hidden="true"
        className="animate-pulse-glow pointer-events-none fixed -right-24 bottom-8 h-96 w-96 rounded-full bg-[#0284C7]/10 blur-3xl"
      />
      <div className="relative z-10 mx-auto flex min-h-screen max-w-7xl flex-col lg:grid lg:grid-cols-12">
        {/* Compact Mobile Top Bar (<= 64px) keeping Sign In 100% above fold on < 1024px */}
        <div className="sticky top-0 z-30 flex h-14 items-center justify-between border-b border-slate-200/80 bg-white/85 px-4 backdrop-blur-xl lg:hidden">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-slate-900 text-white">
              <ShieldCheck className="h-4 w-4 text-[#2DD4BF]" aria-hidden="true" />
            </div>
            <span className="text-sm font-bold tracking-tight text-slate-900">
              Clinical Authentication
            </span>
          </div>
          {onBackToLanding && (
            <button
              type="button"
              onClick={onBackToLanding}
              className="inline-flex min-h-[44px] cursor-pointer items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 text-xs font-semibold text-slate-700 hover:bg-slate-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7]"
            >
              <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Overview</span>
            </button>
          )}
        </div>

        {/* Architectural Clinical Overview Panel (order-2 on mobile, order-1 on desktop) */}
        <section
          aria-label="NeuroXAI Architecture Overview"
          className="order-2 flex flex-col justify-between border-t border-slate-200/80 bg-white/75 px-5 py-7 backdrop-blur-md sm:px-10 lg:order-1 lg:col-span-7 lg:border-t-0 lg:border-r lg:px-12 lg:py-6"
        >
          <div>
            <div className="flex items-center justify-between gap-3">
              <div className="flex items-center gap-3">
                <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-slate-900 text-white">
                  <Activity className="h-6 w-6 text-[#2DD4BF]" aria-hidden="true" />
                </div>
                <div>
                  <div className="flex items-center gap-2">
                    <span className="text-xl font-bold tracking-tight text-slate-900">
                      NeuroXAI
                    </span>
                    <span className="rounded-md border border-teal-200 bg-teal-50 px-2 py-0.5 font-mono-telemetry text-xs font-semibold text-teal-900">
                      CLINICAL v1.0
                    </span>
                  </div>
                  <p className="text-xs font-medium text-slate-600">
                    Explainable Brain MRI Classification &amp; Robustness Platform
                  </p>
                </div>
              </div>

              {onBackToLanding && (
                <button
                  type="button"
                  onClick={onBackToLanding}
                  className="hidden min-h-[44px] cursor-pointer items-center gap-1.5 rounded-xl border border-slate-200 bg-white/90 px-3 text-xs font-semibold text-slate-700 transition-colors hover:border-[#0D9488] hover:text-slate-950 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] lg:inline-flex"
                >
                  <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Overview</span>
                </button>
              )}
            </div>

            <div className="mt-5 max-w-xl">
              <h1 className="text-2xl font-bold tracking-tight text-slate-900 sm:text-3xl">
                Precision Neuroradiology Decision Support
              </h1>
              <p className="mt-2.5 text-sm leading-relaxed text-slate-600">
                Classify Glioma, Meningioma, Pituitary, and No-Tumor T1-weighted MRI scans
                using our dual-branch EfficientNet-B0 and Vision Transformer architecture,
                Grey Wolf feature selection, and Grad-CAM lesion localization.
              </p>
            </div>

            <div className="mt-4 space-y-3">
              <SpatialTiltStage maxTiltDeg={4} className="rounded-2xl">
                <ArchitectureNodeExplorer />
              </SpatialTiltStage>

              <Brain3DLocalizationStage
                mode="ambient"
                heightPx={132}
                primaryQuadrant="Left Frontal / Anterior"
                predictedClass="Glioma"
                hotspotCoveragePct={18.5}
              />
            </div>
          </div>

          <div className="mt-10 flex flex-wrap items-center gap-4 border-t border-slate-200 pt-6 text-xs text-slate-600">
            <span className="font-mono-telemetry font-medium text-slate-700">
              CLASSES: GLIOMA • MENINGIOMA • PITUITARY • NO-TUMOR
            </span>
            <span className="hidden text-slate-300 sm:inline">|</span>
            <span>Role-Isolated Clinical Governance (Doctor &amp; Admin)</span>
          </div>
        </section>

        {/* Interactive Auth Portal Card (order-1 above fold on mobile, order-2 right column on desktop) */}
        <section
          aria-label="Clinician Authentication"
          className="order-1 flex items-start justify-center px-4 py-4 sm:px-8 sm:py-6 lg:order-2 lg:col-span-5 lg:items-center lg:px-12 lg:py-10"
        >
          <div className="glass-panel glass-card-hover w-full max-w-md rounded-2xl p-5 sm:p-8">
            {/* Institutional Clinical Mode Switcher */}
            <div
              role="tablist"
              aria-label="Authentication Mode"
              className="grid grid-cols-2 gap-1 rounded-xl border border-slate-200/80 bg-slate-100/90 p-1 shadow-inner"
            >
              {(
                [
                  { id: "login", label: "Sign In", Icon: LogIn },
                  { id: "register", label: "Doctor Registration", Icon: UserPlus },
                ] as const
              ).map(({ id, label, Icon }) => {
                const active = mode === id;
                return (
                  <button
                    key={id}
                    type="button"
                    role="tab"
                    aria-selected={active}
                    onClick={() => handleModeSwitch(id)}
                    className={`relative flex min-h-[44px] cursor-pointer items-center justify-center gap-1.5 rounded-lg px-2 text-xs font-semibold tracking-tight transition-colors duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] sm:text-sm ${
                      active
                        ? "text-slate-900"
                        : "text-slate-600 hover:text-slate-900"
                    }`}
                  >
                    {active && (
                      <motion.span
                        layoutId="auth-mode-indicator"
                        transition={{ type: "spring", stiffness: 380, damping: 32 }}
                        className="absolute inset-0 rounded-lg border border-slate-200/60 bg-white shadow-[0_2px_8px_-2px_rgba(15,23,42,0.12),0_1px_2px_rgba(15,23,42,0.06)]"
                        aria-hidden="true"
                      />
                    )}
                    <Icon
                      className={`relative z-10 h-3.5 w-3.5 shrink-0 ${
                        active ? "text-[#0F4C5C]" : "text-slate-500"
                      }`}
                      aria-hidden="true"
                    />
                    <span className="relative z-10 truncate">{label}</span>
                  </button>
                );
              })}
            </div>

            <div className="mt-4 sm:mt-6">
              <h2 className="text-lg font-bold text-slate-900 sm:text-xl">
                {mode === "login" ? "Clinician & Admin Sign In" : "Create Doctor Account"}
              </h2>
              <p className="mt-0.5 text-xs text-slate-600 sm:mt-1 sm:text-sm">
                {mode === "login"
                  ? "Authenticate with your NeuroXAI credentials to open the MRI workbench."
                  : "Register a verified clinician profile with isolated scan history."}
              </p>
            </div>

            {wakeMessage && (
              <div
                role="status"
                className="mt-4 flex items-center gap-2.5 rounded-xl border border-sky-200 bg-sky-50/90 px-3.5 py-2.5 text-xs font-medium text-sky-950"
              >
                <Loader2 className="h-4 w-4 shrink-0 animate-spin text-[#0284C7]" aria-hidden="true" />
                <span>{wakeMessage}</span>
              </div>
            )}

            {errorMessage && (
              <div
                role="alert"
                className="mt-5 flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 px-3.5 py-3 text-sm text-rose-900"
              >
                <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-700" aria-hidden="true" />
                <span>{errorMessage}</span>
              </div>
            )}

            <AnimatePresence mode="wait" initial={false}>
              <motion.form
                key={mode}
                initial={{ opacity: 0, y: 6 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -6 }}
                transition={{ duration: 0.18, ease: "easeOut" }}
                onSubmit={handleSubmit}
                className="mt-4 space-y-3 sm:mt-6 sm:space-y-4"
                noValidate
              >
                {mode === "register" && (
                  <>
                    <div>
                      <label
                        htmlFor="auth-full-name"
                        className="block text-sm font-semibold text-slate-800"
                      >
                        Full Name
                      </label>
                      <div className="relative mt-1.5">
                        <User
                          className="pointer-events-none absolute top-1/2 left-3.5 h-4 w-4 -translate-y-1/2 text-slate-400"
                          aria-hidden="true"
                        />
                        <input
                          id="auth-full-name"
                          type="text"
                          required
                          autoComplete="name"
                          value={fullName}
                          onChange={(e) => setFullName(e.target.value)}
                          placeholder="Dr. Ananya Rao"
                          className="min-h-[44px] w-full rounded-lg border border-slate-300 bg-white pr-3.5 pl-10 text-sm text-slate-900 placeholder:text-slate-400 focus:border-[#0284C7] focus:outline-none focus:ring-2 focus:ring-[#0284C7]/25"
                        />
                      </div>
                    </div>

                    <div>
                      <label
                        htmlFor="auth-specialization"
                        className="block text-sm font-semibold text-slate-800"
                      >
                        Department / Specialization
                      </label>
                      <div className="relative mt-1.5">
                        <Stethoscope
                          className="pointer-events-none absolute top-1/2 left-3.5 h-4 w-4 -translate-y-1/2 text-slate-400"
                          aria-hidden="true"
                        />
                        <input
                          id="auth-specialization"
                          type="text"
                          required
                          value={specialization}
                          onChange={(e) => setSpecialization(e.target.value)}
                          placeholder="Neuroradiology"
                          className="min-h-[44px] w-full rounded-lg border border-slate-300 bg-white pr-3.5 pl-10 text-sm text-slate-900 placeholder:text-slate-400 focus:border-[#0284C7] focus:outline-none focus:ring-2 focus:ring-[#0284C7]/25"
                        />
                      </div>
                    </div>
                  </>
                )}

                <div>
                  <label
                    htmlFor="auth-email"
                    className="block text-sm font-semibold text-slate-800"
                  >
                    Clinical Email
                  </label>
                  <div className="relative mt-1.5">
                    <Mail
                      className="pointer-events-none absolute top-1/2 left-3.5 h-4 w-4 -translate-y-1/2 text-slate-400"
                      aria-hidden="true"
                    />
                    <input
                      id="auth-email"
                      type="email"
                      required
                      autoComplete="email"
                      value={email}
                      onChange={(e) => setEmail(e.target.value)}
                      placeholder="clinician@neuroxai.org"
                      className="min-h-[44px] w-full rounded-lg border border-slate-300 bg-white pr-3.5 pl-10 text-sm text-slate-900 placeholder:text-slate-400 focus:border-[#0284C7] focus:outline-none focus:ring-2 focus:ring-[#0284C7]/25"
                    />
                  </div>
                </div>

                <div>
                  <label
                    htmlFor="auth-password"
                    className="block text-sm font-semibold text-slate-800"
                  >
                    Password
                  </label>
                  <div className="relative mt-1.5">
                    <Lock
                      className="pointer-events-none absolute top-1/2 left-3.5 h-4 w-4 -translate-y-1/2 text-slate-400"
                      aria-hidden="true"
                    />
                    <input
                      id="auth-password"
                      type={showPassword ? "text" : "password"}
                      required
                      minLength={mode === "register" ? 8 : 1}
                      autoComplete={mode === "login" ? "current-password" : "new-password"}
                      value={password}
                      onChange={(e) => setPassword(e.target.value)}
                      placeholder={
                        mode === "register" ? "Minimum 8 characters" : "Enter your password"
                      }
                      className="min-h-[44px] w-full rounded-lg border border-slate-300 bg-white pr-12 pl-10 text-sm text-slate-900 placeholder:text-slate-400 focus:border-[#0284C7] focus:outline-none focus:ring-2 focus:ring-[#0284C7]/25"
                    />
                    <button
                      type="button"
                      onClick={() => setShowPassword((prev) => !prev)}
                      aria-label={showPassword ? "Hide password" : "Show password"}
                      className="absolute top-1/2 right-0.5 flex min-h-[44px] min-w-[44px] -translate-y-1/2 cursor-pointer items-center justify-center rounded-lg text-slate-500 hover:text-slate-800 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7]"
                    >
                      {showPassword ? (
                        <EyeOff className="h-4 w-4" aria-hidden="true" />
                      ) : (
                        <Eye className="h-4 w-4" aria-hidden="true" />
                      )}
                    </button>
                  </div>
                </div>

                <motion.button
                  type="submit"
                  disabled={isSubmitting}
                  whileTap={shouldReduceMotion ? undefined : { scale: 0.985 }}
                  className="group mt-1 inline-flex min-h-[48px] w-full cursor-pointer items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-[#0F4C5C] via-[#135D66] to-[#0D5C63] px-4 py-2.5 text-sm font-semibold tracking-tight text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.22),0_10px_24px_-8px_rgba(15,76,92,0.55)] transition-all duration-200 hover:from-[#0B3B48] hover:to-[#0F4C5C] hover:shadow-[inset_0_1px_0_rgba(255,255,255,0.28),0_14px_28px_-8px_rgba(15,76,92,0.65)] disabled:cursor-not-allowed disabled:opacity-60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] focus-visible:ring-offset-2"
                >
                  <span>
                    {isSubmitting
                      ? mode === "login"
                        ? "Authenticating..."
                        : "Creating Account..."
                      : mode === "login"
                        ? "Sign In to NeuroXAI"
                        : "Create Clinical Account"}
                  </span>
                  <ArrowRight
                    className="h-4 w-4 transition-transform duration-200 group-hover:translate-x-[3px]"
                    aria-hidden="true"
                  />
                </motion.button>
              </motion.form>
            </AnimatePresence>

            <div className="my-4 flex items-center gap-3 sm:my-5">
              <div className="h-px flex-1 bg-slate-200" />
              <span className="text-xs font-medium text-slate-500">
                Or continue with
              </span>
              <div className="h-px flex-1 bg-slate-200" />
            </div>

            {GOOGLE_CLIENT_ID ? (
              <div className="space-y-2.5">
                {isMobileOAuth ? (
                  <button
                    type="button"
                    onClick={handleMobileGoogleRedirect}
                    disabled={isSubmitting}
                    className="inline-flex min-h-[48px] w-full cursor-pointer items-center justify-center gap-3 rounded-xl border border-slate-200 bg-white px-4 text-sm font-semibold text-slate-800 shadow-[0_1px_2px_rgba(15,23,42,0.06)] transition-all hover:border-slate-300 hover:bg-slate-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] disabled:cursor-not-allowed disabled:opacity-60"
                  >
                    <svg className="h-5 w-5 shrink-0" viewBox="0 0 24 24" aria-hidden="true">
                      <path
                        fill="#4285F4"
                        d="M23.745 12.27c0-.7-.06-1.4-.19-2.07H12v4.51h6.6c-.29 1.52-1.14 2.82-2.4 3.68v3.05h3.88c2.27-2.09 3.665-5.17 3.665-9.17Z"
                      />
                      <path
                        fill="#34A853"
                        d="M12 24c3.24 0 5.95-1.08 7.93-2.91l-3.88-3.05c-1.08.72-2.45 1.16-4.05 1.16-3.12 0-5.77-2.11-6.72-4.96H1.29v3.14C3.26 21.3 7.31 24 12 24Z"
                      />
                      <path
                        fill="#FBBC05"
                        d="M5.28 14.24c-.24-.72-.38-1.49-.38-2.24s.14-1.52.38-2.24V6.62H1.29C.47 8.24 0 10.06 0 12s.47 3.76 1.29 5.38l3.99-3.14Z"
                      />
                      <path
                        fill="#EA4335"
                        d="M12 4.75c1.77 0 3.35.61 4.6 1.8l3.42-3.42C17.95 1.19 15.24 0 12 0 7.31 0 3.26 2.7 1.29 6.62l3.99 3.14c.95-2.85 3.6-4.96 6.72-4.96Z"
                      />
                    </svg>
                    <span>Continue with Google</span>
                  </button>
                ) : (
                  <SingleInitGoogleButton
                    onSuccess={handleGoogleSuccess}
                    onError={() => {
                      setErrorMessage(
                        "Google Sign-In popup could not authorize this origin or was cancelled."
                      );
                      setShowGoogleOriginTip(true);
                    }}
                  />
                )}
                {(showGoogleOriginTip ||
                  (typeof window !== "undefined" && window.location.hostname === "127.0.0.1")) && (
                  <div
                    role="status"
                    className="space-y-2 rounded-xl border border-amber-200 bg-amber-50/90 px-3.5 py-2.5 text-xs leading-relaxed text-amber-950"
                  >
                    <div>
                      <strong>Origin / Redirect Check:</strong> Ensure{" "}
                      <code className="font-mono-telemetry font-bold">
                        {typeof window !== "undefined" ? window.location.origin : "http://localhost:5173"}
                      </code>{" "}
                      is listed under Authorised JavaScript Origins and Authorised Redirect URIs in Google Cloud Console (note that{" "}
                      <code className="font-mono-telemetry">localhost:5173</code> and{" "}
                      <code className="font-mono-telemetry">127.0.0.1:5173</code> are distinct origins).
                    </div>
                    {typeof window !== "undefined" && window.location.hostname === "127.0.0.1" && (
                      <button
                        type="button"
                        onClick={() => {
                          window.location.href = window.location.href.replace(
                            "://127.0.0.1",
                            "://localhost"
                          );
                        }}
                        className="inline-flex min-h-[44px] w-full cursor-pointer items-center justify-center rounded-lg border border-amber-300 bg-white px-3 text-xs font-semibold text-amber-950 transition-colors hover:bg-amber-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7]"
                      >
                        Switch to http://localhost:{window.location.port || "5173"} for Google OAuth
                      </button>
                    )}
                  </div>
                )}
              </div>
            ) : (
              <div className="flex items-start gap-2.5 rounded-xl border border-slate-200 bg-[#F8FAFC] px-3.5 py-3 text-xs text-slate-600">
                <ShieldCheck
                  className="mt-0.5 h-4 w-4 shrink-0 text-[#0D9488]"
                  aria-hidden="true"
                />
                <span>
                  Google Sign-In (<code className="font-mono-telemetry">Continue with Google</code>) activates automatically when{" "}
                  <code className="font-mono-telemetry">VITE_GOOGLE_CLIENT_ID</code> and backend{" "}
                  <code className="font-mono-telemetry">GOOGLE_CLIENT_ID</code> are configured.
                </span>
              </div>
            )}

            <p className="mt-4 text-center text-[11px] font-medium text-slate-500 sm:mt-5">
              Protected by Encrypted JWT &amp; Google OAuth 2.0 Session Governance
            </p>
          </div>
        </section>
      </div>
    </div>
  );
}

import React, { useState } from "react";
import { GoogleLogin, type CredentialResponse } from "@react-oauth/google";
import { AnimatePresence, motion } from "framer-motion";
import {
  Activity,
  AlertCircle,
  ArrowRight,
  Eye,
  EyeOff,
  Lock,
  Mail,
  ShieldCheck,
  Stethoscope,
  User,
} from "lucide-react";
import { useAuth } from "../context/AuthContext";
import { ApiError } from "../lib/api";
import { ArchitectureNodeExplorer } from "./ui/ArchitectureNodeExplorer";
import { Brain3DLocalizationStage } from "./ui/Brain3DLocalizationStage";
import { SpatialTiltStage } from "./ui/SpatialTiltStage";

type AuthMode = "login" | "register";

const GOOGLE_CLIENT_ID = (import.meta.env.VITE_GOOGLE_CLIENT_ID ?? "").trim();

export function AuthPortal() {
  const { login, register, loginWithGoogle } = useAuth();
  const [mode, setMode] = useState<AuthMode>("login");

  const [fullName, setFullName] = useState("");
  const [specialization, setSpecialization] = useState("Neuroradiology");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);

  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);

  const handleModeSwitch = (nextMode: AuthMode) => {
    setMode(nextMode);
    setErrorMessage(null);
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
      <div className="relative z-10 mx-auto grid min-h-screen max-w-7xl grid-cols-1 lg:grid-cols-12">
        {/* Left Architectural Clinical Overview Panel */}
        <section
          aria-label="NeuroXAI Architecture Overview"
          className="flex flex-col justify-between border-b border-slate-200/80 bg-white/75 px-6 py-7 backdrop-blur-md sm:px-10 lg:col-span-7 lg:border-r lg:border-b-0 lg:px-12 lg:py-6"
        >
          <div>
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

        {/* Right Interactive Auth Portal Card */}
        <section
          aria-label="Clinician Authentication"
          className="flex items-center justify-center px-5 py-10 sm:px-8 lg:col-span-5 lg:px-12"
        >
          <div className="glass-panel glass-card-hover w-full max-w-md rounded-2xl p-6 sm:p-8">
            {/* Mode Switcher */}
            <div
              role="tablist"
              aria-label="Authentication Mode"
              className="grid grid-cols-2 gap-1.5 rounded-xl border border-slate-200 bg-slate-100 p-1"
            >
              <button
                type="button"
                role="tab"
                aria-selected={mode === "login"}
                onClick={() => handleModeSwitch("login")}
                className={`min-h-[44px] cursor-pointer rounded-lg text-sm font-semibold transition-colors duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] ${
                  mode === "login"
                    ? "bg-white text-slate-900 shadow-xs"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                Sign In
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={mode === "register"}
                onClick={() => handleModeSwitch("register")}
                className={`min-h-[44px] cursor-pointer rounded-lg text-sm font-semibold transition-colors duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] ${
                  mode === "register"
                    ? "bg-white text-slate-900 shadow-xs"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                Doctor Registration
              </button>
            </div>

            <div className="mt-6">
              <h2 className="text-xl font-bold text-slate-900">
                {mode === "login" ? "Clinician & Admin Sign In" : "Create Doctor Account"}
              </h2>
              <p className="mt-1 text-sm text-slate-600">
                {mode === "login"
                  ? "Authenticate with your NeuroXAI credentials to open the MRI workbench."
                  : "Register a verified clinician profile with isolated scan history."}
              </p>
            </div>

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
                className="mt-6 space-y-4"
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
                      placeholder="doctor@hospital.org"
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

                <button
                  type="submit"
                  disabled={isSubmitting}
                  className="mt-2 inline-flex min-h-[46px] w-full cursor-pointer items-center justify-center gap-2 rounded-lg bg-[#0F766E] px-4 py-2.5 text-sm font-semibold text-white transition-colors duration-150 hover:bg-[#115E59] disabled:cursor-not-allowed disabled:opacity-60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0284C7] focus-visible:ring-offset-2"
                >
                  <span>
                    {isSubmitting
                      ? mode === "login"
                        ? "Authenticating..."
                        : "Creating Account..."
                      : mode === "login"
                        ? "Sign In to NeuroXAI"
                        : "Register Doctor Account"}
                  </span>
                  <ArrowRight className="h-4 w-4" aria-hidden="true" />
                </button>
              </motion.form>
            </AnimatePresence>

            <div className="my-6 flex items-center gap-3">
              <div className="h-px flex-1 bg-slate-200" />
              <span className="text-xs font-medium text-slate-500">
                Or continue with
              </span>
              <div className="h-px flex-1 bg-slate-200" />
            </div>

            {GOOGLE_CLIENT_ID ? (
              <div className="flex min-h-[44px] w-full justify-center overflow-hidden">
                <GoogleLogin
                  onSuccess={handleGoogleSuccess}
                  onError={() =>
                    setErrorMessage(
                      "Google Sign-In was cancelled or failed verification."
                    )
                  }
                  text="continue_with"
                  theme="outline"
                  size="large"
                  shape="rectangular"
                  width="280"
                />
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

            <p className="mt-5 text-center text-xs text-slate-500">
              All sessions are verified via JWT against MongoDB (neuroxai).
            </p>
          </div>
        </section>
      </div>
    </div>
  );
}

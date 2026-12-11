import { useState, type FormEvent } from "react";
import { KeyRound, Lock, ShieldCheck, User as UserIcon } from "lucide-react";
import { useAuth } from "../context/AuthContext";
import { ApiError, type AuthMethodType } from "../api/client";

type AuthMode = "password" | "token";

export function ConnectModal() {
  const { connect, loginWithPassword } = useAuth();
  const [authMode, setAuthMode] = useState<AuthMode>("password");

  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");

  const [tokenMethod, setTokenMethod] = useState<AuthMethodType>("api_key");
  const [token, setToken] = useState("");

  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  async function handlePasswordSubmit(e: FormEvent) {
    e.preventDefault();
    setError(null);
    if (!username.trim() || !password) {
      setError("Enter both username and password.");
      return;
    }
    setSubmitting(true);
    try {
      await loginWithPassword(username.trim(), password);
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "Authentication failed.");
    } finally {
      setSubmitting(false);
    }
  }

  async function handleTokenSubmit(e: FormEvent) {
    e.preventDefault();
    setError(null);
    if (!token.trim()) {
      setError("Enter an API key or Bearer JWT.");
      return;
    }
    setSubmitting(true);
    try {
      await connect(tokenMethod, token);
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "Invalid token or API key.");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/90 p-4 backdrop-blur-sm">
      <div className="w-full max-w-md rounded-2xl border border-slate-800 bg-slate-900 p-6 shadow-2xl">
        <div className="mb-5 flex items-center gap-3">
          <div className="rounded-xl bg-indigo-500/15 p-2.5 text-indigo-400">
            <ShieldCheck className="h-6 w-6" />
          </div>
          <div>
            <h1 className="text-lg font-semibold text-white">Sign In to ProspectIQ</h1>
            <p className="text-xs text-slate-400">
              Sign in with your account credentials or an API key.
            </p>
          </div>
        </div>

        <div className="mb-4 grid grid-cols-2 gap-2 rounded-lg bg-slate-950 p-1">
          <button
            type="button"
            onClick={() => {
              setAuthMode("password");
              setError(null);
            }}
            className={`rounded-md py-1.5 text-xs font-medium transition ${
              authMode === "password"
                ? "bg-indigo-600 text-white"
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            Username & Password
          </button>
          <button
            type="button"
            onClick={() => {
              setAuthMode("token");
              setError(null);
            }}
            className={`rounded-md py-1.5 text-xs font-medium transition ${
              authMode === "token"
                ? "bg-indigo-600 text-white"
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            API Key / SSO Token
          </button>
        </div>

        {authMode === "password" ? (
          <form onSubmit={handlePasswordSubmit} className="space-y-4">
            <div>
              <label htmlFor="login-username" className="mb-1.5 block text-xs font-medium text-slate-300">
                Username
              </label>
              <div className="relative">
                <UserIcon className="pointer-events-none absolute top-2.5 left-3 h-4 w-4 text-slate-500" />
                <input
                  id="login-username"
                  type="text"
                  autoComplete="username"
                  value={username}
                  onChange={(e) => setUsername(e.target.value)}
                  placeholder="admin"
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 py-2 pr-3 pl-9 text-sm text-white placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
                />
              </div>
            </div>

            <div>
              <label htmlFor="login-password" className="mb-1.5 block text-xs font-medium text-slate-300">
                Password
              </label>
              <div className="relative">
                <Lock className="pointer-events-none absolute top-2.5 left-3 h-4 w-4 text-slate-500" />
                <input
                  id="login-password"
                  type="password"
                  autoComplete="current-password"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="••••••••"
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 py-2 pr-3 pl-9 text-sm text-white placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
                />
              </div>
            </div>

            {error && (
              <div role="alert" className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-2.5 text-xs text-rose-300">
                {error}
              </div>
            )}

            <button
              type="submit"
              disabled={submitting}
              className="w-full rounded-lg bg-indigo-600 py-2 text-sm font-medium text-white transition hover:bg-indigo-500 disabled:opacity-50"
            >
              {submitting ? "Signing in..." : "Sign In"}
            </button>
          </form>
        ) : (
          <form onSubmit={handleTokenSubmit} className="space-y-4">
            <div className="grid grid-cols-2 gap-2 rounded-lg bg-slate-950 p-1">
              <button
                type="button"
                onClick={() => setTokenMethod("api_key")}
                className={`rounded-md py-1 text-xs font-medium transition ${
                  tokenMethod === "api_key"
                    ? "bg-slate-800 text-white"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                X-API-Key
              </button>
              <button
                type="button"
                onClick={() => setTokenMethod("bearer")}
                className={`rounded-md py-1 text-xs font-medium transition ${
                  tokenMethod === "bearer"
                    ? "bg-slate-800 text-white"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                Bearer JWT
              </button>
            </div>

            <div>
              <label htmlFor="auth-token" className="mb-1.5 block text-xs font-medium text-slate-300">
                {tokenMethod === "api_key" ? "API Key" : "JWT Token"}
              </label>
              <div className="relative">
                <KeyRound className="pointer-events-none absolute top-2.5 left-3 h-4 w-4 text-slate-500" />
                <input
                  id="auth-token"
                  type="password"
                  value={token}
                  onChange={(e) => setToken(e.target.value)}
                  placeholder={tokenMethod === "api_key" ? "piq_..." : "eyJhbGciOi..."}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 py-2 pr-3 pl-9 text-sm text-white placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
                />
              </div>
            </div>

            {error && (
              <div role="alert" className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-2.5 text-xs text-rose-300">
                {error}
              </div>
            )}

            <button
              type="submit"
              disabled={submitting}
              className="w-full rounded-lg bg-indigo-600 py-2 text-sm font-medium text-white transition hover:bg-indigo-500 disabled:opacity-50"
            >
              {submitting ? "Verifying..." : "Authenticate with Token"}
            </button>
          </form>
        )}
      </div>
    </div>
  );
}

import { useEffect, useState, type FormEvent } from "react";
import { KeyRound, Lock, ShieldCheck, User as UserIcon } from "lucide-react";
import { useAuth } from "../context/AuthContext";
import { api, ApiError, type AuthMethodType } from "../api/client";

type AuthMode = "password" | "token";

export function ConnectModal() {
  const { connect, loginWithPassword, bootstrapAdmin } = useAuth();
  const [authMode, setAuthMode] = useState<AuthMode>("password");
  const [hasUsers, setHasUsers] = useState<boolean>(true);
  const [checkingBootstrap, setCheckingBootstrap] = useState<boolean>(true);

  const [username, setUsername] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");

  const [tokenMethod, setTokenMethod] = useState<AuthMethodType>("api_key");
  const [token, setToken] = useState("");

  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  useEffect(() => {
    let active = true;
    api
      .getBootstrapStatus()
      .then((res) => {
        if (active) setHasUsers(res.has_users);
      })
      .catch(() => {
        if (active) setHasUsers(true);
      })
      .finally(() => {
        if (active) setCheckingBootstrap(false);
      });
    return () => {
      active = false;
    };
  }, []);

  async function handlePasswordSubmit(e: FormEvent) {
    e.preventDefault();
    setError(null);
    if (!username.trim() || !password) {
      setError("Enter both username and password.");
      return;
    }
    if (!hasUsers && password.length < 8) {
      setError("Admin password must be at least 8 characters.");
      return;
    }
    setSubmitting(true);
    try {
      if (!hasUsers) {
        await bootstrapAdmin(username.trim(), password, email.trim() || undefined);
      } else {
        await loginWithPassword(username.trim(), password);
      }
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

  const isSetupMode = authMode === "password" && !checkingBootstrap && !hasUsers;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/90 p-4 backdrop-blur-sm">
      <div className="w-full max-w-md rounded-2xl border border-slate-800 bg-slate-900 p-6 shadow-2xl">
        <div className="mb-5 flex items-center gap-3">
          <div className="rounded-xl bg-indigo-500/15 p-2.5 text-indigo-400">
            <ShieldCheck className="h-6 w-6" />
          </div>
          <div>
            <h1 className="text-lg font-semibold text-white">
              {isSetupMode ? "Create Initial Admin Account" : "Sign In to ProspectIQ"}
            </h1>
            <p className="text-xs text-slate-400">
              {isSetupMode
                ? "No users exist yet. Set up your primary administrator login."
                : "Sign in with your account credentials or an API key."}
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

            {isSetupMode && (
              <div>
                <label htmlFor="login-email" className="mb-1.5 block text-xs font-medium text-slate-300">
                  Email (optional)
                </label>
                <input
                  id="login-email"
                  type="email"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="admin@company.com"
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
                />
              </div>
            )}

            <div>
              <label htmlFor="login-password" className="mb-1.5 block text-xs font-medium text-slate-300">
                Password
              </label>
              <div className="relative">
                <Lock className="pointer-events-none absolute top-2.5 left-3 h-4 w-4 text-slate-500" />
                <input
                  id="login-password"
                  type="password"
                  autoComplete={isSetupMode ? "new-password" : "current-password"}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder={isSetupMode ? "Minimum 8 characters" : "••••••••"}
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
              disabled={submitting || checkingBootstrap}
              className="w-full rounded-lg bg-indigo-600 py-2 text-sm font-medium text-white transition hover:bg-indigo-500 disabled:opacity-50"
            >
              {submitting
                ? "Signing in..."
                : isSetupMode
                  ? "Create Admin & Sign In"
                  : "Sign In"}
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

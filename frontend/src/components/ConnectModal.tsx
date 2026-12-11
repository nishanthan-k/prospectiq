import { useState, type FormEvent } from "react";
import { KeyRound, ShieldCheck } from "lucide-react";
import { useAuth } from "../context/AuthContext";
import { ApiError, type AuthMethodType } from "../api/client";

export function ConnectModal() {
  const { connect } = useAuth();
  const [method, setMethod] = useState<AuthMethodType>("api_key");
  const [token, setToken] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    setError(null);
    if (!token.trim()) {
      setError("Please enter an API key or Bearer JWT.");
      return;
    }
    setSubmitting(true);
    try {
      await connect(method, token);
    } catch (err) {
      if (err instanceof ApiError) {
        setError(err.detail);
      } else {
        setError("Failed to authenticate with ProspectIQ API.");
      }
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/90 p-4 backdrop-blur-sm">
      <div className="w-full max-w-md rounded-2xl border border-slate-800 bg-slate-900 p-6 shadow-2xl">
        <div className="mb-4 flex items-center gap-3">
          <div className="rounded-xl bg-indigo-500/15 p-2.5 text-indigo-400">
            <ShieldCheck className="h-6 w-6" />
          </div>
          <div>
            <h1 className="text-lg font-semibold text-white">Connect to ProspectIQ</h1>
            <p className="text-xs text-slate-400">
              Authentication is enabled. Enter your tenant API key or Bearer JWT.
            </p>
          </div>
        </div>

        <form onSubmit={handleSubmit} className="space-y-4">
          <div className="grid grid-cols-2 gap-2 rounded-lg bg-slate-950 p-1">
            <button
              type="button"
              onClick={() => setMethod("api_key")}
              className={`rounded-md py-1.5 text-xs font-medium transition ${
                method === "api_key"
                  ? "bg-indigo-600 text-white"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              X-API-Key
            </button>
            <button
              type="button"
              onClick={() => setMethod("bearer")}
              className={`rounded-md py-1.5 text-xs font-medium transition ${
                method === "bearer"
                  ? "bg-indigo-600 text-white"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              Bearer JWT
            </button>
          </div>

          <div>
            <label htmlFor="auth-token" className="mb-1.5 block text-xs font-medium text-slate-300">
              {method === "api_key" ? "API Key" : "JWT Token"}
            </label>
            <div className="relative">
              <KeyRound className="pointer-events-none absolute top-2.5 left-3 h-4 w-4 text-slate-500" />
              <input
                id="auth-token"
                type="password"
                value={token}
                onChange={(e) => setToken(e.target.value)}
                placeholder={method === "api_key" ? "piq_..." : "eyJhbGciOi..."}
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
            {submitting ? "Verifying..." : "Authenticate"}
          </button>
        </form>
      </div>
    </div>
  );
}

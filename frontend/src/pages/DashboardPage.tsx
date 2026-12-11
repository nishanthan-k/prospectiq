import { useState, type FormEvent } from "react";
import { useNavigate, Link } from "react-router-dom";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowRight, Play, Sparkles } from "lucide-react";
import { api, ApiError } from "../api/client";
import { useAuth } from "../context/AuthContext";
import { StatusBadge } from "../components/StatusBadge";

export function DashboardPage() {
  const { hasMinRole } = useAuth();
  const navigate = useNavigate();
  const qc = useQueryClient();

  const [companyName, setCompanyName] = useState("");
  const [domain, setDomain] = useState("");
  const [goal, setGoal] = useState("");
  const [allowWriteTools, setAllowWriteTools] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const sessionsQuery = useQuery({
    queryKey: ["sessions"],
    queryFn: () => api.listSessions(25),
  });

  const approvalsQuery = useQuery({
    queryKey: ["pending-approvals"],
    queryFn: api.listPendingApprovals,
  });

  const campaignsQuery = useQuery({
    queryKey: ["campaigns"],
    queryFn: api.listCampaigns,
  });

  async function handleLaunch(e: FormEvent) {
    e.preventDefault();
    setError(null);
    if (!companyName.trim() && !goal.trim()) {
      setError("Enter a company name or research objective.");
      return;
    }
    setSubmitting(true);
    try {
      const accepted = await api.runAgentAsync({
        company_name: companyName.trim() || undefined,
        domain: domain.trim() || undefined,
        goal: goal.trim() || undefined,
        allow_write_tools: allowWriteTools,
      });
      await qc.invalidateQueries({ queryKey: ["sessions"] });
      navigate(`/sessions/${accepted.session_id}?task=${accepted.task_id}`);
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "Failed to launch prospect investigation.");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white">Prospect Intelligence Dashboard</h1>
          <p className="text-sm text-slate-400">
            Launch autonomous account research, qualify ICP fit, and review grounded outreach.
          </p>
        </div>
        <Link
          to="/campaigns"
          className="inline-flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-900 px-3.5 py-2 text-xs font-medium text-slate-200 hover:bg-slate-800"
        >
          Batch Campaigns
          <ArrowRight className="h-3.5 w-3.5" />
        </Link>
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="text-xs text-slate-400">Active Sessions</div>
          <div className="mt-1 text-2xl font-bold text-white">
            {sessionsQuery.data?.length ?? 0}
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="text-xs text-slate-400">Pending Human Approvals</div>
          <div className="mt-1 text-2xl font-bold text-amber-300">
            {approvalsQuery.data?.length ?? 0}
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="text-xs text-slate-400">Batch Campaigns</div>
          <div className="mt-1 text-2xl font-bold text-indigo-300">
            {campaignsQuery.data?.length ?? 0}
          </div>
        </div>
      </div>

      {hasMinRole("operator") && (
        <form
          onSubmit={handleLaunch}
          className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5"
        >
          <div className="mb-4 flex items-center gap-2 text-sm font-semibold text-white">
            <Sparkles className="h-4 w-4 text-indigo-400" />
            Launch Autonomous Prospect Run
          </div>

          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <div>
              <label className="mb-1 block text-xs font-medium text-slate-300">
                Target Company
              </label>
              <input
                type="text"
                value={companyName}
                onChange={(e) => setCompanyName(e.target.value)}
                placeholder="e.g. Retool"
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs font-medium text-slate-300">
                Company Domain (optional)
              </label>
              <input
                type="text"
                value={domain}
                onChange={(e) => setDomain(e.target.value)}
                placeholder="e.g. retool.com"
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
              />
            </div>
          </div>

          <div className="mt-4">
            <label className="mb-1 block text-xs font-medium text-slate-300">
              Custom Objective (optional)
            </label>
            <input
              type="text"
              value={goal}
              onChange={(e) => setGoal(e.target.value)}
              placeholder="Investigate offerings, qualify ICP fit, and draft personalized outreach"
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
            />
          </div>

          <div className="mt-4 flex flex-wrap items-center justify-between gap-4">
            <label className="inline-flex items-center gap-2 text-xs text-slate-300">
              <input
                type="checkbox"
                checked={allowWriteTools}
                onChange={(e) => setAllowWriteTools(e.target.checked)}
                className="rounded border-slate-600 bg-slate-950"
              />
              Enable HITL-gated outreach proposal (`send_outreach_email` pauses for review)
            </label>

            <button
              type="submit"
              disabled={submitting}
              className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
            >
              <Play className="h-4 w-4" />
              {submitting ? "Launching..." : "Start Async Run"}
            </button>
          </div>

          {error && (
            <div role="alert" className="mt-3 rounded-lg border border-rose-500/40 bg-rose-500/10 p-2.5 text-xs text-rose-300">
              {error}
            </div>
          )}
        </form>
      )}

      <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
        <h2 className="mb-4 text-sm font-semibold text-white">Recent Prospect Sessions</h2>
        {sessionsQuery.isLoading ? (
          <div className="text-sm text-slate-400">Loading sessions...</div>
        ) : (sessionsQuery.data ?? []).length === 0 ? (
          <div className="text-sm text-slate-400">No sessions yet.</div>
        ) : (
          <div className="divide-y divide-slate-800/80">
            {(sessionsQuery.data ?? []).map((sess) => (
              <Link
                key={sess.id}
                to={`/sessions/${sess.id}`}
                className="flex flex-wrap items-center justify-between gap-3 py-3 transition hover:bg-slate-800/30"
              >
                <div>
                  <div className="font-medium text-slate-100">{sess.title}</div>
                  <div className="text-xs text-slate-400">
                    {sess.company_name || "General"} {sess.domain ? `· ${sess.domain}` : ""} ·{" "}
                    {sess.id}
                  </div>
                </div>
                <div className="flex items-center gap-3 text-xs text-slate-400">
                  <StatusBadge status={sess.tenant_id} />
                  <span>{new Date(sess.updated_at).toLocaleString()}</span>
                </div>
              </Link>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

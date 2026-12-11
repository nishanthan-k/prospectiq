import { useState, type FormEvent } from "react";
import { Link } from "react-router-dom";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Plus, XCircle } from "lucide-react";
import { api, ApiError } from "../api/client";
import { useAuth } from "../context/AuthContext";
import { StatusBadge } from "../components/StatusBadge";

export function CampaignsPage() {
  const { hasMinRole } = useAuth();
  const qc = useQueryClient();

  const [name, setName] = useState("");
  const [icpId, setIcpId] = useState("");
  const [csvLines, setCsvLines] = useState("Stripe,stripe.com,buyer@stripe.test,VP Sales");
  const [allowWrite, setAllowWrite] = useState(true);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const campaignsQuery = useQuery({
    queryKey: ["campaigns"],
    queryFn: api.listCampaigns,
    refetchInterval: 4000,
  });

  const icpQuery = useQuery({
    queryKey: ["icp-profiles"],
    queryFn: api.listIcpProfiles,
  });

  const detailQuery = useQuery({
    queryKey: ["campaign-detail", selectedId],
    queryFn: () => api.getCampaignDetail(selectedId!),
    enabled: Boolean(selectedId),
    refetchInterval: 3000,
  });

  async function handleCreate(e: FormEvent) {
    e.preventDefault();
    setError(null);
    const leads = csvLines
      .split(/\r?\n/)
      .map((line) => line.trim())
      .filter(Boolean)
      .map((line) => {
        const [company_name, domain, recipient_email, recipient_name] = line
          .split(",")
          .map((s) => s.trim());
        return {
          company_name,
          domain: domain || undefined,
          recipient_email: recipient_email || undefined,
          recipient_name: recipient_name || undefined,
        };
      })
      .filter((item) => item.company_name);

    if (!name.trim() || leads.length === 0) {
      setError("Enter a campaign name and at least one lead line (`company,domain,email,name`).");
      return;
    }

    setSubmitting(true);
    try {
      const created = await api.createCampaign({
        name: name.trim(),
        icp_profile_id: icpId || undefined,
        allow_write_tools: allowWrite,
        leads,
      });
      setName("");
      setSelectedId(created.id);
      await qc.invalidateQueries({ queryKey: ["campaigns"] });
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "Failed to launch campaign.");
    } finally {
      setSubmitting(false);
    }
  }

  async function handleCancel(campaignId: string) {
    await api.cancelCampaign(campaignId);
    await qc.invalidateQueries({ queryKey: ["campaigns"] });
    await qc.invalidateQueries({ queryKey: ["campaign-detail", campaignId] });
  }

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-white">Batch Prospecting Campaigns</h1>
        <p className="text-sm text-slate-400">
          Autonomous Investigate → Qualify → Draft Outreach pipeline across lead lists.
        </p>
      </div>

      {hasMinRole("operator") && (
        <form
          onSubmit={handleCreate}
          className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 space-y-4"
        >
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <div>
              <label className="mb-1 block text-xs font-medium text-slate-300">
                Campaign Name
              </label>
              <input
                type="text"
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="Q4 Enterprise Fintech Wave"
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs font-medium text-slate-300">
                ICP Profile (optional)
              </label>
              <select
                value={icpId}
                onChange={(e) => setIcpId(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
              >
                <option value="">Platform Default ICP</option>
                {(icpQuery.data ?? []).map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div>
            <label className="mb-1 block text-xs font-medium text-slate-300">
              Leads (`company_name,domain,recipient_email,recipient_name` per line)
            </label>
            <textarea
              rows={4}
              value={csvLines}
              onChange={(e) => setCsvLines(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 font-mono text-xs text-white"
            />
          </div>

          <div className="flex flex-wrap items-center justify-between gap-4">
            <label className="inline-flex items-center gap-2 text-xs text-slate-300">
              <input
                type="checkbox"
                checked={allowWrite}
                onChange={(e) => setAllowWrite(e.target.checked)}
              />
              Submit HITL outreach proposals for leads with email + ICP fit
            </label>
            <button
              type="submit"
              disabled={submitting}
              className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
            >
              <Plus className="h-4 w-4" />
              {submitting ? "Launching..." : "Launch Campaign"}
            </button>
          </div>
          {error && (
            <div role="alert" className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-2.5 text-xs text-rose-300">
              {error}
            </div>
          )}
        </form>
      )}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
          <h2 className="mb-3 text-sm font-semibold text-white">Campaign Runs</h2>
          <div className="space-y-2">
            {(campaignsQuery.data ?? []).map((c) => (
              <button
                key={c.id}
                type="button"
                onClick={() => setSelectedId(c.id)}
                className={`w-full rounded-xl border p-3 text-left transition ${
                  selectedId === c.id
                    ? "border-indigo-500 bg-indigo-500/10"
                    : "border-slate-800 bg-slate-950/60 hover:border-slate-700"
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-medium text-white">{c.name}</span>
                  <StatusBadge status={c.status} />
                </div>
                <div className="mt-1 text-xs text-slate-400">
                  {c.counts.total} leads · {c.counts.waiting_approval} awaiting review ·{" "}
                  {c.counts.completed} completed · {c.counts.disqualified} disqualified
                </div>
              </button>
            ))}
          </div>
        </div>

        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
          {detailQuery.data ? (
            <div className="space-y-4">
              <div className="flex items-center justify-between gap-2">
                <div>
                  <h2 className="text-sm font-semibold text-white">{detailQuery.data.name}</h2>
                  <div className="text-xs text-slate-400">{detailQuery.data.id}</div>
                </div>
                <div className="flex items-center gap-2">
                  <StatusBadge status={detailQuery.data.status} />
                  {hasMinRole("operator") &&
                    ["QUEUED", "RUNNING", "PAUSED_FOR_APPROVAL"].includes(
                      detailQuery.data.status,
                    ) && (
                      <button
                        type="button"
                        onClick={() => handleCancel(detailQuery.data.id)}
                        className="inline-flex items-center gap-1 rounded-lg border border-rose-500/40 px-2.5 py-1 text-xs text-rose-300 hover:bg-rose-500/10"
                      >
                        <XCircle className="h-3.5 w-3.5" />
                        Cancel
                      </button>
                    )}
                </div>
              </div>

              <div className="divide-y divide-slate-800/80">
                {detailQuery.data.leads.map((lead) => (
                  <div key={lead.id} className="flex items-center justify-between gap-3 py-2.5 text-xs">
                    <div>
                      <div className="font-medium text-slate-100">{lead.company_name}</div>
                      <div className="text-slate-400">
                        {lead.recipient_email || "No email (qualify-only)"}
                        {lead.fit_score != null ? ` · Fit ${(lead.fit_score * 100).toFixed(0)}%` : ""}
                      </div>
                    </div>
                    <div className="flex items-center gap-2">
                      <StatusBadge status={lead.status} />
                      {lead.session_id && (
                        <Link
                          to={`/sessions/${lead.session_id}${lead.task_id ? `?task=${lead.task_id}` : ""}`}
                          className="text-indigo-400 hover:underline"
                        >
                          Inspect
                        </Link>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          ) : (
            <div className="text-sm text-slate-400">Select a campaign to view lead statuses.</div>
          )}
        </div>
      </div>
    </div>
  );
}

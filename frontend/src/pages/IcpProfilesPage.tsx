import { useState, type FormEvent } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Plus, Trash2 } from "lucide-react";
import { api, ApiError } from "../api/client";
import { useAuth } from "../context/AuthContext";

export function IcpProfilesPage() {
  const { hasMinRole } = useAuth();
  const qc = useQueryClient();

  const [name, setName] = useState("");
  const [criteriaText, setCriteriaText] = useState("B2B SaaS or developer APIs\nEnterprise security compliance");
  const [valueProp, setValueProp] = useState("");
  const [tone, setTone] = useState("consultative");
  const [error, setError] = useState<string | null>(null);

  const profilesQuery = useQuery({
    queryKey: ["icp-profiles"],
    queryFn: api.listIcpProfiles,
  });

  const defaultsQuery = useQuery({
    queryKey: ["icp-defaults"],
    queryFn: api.getDefaultIcp,
  });

  async function handleCreate(e: FormEvent) {
    e.preventDefault();
    setError(null);
    const criteria = criteriaText
      .split(/\r?\n/)
      .map((s) => s.trim())
      .filter(Boolean);
    if (!name.trim() || criteria.length === 0) {
      setError("Provide a profile name and at least one qualification rule.");
      return;
    }
    try {
      await api.createIcpProfile({
        name: name.trim(),
        criteria,
        value_proposition: valueProp.trim() || undefined,
        default_outreach_tone: tone,
      });
      setName("");
      setValueProp("");
      await qc.invalidateQueries({ queryKey: ["icp-profiles"] });
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "Failed to save ICP profile.");
    }
  }

  async function handleDelete(id: string) {
    await api.deleteIcpProfile(id);
    await qc.invalidateQueries({ queryKey: ["icp-profiles"] });
  }

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-white">ICP Qualification Profiles</h1>
        <p className="text-sm text-slate-400">
          Define custom qualification rules and outreach positioning per tenant.
        </p>
      </div>

      {hasMinRole("operator") && (
        <form
          onSubmit={handleCreate}
          className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 space-y-4"
        >
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <div>
              <label className="mb-1 block text-xs font-medium text-slate-300">Profile Name</label>
              <input
                type="text"
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="Series B+ Fintech"
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs font-medium text-slate-300">Default Tone</label>
              <select
                value={tone}
                onChange={(e) => setTone(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
              >
                <option value="consultative">Consultative</option>
                <option value="executive">Executive</option>
                <option value="direct">Direct</option>
                <option value="technical">Technical</option>
                <option value="friendly">Friendly</option>
              </select>
            </div>
          </div>

          <div>
            <label className="mb-1 block text-xs font-medium text-slate-300">
              Qualification Criteria (one per line)
            </label>
            <textarea
              rows={3}
              value={criteriaText}
              onChange={(e) => setCriteriaText(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
            />
          </div>

          <div>
            <label className="mb-1 block text-xs font-medium text-slate-300">
              Value Proposition (optional)
            </label>
            <input
              type="text"
              value={valueProp}
              onChange={(e) => setValueProp(e.target.value)}
              placeholder="Cut compliance review time by 70%"
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
            />
          </div>

          {error && (
            <div role="alert" className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-2.5 text-xs text-rose-300">
              {error}
            </div>
          )}

          <button
            type="submit"
            className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-500"
          >
            <Plus className="h-4 w-4" />
            Save Profile
          </button>
        </form>
      )}

      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        {(profilesQuery.data ?? []).map((p) => (
          <div key={p.id} className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
            <div className="flex items-start justify-between gap-2">
              <div>
                <div className="font-semibold text-white">{p.name}</div>
                <div className="text-xs text-slate-400">Tone: {p.default_outreach_tone}</div>
              </div>
              {hasMinRole("operator") && (
                <button
                  type="button"
                  onClick={() => handleDelete(p.id)}
                  aria-label={`Delete ${p.name}`}
                  className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-rose-400"
                >
                  <Trash2 className="h-4 w-4" />
                </button>
              )}
            </div>
            <ul className="mt-3 list-disc space-y-1 pl-4 text-xs text-slate-300">
              {p.criteria.map((c, idx) => (
                <li key={idx}>{c}</li>
              ))}
            </ul>
          </div>
        ))}
      </div>

      {defaultsQuery.data && (
        <div className="rounded-2xl border border-slate-800/70 bg-slate-900/40 p-4 text-xs text-slate-400">
          <div className="mb-2 font-semibold text-slate-300">Platform Default ICP Criteria</div>
          <ul className="list-disc space-y-1 pl-4">
            {defaultsQuery.data.criteria.map((c, idx) => (
              <li key={idx}>{c}</li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

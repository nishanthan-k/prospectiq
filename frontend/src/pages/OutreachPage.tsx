import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "../api/client";
import { StatusBadge } from "../components/StatusBadge";

export function OutreachPage() {
  const [statusFilter, setStatusFilter] = useState<string>("");

  const dispatchesQuery = useQuery({
    queryKey: ["outreach-dispatches", statusFilter],
    queryFn: () => api.listOutreachDispatches(statusFilter || undefined),
    refetchInterval: 10_000,
  });

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white">Outreach Dispatch Log</h1>
          <p className="text-sm text-slate-400">
            Idempotent outbound email delivery audit across configured channels.
          </p>
        </div>

        <select
          value={statusFilter}
          onChange={(e) => setStatusFilter(e.target.value)}
          aria-label="Filter dispatches by status"
          className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-white"
        >
          <option value="">All Statuses</option>
          <option value="SENT">SENT</option>
          <option value="SENDING">SENDING</option>
          <option value="FAILED">FAILED</option>
        </select>
      </div>

      <div className="overflow-hidden rounded-2xl border border-slate-800 bg-slate-900/70">
        {(dispatchesQuery.data ?? []).length === 0 ? (
          <div className="p-6 text-sm text-slate-400">No outreach dispatches recorded yet.</div>
        ) : (
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 bg-slate-950/60 text-slate-400">
              <tr>
                <th className="px-4 py-3">Company / Recipient</th>
                <th className="px-4 py-3">Subject</th>
                <th className="px-4 py-3">Channel</th>
                <th className="px-4 py-3">Status</th>
                <th className="px-4 py-3">Provider ID</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/80">
              {(dispatchesQuery.data ?? []).map((d) => (
                <tr key={d.id} className="hover:bg-slate-800/30">
                  <td className="px-4 py-3">
                    <div className="font-medium text-white">{d.company_name || d.session_id}</div>
                    <div className="text-slate-400">{d.recipient_email}</div>
                  </td>
                  <td className="px-4 py-3 text-slate-200">{d.subject}</td>
                  <td className="px-4 py-3 font-mono text-slate-300">{d.channel}</td>
                  <td className="px-4 py-3">
                    <StatusBadge status={d.status} />
                  </td>
                  <td className="px-4 py-3 font-mono text-slate-400">
                    {d.provider_message_id || d.error_message || "—"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}

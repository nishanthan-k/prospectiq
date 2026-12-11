import { useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { CheckCircle2 } from "lucide-react";
import { api } from "../api/client";
import type { PendingApprovalDetailResponse } from "../api/types";
import { useAuth } from "../context/AuthContext";
import { ApprovalModal } from "../components/ApprovalModal";
import { StatusBadge } from "../components/StatusBadge";

export function ApprovalsPage() {
  const { hasMinRole } = useAuth();
  const qc = useQueryClient();
  const [selected, setSelected] = useState<PendingApprovalDetailResponse | null>(null);

  const approvalsQuery = useQuery({
    queryKey: ["pending-approvals"],
    queryFn: api.listPendingApprovals,
    refetchInterval: 10_000,
  });

  const canReview = hasMinRole("reviewer");

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-white">HITL Approval Queue</h1>
        <p className="text-sm text-slate-400">
          Inspect, revise, approve, or reject human-gated outbound outreach actions.
        </p>
      </div>

      {approvalsQuery.isLoading ? (
        <div className="text-sm text-slate-400">Loading approvals...</div>
      ) : (approvalsQuery.data ?? []).length === 0 ? (
        <div className="flex items-center gap-3 rounded-2xl border border-slate-800 bg-slate-900/60 p-6 text-sm text-slate-300">
          <CheckCircle2 className="h-5 w-5 text-emerald-400" />
          All clear — no outreach actions currently awaiting review.
        </div>
      ) : (
        <div className="space-y-4">
          {(approvalsQuery.data ?? []).map((item) => (
            <div
              key={item.tool_execution_id}
              className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5"
            >
              <div className="flex flex-wrap items-start justify-between gap-4">
                <div>
                  <div className="flex items-center gap-2.5">
                    <span className="text-base font-semibold text-white">
                      {item.company_name || item.session_title}
                    </span>
                    <StatusBadge status={item.approval_status} />
                  </div>
                  <p className="mt-1 text-xs text-slate-400">
                    To: {String(item.input_arguments?.recipient_email || "—")} · Subject:{" "}
                    {String(item.input_arguments?.subject || "—")}
                  </p>
                  <p className="mt-2 line-clamp-2 text-xs text-slate-300">
                    {String(item.input_arguments?.body || "")}
                  </p>
                </div>

                {canReview && (
                  <button
                    type="button"
                    onClick={() => setSelected(item)}
                    className="rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-medium text-white hover:bg-indigo-500"
                  >
                    Review & Decide
                  </button>
                )}
              </div>
            </div>
          ))}
        </div>
      )}

      {selected && (
        <ApprovalModal
          item={selected}
          onClose={() => setSelected(null)}
          onCompleted={() => {
            setSelected(null);
            void qc.invalidateQueries({ queryKey: ["pending-approvals"] });
            void qc.invalidateQueries({ queryKey: ["pending-approvals-badge"] });
            void qc.invalidateQueries({ queryKey: ["outreach-dispatches"] });
          }}
        />
      )}
    </div>
  );
}

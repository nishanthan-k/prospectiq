import { useState, type FormEvent } from "react";
import { X } from "lucide-react";
import { api, ApiError } from "../api/client";
import type { PendingApprovalDetailResponse } from "../api/types";

interface Props {
  item: PendingApprovalDetailResponse;
  onClose: () => void;
  onCompleted: () => void;
}

export function ApprovalModal({ item, onClose, onCompleted }: Props) {
  const args = item.input_arguments || {};
  const [recipientEmail, setRecipientEmail] = useState(String(args.recipient_email || ""));
  const [subject, setSubject] = useState(String(args.subject || ""));
  const [body, setBody] = useState(String(args.body || ""));
  const [reason, setReason] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function handleApprove(e: FormEvent) {
    e.preventDefault();
    setError(null);
    setBusy(true);
    try {
      await api.approveTaskTool(item.task_id, {
        tool_execution_id: item.tool_execution_id,
        reason: reason.trim() || undefined,
        modified_arguments: {
          ...args,
          recipient_email: recipientEmail.trim(),
          subject: subject.trim(),
          body: body.trim(),
        },
      });
      onCompleted();
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "Approval request failed.");
    } finally {
      setBusy(false);
    }
  }

  async function handleReject() {
    setError(null);
    if (!reason.trim()) {
      setError("Provide a rejection reason so the agent can adapt.");
      return;
    }
    setBusy(true);
    try {
      await api.rejectTaskTool(item.task_id, {
        tool_execution_id: item.tool_execution_id,
        reason: reason.trim(),
      });
      onCompleted();
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "Rejection request failed.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 p-4 backdrop-blur-sm">
      <div className="w-full max-w-2xl rounded-2xl border border-slate-800 bg-slate-900 p-6 shadow-2xl">
        <div className="mb-4 flex items-center justify-between">
          <div>
            <h2 className="text-lg font-semibold text-white">
              Review Outreach: {item.company_name || item.session_title}
            </h2>
            <p className="text-xs text-slate-400">
              Tool: <code>{item.tool_name}</code> · Task {item.task_id}
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close review modal"
            className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-white"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <form onSubmit={handleApprove} className="space-y-4">
          <div>
            <label htmlFor="apr-email" className="mb-1 block text-xs font-medium text-slate-300">
              Recipient Email
            </label>
            <input
              id="apr-email"
              type="email"
              value={recipientEmail}
              onChange={(e) => setRecipientEmail(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
              required
            />
          </div>

          <div>
            <label htmlFor="apr-subject" className="mb-1 block text-xs font-medium text-slate-300">
              Subject Line
            </label>
            <input
              id="apr-subject"
              type="text"
              value={subject}
              onChange={(e) => setSubject(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
              required
            />
          </div>

          <div>
            <label htmlFor="apr-body" className="mb-1 block text-xs font-medium text-slate-300">
              Email Body
            </label>
            <textarea
              id="apr-body"
              rows={6}
              value={body}
              onChange={(e) => setBody(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
              required
            />
          </div>

          <div>
            <label htmlFor="apr-reason" className="mb-1 block text-xs font-medium text-slate-300">
              Reviewer Note (required for rejection)
            </label>
            <input
              id="apr-reason"
              type="text"
              value={reason}
              onChange={(e) => setReason(e.target.value)}
              placeholder="Optional note for approval, or reason to adjust message"
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
            />
          </div>

          {error && (
            <div role="alert" className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-2.5 text-xs text-rose-300">
              {error}
            </div>
          )}

          <div className="flex flex-wrap items-center justify-end gap-3 border-t border-slate-800 pt-4">
            <button
              type="button"
              onClick={handleReject}
              disabled={busy}
              className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-2 text-sm font-medium text-rose-300 hover:bg-rose-500/20 disabled:opacity-50"
            >
              Reject & Adapt
            </button>
            <button
              type="submit"
              disabled={busy}
              className="rounded-lg bg-emerald-600 px-4 py-2 text-sm font-medium text-white hover:bg-emerald-500 disabled:opacity-50"
            >
              {busy ? "Submitting..." : "Approve & Dispatch"}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}

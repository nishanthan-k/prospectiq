const STYLES: Record<string, string> = {
  COMPLETED: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
  QUALIFIED: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
  SENT: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
  APPROVED: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
  WAITING_FOR_APPROVAL: "bg-amber-500/15 text-amber-300 border-amber-500/30",
  PAUSED_FOR_APPROVAL: "bg-amber-500/15 text-amber-300 border-amber-500/30",
  PARTIAL_FIT: "bg-amber-500/15 text-amber-300 border-amber-500/30",
  PENDING: "bg-amber-500/15 text-amber-300 border-amber-500/30",
  RUNNING: "bg-sky-500/15 text-sky-300 border-sky-500/30",
  QUEUED: "bg-indigo-500/15 text-indigo-300 border-indigo-500/30",
  SENDING: "bg-sky-500/15 text-sky-300 border-sky-500/30",
  FAILED: "bg-rose-500/15 text-rose-300 border-rose-500/30",
  UNKNOWN: "bg-rose-500/15 text-rose-300 border-rose-500/30",
  CRITICAL: "bg-rose-500/15 text-rose-300 border-rose-500/30",
  PARTIAL_FAILURE: "bg-rose-500/15 text-rose-300 border-rose-500/30",
  DISQUALIFIED: "bg-slate-500/15 text-slate-300 border-slate-500/30",
  CANCELLED: "bg-slate-500/15 text-slate-400 border-slate-500/30",
  REJECTED: "bg-rose-500/15 text-rose-300 border-rose-500/30",
  WARNING: "bg-amber-500/15 text-amber-300 border-amber-500/30",
  ERROR: "bg-rose-500/15 text-rose-300 border-rose-500/30",
};

export function StatusBadge({ status }: { status?: string | null }) {
  const normalized = (status || "UNKNOWN").toUpperCase();
  const cls = STYLES[normalized] || "bg-slate-700/40 text-slate-200 border-slate-600";
  return (
    <span
      className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-medium tracking-wide ${cls}`}
    >
      {normalized}
    </span>
  );
}

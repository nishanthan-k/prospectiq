import { ExternalLink } from "lucide-react";
import type { BriefCitation } from "../api/types";

export function EvidenceCard({ citation }: { citation: BriefCitation }) {
  const pct = Math.round(Math.min(1, Math.max(0, citation.confidence)) * 100);
  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
      <div className="mb-1.5 flex items-center justify-between gap-2">
        <span className="text-xs font-semibold tracking-wide text-indigo-300 uppercase">
          {citation.key}
        </span>
        <span className="rounded-full bg-slate-800 px-2 py-0.5 text-[11px] text-slate-300">
          Confidence {pct}%
        </span>
      </div>
      <p className="text-sm text-slate-200">
        {typeof citation.value === "string"
          ? citation.value
          : JSON.stringify(citation.value)}
      </p>
      {citation.source_quote && (
        <blockquote className="mt-2 border-l-2 border-indigo-500/50 pl-3 text-xs text-slate-400 italic">
          "{citation.source_quote}"
        </blockquote>
      )}
      {citation.source_url && (
        <a
          href={citation.source_url}
          target="_blank"
          rel="noreferrer"
          className="mt-2 inline-flex items-center gap-1 text-xs text-sky-400 hover:underline"
        >
          <ExternalLink className="h-3 w-3" />
          {citation.source_url}
        </a>
      )}
    </div>
  );
}

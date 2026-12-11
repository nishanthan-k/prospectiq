import { useEffect, useState } from "react";
import { useParams, useSearchParams } from "react-router-dom";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Download, Radio } from "lucide-react";
import { api } from "../api/client";
import { subscribeTaskEvents, type ParsedSseEvent } from "../api/sse";
import { EvidenceCard } from "../components/EvidenceCard";
import { StatusBadge } from "../components/StatusBadge";
import { StepTimeline } from "../components/StepTimeline";

export function SessionDetailPage() {
  const { sessionId } = useParams<{ sessionId: string }>();
  const [searchParams] = useSearchParams();
  const qc = useQueryClient();
  const [liveEvents, setLiveEvents] = useState<ParsedSseEvent[]>([]);
  const [streamActive, setStreamActive] = useState(false);

  const detailQuery = useQuery({
    queryKey: ["session-detail", sessionId],
    queryFn: () => api.getSessionDetail(sessionId!),
    enabled: Boolean(sessionId),
    refetchInterval: streamActive ? 2500 : false,
  });

  const briefQuery = useQuery({
    queryKey: ["session-brief", sessionId],
    queryFn: () => api.getSessionBrief(sessionId!),
    enabled: Boolean(sessionId),
  });

  const requestedTaskId = searchParams.get("task");
  const latestTask = detailQuery.data?.tasks?.[detailQuery.data.tasks.length - 1];
  const latestTaskStatus = latestTask?.status;
  const activeTaskId = requestedTaskId || latestTask?.id;

  const stepsQuery = useQuery({
    queryKey: ["task-steps", activeTaskId],
    queryFn: () => api.getTaskSteps(activeTaskId!),
    enabled: Boolean(activeTaskId),
    refetchInterval: streamActive ? 2500 : false,
  });

  const toolsQuery = useQuery({
    queryKey: ["task-tools", activeTaskId],
    queryFn: () => api.getTaskTools(activeTaskId!),
    enabled: Boolean(activeTaskId),
    refetchInterval: streamActive ? 2500 : false,
  });

  useEffect(() => {
    if (!activeTaskId) return;
    if (
      latestTaskStatus &&
      ["COMPLETED", "FAILED", "CANCELLED", "WAITING_FOR_APPROVAL", "INTERRUPTED"].includes(
        latestTaskStatus,
      ) &&
      !requestedTaskId
    ) {
      return;
    }

    const ctrl = new AbortController();
    setStreamActive(true);
    setLiveEvents([]);
    subscribeTaskEvents(
      activeTaskId,
      (evt) => {
        setLiveEvents((prev) => [...prev.slice(-30), evt]);
        void qc.invalidateQueries({ queryKey: ["session-detail", sessionId] });
        void qc.invalidateQueries({ queryKey: ["session-brief", sessionId] });
        void qc.invalidateQueries({ queryKey: ["task-steps", activeTaskId] });
        void qc.invalidateQueries({ queryKey: ["task-tools", activeTaskId] });
        if (evt.event === "done") {
          setStreamActive(false);
        }
      },
      ctrl.signal,
    ).catch(() => {
      setStreamActive(false);
    });

    return () => {
      ctrl.abort();
      setStreamActive(false);
    };
  }, [activeTaskId, requestedTaskId, latestTaskStatus, qc, sessionId]);

  function handleDownloadMarkdown() {
    if (!briefQuery.data?.markdown) return;
    const blob = new Blob([briefQuery.data.markdown], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${sessionId}_brief.md`;
    a.click();
    URL.revokeObjectURL(url);
  }

  const sess = detailQuery.data;
  const brief = briefQuery.data;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white">{sess?.title || "Session Detail"}</h1>
          <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-slate-400">
            <span>{sess?.company_name}</span>
            {sess?.domain && <span>· {sess.domain}</span>}
            {latestTask && <StatusBadge status={latestTask.status} />}
            {streamActive && (
              <span className="inline-flex items-center gap-1 text-sky-400">
                <Radio className="h-3.5 w-3.5 animate-pulse" />
                Live SSE Stream
              </span>
            )}
          </div>
        </div>

        {brief && (
          <button
            type="button"
            onClick={handleDownloadMarkdown}
            className="inline-flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-900 px-3.5 py-2 text-xs font-medium text-slate-200 hover:bg-slate-800"
          >
            <Download className="h-3.5 w-3.5" />
            Export AE Brief (.md)
          </button>
        )}
      </div>

      {brief?.qualification && (
        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h2 className="text-sm font-semibold text-white">Qualification Scorecard</h2>
            <div className="flex items-center gap-2">
              <StatusBadge status={brief.qualification.status} />
              <span className="text-sm font-bold text-indigo-300">
                {Math.round((brief.qualification.fit_score ?? 0) * 100)}% Fit
              </span>
            </div>
          </div>
          {(brief.qualification.proposal_hooks ?? []).length > 0 && (
            <ul className="mt-3 list-disc space-y-1 pl-5 text-xs text-slate-300">
              {brief.qualification.proposal_hooks?.map((h, i) => (
                <li key={i}>{h}</li>
              ))}
            </ul>
          )}
        </div>
      )}

      {liveEvents.length > 0 && (
        <div className="rounded-xl border border-sky-500/30 bg-sky-950/20 p-3 text-xs">
          <div className="mb-1.5 font-semibold text-sky-300">Live Task Events</div>
          <div className="max-h-32 space-y-1 overflow-y-auto font-mono text-[11px] text-slate-300">
            {liveEvents.map((ev, idx) => (
              <div key={idx}>
                [{ev.event}] {JSON.stringify(ev.data)}
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <div className="lg:col-span-2 space-y-4">
          <h2 className="text-sm font-semibold text-white">Execution Steps & Tool Audit</h2>
          <StepTimeline steps={stepsQuery.data ?? []} tools={toolsQuery.data ?? []} />
        </div>

        <div className="space-y-4">
          <h2 className="text-sm font-semibold text-white">
            Grounded Evidence ({(brief?.evidence ?? []).length})
          </h2>
          {(brief?.evidence ?? []).length === 0 ? (
            <div className="rounded-xl border border-slate-800 bg-slate-900/40 p-4 text-xs text-slate-400">
              No grounded citations captured yet.
            </div>
          ) : (
            (brief?.evidence ?? []).map((ev, idx) => <EvidenceCard key={idx} citation={ev} />)
          )}
        </div>
      </div>
    </div>
  );
}

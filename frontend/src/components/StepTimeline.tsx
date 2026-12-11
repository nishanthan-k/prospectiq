import { StatusBadge } from "./StatusBadge";
import type { TaskStepResponse, ToolExecutionResponse } from "../api/types";

export function StepTimeline({
  steps,
  tools,
}: {
  steps: TaskStepResponse[];
  tools: ToolExecutionResponse[];
}) {
  if (steps.length === 0 && tools.length === 0) {
    return (
      <div className="rounded-xl border border-slate-800 bg-slate-900/40 p-6 text-center text-sm text-slate-400">
        No execution checkpoints recorded yet.
      </div>
    );
  }

  return (
    <div className="space-y-4">
      {steps.map((step) => {
        const stepTools = tools.filter((t) => t.step_id === step.id);
        const content =
          typeof step.assistant_message?.content === "string"
            ? step.assistant_message.content
            : null;
        return (
          <div
            key={step.id}
            className="rounded-xl border border-slate-800 bg-slate-900/70 p-4"
          >
            <div className="mb-2 flex items-center justify-between text-xs text-slate-400">
              <span className="font-semibold text-slate-200">Step {step.step_index + 1}</span>
              <span>
                {step.prompt_tokens + step.completion_tokens} tokens · {Math.round(step.latency_ms)}ms
              </span>
            </div>

            {content && <p className="mb-3 text-sm whitespace-pre-wrap text-slate-200">{content}</p>}

            {stepTools.length > 0 && (
              <div className="space-y-2 border-t border-slate-800 pt-3">
                {stepTools.map((tool) => (
                  <div
                    key={tool.id}
                    className="rounded-lg border border-slate-800/80 bg-slate-950/70 p-3 text-xs"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <code className="font-mono font-semibold text-indigo-300">
                          {tool.tool_name}
                        </code>
                        <StatusBadge status={tool.status} />
                        {tool.approval_status !== "NONE" && (
                          <StatusBadge status={tool.approval_status} />
                        )}
                      </div>
                      <span className="text-slate-500">{Math.round(tool.latency_ms)}ms</span>
                    </div>
                    <pre className="mt-2 overflow-x-auto text-[11px] text-slate-400">
                      {JSON.stringify(tool.input_arguments, null, 2)}
                    </pre>
                    {tool.error_message && (
                      <div className="mt-1.5 text-rose-400">{tool.error_message}</div>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}

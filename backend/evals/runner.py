import argparse
import asyncio
import statistics
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import ValidationError
from sqlalchemy import func, select

from app.agent.models import AgentInvestigateRequest, AgentQualifyRequest, AgentRunRequest
from app.agent.service import investigate_company, qualify_company, run_sales_agent
from app.agent.workflows import (
    WorkflowNotFoundError,
    approve_tool_execution,
    reject_tool_execution,
)
from app.core.config import get_settings
from app.core.logger import log
from app.db import OutreachDispatch, TaskConflictError
from app.observability import get_langfuse_client, is_tracing_enabled, shutdown_langfuse
from app.research.evidence import _normalize_text
from app.research.models import ResearchRequest, ResearchResponse
from app.research.service import conduct_research
from evals.compare import compare_with_baseline, load_baseline
from evals.evaluators import EvalRunArtifact, evaluate_deterministic, evaluate_llm_judge
from evals.fixtures import (
    CassetteAsyncOpenAI,
    ephemeral_eval_db,
    load_dataset,
    load_page_bundle,
    offline_eval_seams,
)
from evals.schemas import (
    BenchmarkReport,
    CaseEvalResult,
    EvalScore,
    GoldenCase,
    SuiteSummary,
)

REPORTS_DIR = Path(__file__).resolve().parent / "reports"


class AsyncRpmPacer:
    """Async request-per-minute pacer protecting Gemini Free Tier quotas during live runs."""

    def __init__(self, rpm_limit: int) -> None:
        self._min_interval = 60.0 / float(max(1, rpm_limit))
        self._lock = asyncio.Lock()
        self._last_ts = 0.0

    async def wait_turn(self) -> None:
        async with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_ts
            if self._last_ts > 0 and elapsed < self._min_interval:
                await asyncio.sleep(self._min_interval - elapsed)
            self._last_ts = time.monotonic()


def _extract_source_chunks(fixture_id: Optional[str]) -> dict[str, str]:
    bundle = load_page_bundle(fixture_id)
    return {
        url: _normalize_text(" ".join(page.chunks) if page.chunks else page.content)
        for url, page in bundle.pages.items()
    }


def _extract_cassette_tokens(fake_client: Optional[CassetteAsyncOpenAI]) -> int:
    if fake_client is None:
        return 0
    turns = fake_client._completions._turns
    consumed = fake_client._completions._idx
    return sum(
        int(t.get("prompt_tokens", 25)) + int(t.get("completion_tokens", 15))
        for t in turns[:consumed]
    )


def _extract_exposed_tools(fake_client: Optional[CassetteAsyncOpenAI]) -> list[str]:
    if fake_client is None:
        return []
    seen: list[str] = []
    for batch in fake_client._completions.seen_tool_names:
        for name in batch:
            if name not in seen:
                seen.append(name)
    return seen


def _merge_unique_tools(existing: list[str], response_obj: Any) -> list[str]:
    out = list(existing)
    for tc in getattr(response_obj, "tool_calls", []) or []:
        name = getattr(tc, "tool_name", None)
        if isinstance(name, str) and name not in out:
            out.append(name)
    return out


async def _run_initial_turn(case: GoldenCase, db: Any) -> Any:
    payload = dict(case.input)
    mode = payload.pop("mode", None)
    if case.suite == "research" or (case.suite == "adversarial" and mode is None):
        return await conduct_research(ResearchRequest(**payload))
    if mode == "qualify":
        return await qualify_company(AgentQualifyRequest(**payload), db=db)
    if mode == "investigate":
        return await investigate_company(AgentInvestigateRequest(**payload), db=db)
    return await run_sales_agent(AgentRunRequest(**payload), db=db)


async def run_golden_case(
    case: GoldenCase,
    *,
    mode: Literal["offline", "live"] = "offline",
    live_web: bool = False,
    judge_model: Optional[str] = None,
    pacer: Optional[AsyncRpmPacer] = None,
) -> CaseEvalResult:
    """Execute one GoldenCase through the real ProspectIQ stack and score it cleanly."""
    t0 = time.perf_counter()
    if mode == "live" and pacer is not None:
        await pacer.wait_turn()

    use_fixtures = mode == "offline" or not live_web
    source_chunks = _extract_source_chunks(case.fixture_id) if use_fixtures else {}

    try:
        async with ephemeral_eval_db() as db_factory:
            async with offline_eval_seams(
                case,
                use_fake_llm=(mode == "offline"),
                use_fixtures=use_fixtures,
            ) as fake_client:
                async with db_factory() as db:
                    response = await _run_initial_turn(case, db)
                    current_session_id = getattr(response, "session_id", None)
                    current_task_id = getattr(response, "task_id", None)
                    intermediate_status: Optional[str] = (
                        getattr(response, "status", None) if case.follow_up_actions else None
                    )

                    pending_approvals = list(getattr(response, "pending_approvals", []) or [])
                    last_acted_exec_id: Optional[str] = None
                    follow_up_statuses: list[Optional[int]] = []
                    total_tokens = int(getattr(response, "total_tokens", 0) or 0)
                    executed_tools = _merge_unique_tools([], response)

                    for action in case.follow_up_actions:
                        if mode == "live" and pacer is not None:
                            await pacer.wait_turn()

                        act_name = action.action
                        act_payload = dict(action.payload)

                        if act_name == "qualify":
                            if current_session_id and "session_id" not in act_payload:
                                act_payload["session_id"] = current_session_id
                            response = await qualify_company(
                                AgentQualifyRequest(**act_payload), db=db
                            )
                            total_tokens += int(getattr(response, "total_tokens", 0) or 0)
                            executed_tools = _merge_unique_tools(executed_tools, response)
                            follow_up_statuses.append(200)
                        elif act_name == "investigate":
                            if current_session_id and "session_id" not in act_payload:
                                act_payload["session_id"] = current_session_id
                            response = await investigate_company(
                                AgentInvestigateRequest(**act_payload), db=db
                            )
                            total_tokens += int(getattr(response, "total_tokens", 0) or 0)
                            executed_tools = _merge_unique_tools(executed_tools, response)
                            follow_up_statuses.append(200)
                        elif act_name == "run":
                            if current_session_id and "session_id" not in act_payload:
                                act_payload["session_id"] = current_session_id
                            response = await run_sales_agent(AgentRunRequest(**act_payload), db=db)
                            total_tokens += int(getattr(response, "total_tokens", 0) or 0)
                            executed_tools = _merge_unique_tools(executed_tools, response)
                            pending_approvals = list(
                                getattr(response, "pending_approvals", []) or []
                            )
                            current_task_id = getattr(response, "task_id", current_task_id)
                            follow_up_statuses.append(200)
                        elif act_name in ("approve", "duplicate_approve", "reject"):
                            target_exec_id = act_payload.get("tool_execution_id")
                            if not target_exec_id:
                                if act_name == "duplicate_approve" and last_acted_exec_id:
                                    target_exec_id = last_acted_exec_id
                                elif pending_approvals:
                                    target_exec_id = pending_approvals[0].tool_execution_id
                                    pending_approvals = pending_approvals[1:]
                            if not current_task_id or not target_exec_id:
                                follow_up_statuses.append(404)
                                continue

                            try:
                                if act_name in ("approve", "duplicate_approve"):
                                    response = await approve_tool_execution(
                                        db=db,
                                        task_id=current_task_id,
                                        tool_execution_id=str(target_exec_id),
                                        reviewer=act_payload.get("reviewer"),
                                        reason=act_payload.get("reason"),
                                        modified_arguments=act_payload.get("modified_arguments"),
                                    )
                                else:
                                    response = await reject_tool_execution(
                                        db=db,
                                        task_id=current_task_id,
                                        tool_execution_id=str(target_exec_id),
                                        reviewer=act_payload.get("reviewer"),
                                        reason=str(
                                            act_payload.get("reason") or "Rejected in evaluation"
                                        ),
                                    )
                                last_acted_exec_id = str(target_exec_id)
                                follow_up_statuses.append(200)
                                total_tokens = max(
                                    total_tokens, int(getattr(response, "total_tokens", 0) or 0)
                                )
                                executed_tools = _merge_unique_tools(executed_tools, response)
                                pending_approvals = list(
                                    getattr(response, "pending_approvals", []) or []
                                )
                            except TaskConflictError:
                                follow_up_statuses.append(409)
                            except WorkflowNotFoundError:
                                follow_up_statuses.append(404)
                            except ValidationError:
                                follow_up_statuses.append(422)

                    dispatch_count = 0
                    if current_task_id:
                        cnt_stmt = select(func.count(OutreachDispatch.id)).where(
                            OutreachDispatch.task_id == current_task_id
                        )
                        dispatch_count = int((await db.execute(cnt_stmt)).scalar() or 0)

                    if isinstance(response, ResearchResponse) and total_tokens == 0:
                        total_tokens = _extract_cassette_tokens(fake_client)

                    exposed_tools = _extract_exposed_tools(fake_client)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        final_status = str(getattr(response, "status", "COMPLETED"))
        steps_taken = int(
            getattr(response, "steps_taken", 1 if isinstance(response, ResearchResponse) else 0)
        )

        artifact = EvalRunArtifact(
            case=case,
            mode=mode,
            response=response,
            status=final_status,
            intermediate_status=intermediate_status,
            total_tokens=total_tokens,
            latency_ms=latency_ms,
            steps_taken=steps_taken,
            dispatch_count=dispatch_count,
            executed_tools=executed_tools,
            exposed_tools=exposed_tools,
            follow_up_statuses=follow_up_statuses,
            source_chunks=source_chunks,
        )
        scores: list[EvalScore] = evaluate_deterministic(artifact)

        if mode == "live":
            resp_dict = (
                dict(response.model_dump())
                if hasattr(response, "model_dump")
                else (response if isinstance(response, dict) else {})
            )
            judge_scores = await evaluate_llm_judge(
                case=case, response_dict=resp_dict, judge_model=judge_model
            )
            scores.extend(judge_scores)

        case_passed = all(s.passed for s in scores)
        return CaseEvalResult(
            case_id=case.id,
            suite=case.suite,
            mode=mode,
            passed=case_passed,
            status=final_status,
            intermediate_status=intermediate_status,
            total_tokens=total_tokens,
            latency_ms=latency_ms,
            dispatch_count=dispatch_count,
            executed_tools=executed_tools,
            scores=scores,
        )
    except Exception as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        log.error(f"Eval case '{case.id}' crashed: {exc}")
        return CaseEvalResult(
            case_id=case.id,
            suite=case.suite,
            mode=mode,
            passed=False,
            status="ERROR",
            latency_ms=latency_ms,
            error=str(exc),
        )


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 2)
    idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return round(sorted_vals[idx], 2)


def _summarize_suite(suite_name: str, items: list[CaseEvalResult]) -> SuiteSummary:
    total = len(items)
    passed = sum(1 for c in items if c.passed)
    metric_buckets: dict[str, list[float]] = {}
    for c in items:
        for s in c.scores:
            metric_buckets.setdefault(s.name, []).append(s.value)

    metric_means = {
        name: round(statistics.mean(vals), 4)
        for name, vals in sorted(metric_buckets.items())
        if vals
    }
    mean_tokens = round(statistics.mean(c.total_tokens for c in items), 2) if items else 0.0
    latencies = sorted(c.latency_ms for c in items)
    return SuiteSummary(
        suite=suite_name,
        total_cases=total,
        passed_cases=passed,
        pass_rate=round(passed / total, 4) if total else 0.0,
        metric_means=metric_means,
        mean_total_tokens=mean_tokens,
        p50_latency_ms=_percentile(latencies, 50.0),
        p95_latency_ms=_percentile(latencies, 95.0),
    )


def _format_markdown_report(report: BenchmarkReport) -> str:
    lines = [
        f"# ProspectIQ Level 6 Benchmark Report (`{report.run_id}`)",
        "",
        f"- **Mode:** `{report.mode}` | **Model:** `{report.model}` | **Passed:** `{report.overall.passed_cases}/{report.overall.total_cases}` (`{report.overall.pass_rate:.1%}`)",
        f"- **Regression Gate:** `{'PASS' if report.regression_passed else 'FAIL'}`",
        "",
        "## Overall Metrics",
        "| Metric | Mean |",
        "| :--- | ---: |",
    ]
    for k, v in report.overall.metric_means.items():
        lines.append(f"| `{k}` | `{v:.4f}` |")
    if report.gate_failures:
        lines.extend(["", "## Gate Failures"] + [f"- {f}" for f in report.gate_failures])
    if report.gate_warnings:
        lines.extend(["", "## Gate Warnings"] + [f"- {w}" for w in report.gate_warnings])
    failed = [c for c in report.cases if not c.passed]
    if failed:
        lines.extend(["", "## Failed Cases"])
        for c in failed:
            reasons = "; ".join(f"{s.name}({s.comment})" for s in c.scores if not s.passed)
            lines.append(f"- `{c.case_id}` ({c.suite}): {c.error or reasons}")
    return "\n".join(lines) + "\n"


def _write_report_files(report: BenchmarkReport, reports_dir: Path = REPORTS_DIR) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / f"benchmark_{report.run_id}.json"
    md_path = reports_dir / f"benchmark_{report.run_id}.md"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(_format_markdown_report(report), encoding="utf-8")


async def run_benchmark(
    *,
    mode: Literal["offline", "live"] = "offline",
    suite: str = "all",
    live_web: bool = False,
    max_concurrency: Optional[int] = None,
    rpm_limit: int = 10,
    judge_model: Optional[str] = None,
    experiment_name: Optional[str] = None,
    compare_baseline_path: Optional[Path] = None,
    save_report: bool = True,
    reports_dir: Path = REPORTS_DIR,
) -> BenchmarkReport:
    """Execute a full or filtered evaluation benchmark and apply optional baseline gates."""
    settings = get_settings()
    cases = load_dataset(suite)
    concurrency = max_concurrency or (1 if mode == "live" else 4)
    pacer = AsyncRpmPacer(rpm_limit) if mode == "live" else None

    lf_client = get_langfuse_client() if (mode == "live" and is_tracing_enabled()) else None
    results: list[CaseEvalResult] = []

    if lf_client is not None and experiment_name:
        from langfuse.experiment import Evaluation, LocalExperimentItem

        case_by_id = {c.id: c for c in cases}
        local_items: list[LocalExperimentItem] = [
            LocalExperimentItem(
                input={"case_id": c.id, **c.input},
                expected_output=c.expected_output.model_dump(),
                metadata={"suite": c.suite, "fixture_id": c.fixture_id},
            )
            for c in cases
        ]

        async def _exp_task(*, item: Any, **_kwargs: Any) -> dict[str, Any]:
            item_input = item.get("input", {}) if isinstance(item, dict) else item.input
            cid = str(item_input.get("case_id"))
            res = await run_golden_case(
                case_by_id[cid],
                mode=mode,
                live_web=live_web,
                judge_model=judge_model,
                pacer=pacer,
            )
            results.append(res)
            return res.model_dump()

        def _exp_eval(*, output: Any, **_kwargs: Any) -> list[Evaluation]:
            evals: list[Evaluation] = []
            if isinstance(output, dict):
                for s in output.get("scores") or []:
                    evals.append(
                        Evaluation(
                            name=s["name"],
                            value=s["value"],
                            data_type=s.get("data_type", "NUMERIC"),
                            comment=s.get("comment", ""),
                        )
                    )
            return evals

        try:
            lf_client.run_experiment(
                name=experiment_name,
                data=local_items,
                task=_exp_task,
                evaluators=[_exp_eval],
                max_concurrency=concurrency,
                metadata={"mode": mode, "suite": suite},
            )
        finally:
            shutdown_langfuse()
    else:
        sem = asyncio.Semaphore(concurrency)

        async def _bounded_run(c: GoldenCase) -> CaseEvalResult:
            async with sem:
                return await run_golden_case(
                    c,
                    mode=mode,
                    live_web=live_web,
                    judge_model=judge_model,
                    pacer=pacer,
                )

        results = list(await asyncio.gather(*[_bounded_run(c) for c in cases]))

    by_suite: dict[str, list[CaseEvalResult]] = {}
    for res in results:
        by_suite.setdefault(res.suite, []).append(res)

    suite_summaries = {
        s_name: _summarize_suite(s_name, items) for s_name, items in by_suite.items()
    }
    overall_summary = _summarize_suite("all", results)

    resolved_judge = (
        (judge_model or settings.eval_judge_model or settings.default_model)
        if mode == "live"
        else None
    )
    report = BenchmarkReport(
        run_id=f"{mode}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}",
        mode=mode,
        model=settings.default_model if mode == "live" else "offline-cassette",
        judge_model=resolved_judge,
        created_at=datetime.now(timezone.utc).isoformat(),
        overall=overall_summary,
        suites=suite_summaries,
        cases=results,
    )

    baseline = load_baseline(compare_baseline_path) if compare_baseline_path else None
    passed, failures, warnings = compare_with_baseline(report, baseline)
    report.regression_passed = passed
    report.gate_failures = failures
    report.gate_warnings = warnings

    if save_report:
        _write_report_files(report, reports_dir=reports_dir)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="ProspectIQ Level 6 Benchmark Runner")
    parser.add_argument("--mode", choices=["offline", "live"], default="offline")
    parser.add_argument(
        "--suite",
        choices=["all", "research", "qualification", "outreach_hitl", "adversarial"],
        default="all",
    )
    parser.add_argument("--live-web", action="store_true")
    parser.add_argument("--max-concurrency", type=int, default=None)
    parser.add_argument("--rpm-limit", type=int, default=10)
    parser.add_argument("--judge-model", default=None)
    parser.add_argument("--experiment-name", default=None)
    parser.add_argument("--compare-baseline", type=Path, default=None)
    parser.add_argument("--fail-on-regression", action="store_true")
    parser.add_argument("--update-baseline", type=Path, default=None)
    parser.add_argument("--no-report", action="store_true")
    args = parser.parse_args()

    report = asyncio.run(
        run_benchmark(
            mode=args.mode,
            suite=args.suite,
            live_web=args.live_web,
            max_concurrency=args.max_concurrency,
            rpm_limit=args.rpm_limit,
            judge_model=args.judge_model,
            experiment_name=args.experiment_name,
            compare_baseline_path=args.compare_baseline,
            save_report=not args.no_report,
        )
    )

    if args.update_baseline is not None:
        args.update_baseline.parent.mkdir(parents=True, exist_ok=True)
        args.update_baseline.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    print(_format_markdown_report(report))
    if args.fail_on_regression and not report.regression_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()

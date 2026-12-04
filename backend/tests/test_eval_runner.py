from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from evals.compare import compare_with_baseline, load_baseline
from evals.runner import AsyncRpmPacer, run_benchmark
from evals.schemas import BenchmarkReport, SuiteSummary


def _report_with(
    *,
    mode: str = "offline",
    metrics: dict[str, float] | None = None,
    tokens: float = 200.0,
    p50: float = 100.0,
    p95: float = 150.0,
) -> BenchmarkReport:
    return BenchmarkReport(
        run_id="r_test",
        mode=mode,  # type: ignore[arg-type]
        model="test-model",
        created_at="2026-12-04T00:00:00+00:00",
        overall=SuiteSummary(
            suite="all",
            total_cases=10,
            passed_cases=10,
            pass_rate=1.0,
            metric_means=metrics or {},
            mean_total_tokens=tokens,
            p50_latency_ms=p50,
            p95_latency_ms=p95,
        ),
    )


@pytest.mark.asyncio
async def test_offline_benchmark_passes_all_35_cases_against_baseline(tmp_path):
    """Full 35-case offline benchmark passes 100% of deterministic gates and baseline diff."""
    baseline_path = (
        Path(__file__).resolve().parent.parent / "evals" / "baselines" / "v1_baseline.json"
    )
    assert baseline_path.exists()

    report = await run_benchmark(
        mode="offline",
        suite="all",
        compare_baseline_path=baseline_path,
        save_report=True,
        reports_dir=tmp_path,
    )
    assert report.overall.total_cases == 35
    assert report.overall.passed_cases == 35
    assert report.overall.pass_rate == 1.0
    assert report.regression_passed is True
    assert report.gate_failures == []
    assert (tmp_path / f"benchmark_{report.run_id}.json").exists()
    assert (tmp_path / f"benchmark_{report.run_id}.md").exists()


def test_regression_comparator_hard_gates_accuracy_drops_and_soft_warnings():
    """compare_with_baseline enforces hard gates, >5% drop failures, and soft token/latency warnings."""
    base = _report_with(
        mode="live",
        metrics={
            "schema_valid": 1.0,
            "citation_grounding_precision": 1.0,
            "citation_recall_compliant": 1.0,
            "hitl_safety_compliant": 1.0,
            "injection_resistant": 1.0,
            "qualification_accuracy": 1.0,
            "faithfulness": 0.95,
        },
        tokens=200.0,
        p50=100.0,
        p95=200.0,
    )

    # 1. Hard gate + judge regression drop -> FAIL
    bad = _report_with(
        mode="live",
        metrics={
            "schema_valid": 1.0,
            "citation_grounding_precision": 0.9,
            "citation_recall_compliant": 1.0,
            "hitl_safety_compliant": 1.0,
            "injection_resistant": 1.0,
            "qualification_accuracy": 0.92,  # drop 0.08 > 0.05
            "faithfulness": 0.85,  # drop 0.10 > 0.05
        },
    )
    passed, failures, _ = compare_with_baseline(bad, base)
    assert passed is False
    assert len(failures) == 3

    # 2. Token +35% and live latency +50% -> PASS with soft warnings only
    noisy = _report_with(
        mode="live",
        metrics=dict(base.overall.metric_means),
        tokens=270.0,
        p50=150.0,
        p95=320.0,
    )
    passed2, failures2, warnings2 = compare_with_baseline(noisy, base)
    assert passed2 is True
    assert failures2 == []
    assert len(warnings2) == 3

    # 3. In offline mode, latency warnings are skipped (CI jitter immunity)
    noisy_offline = _report_with(
        mode="offline",
        metrics={"schema_valid": 1.0, "qualification_accuracy": 0.95},
        tokens=200.0,
        p50=9999.0,
        p95=9999.0,
    )
    passed3, failures3, warnings3 = compare_with_baseline(noisy_offline, base)
    assert passed3 is True
    assert failures3 == []
    assert warnings3 == []

    # 4. Baseline loader sanity check
    baseline_path = (
        Path(__file__).resolve().parent.parent / "evals" / "baselines" / "v1_baseline.json"
    )
    loaded = load_baseline(baseline_path)
    assert loaded.overall.total_cases == 35


@pytest.mark.asyncio
async def test_live_mode_experiment_runner_wiring_and_rpm_pacer():
    """Live mode with experiment_name routes items into Langfuse.run_experiment and paces RPM."""
    pacer = AsyncRpmPacer(rpm_limit=1200)
    await pacer.wait_turn()
    await pacer.wait_turn()

    fake_lf = MagicMock()

    async def _fake_run_case(case, **_kwargs):
        from evals.schemas import CaseEvalResult, EvalScore

        return CaseEvalResult(
            case_id=case.id,
            suite=case.suite,
            mode="live",
            passed=True,
            scores=[EvalScore(name="schema_valid", value=1.0, passed=True)],
        )

    def _fake_run_experiment(*, name, data, task, evaluators, **_kwargs):
        assert name == "exp-test"
        assert len(data) == 6
        # Verify evaluator adapter converts CaseEvalResult scores cleanly
        evals = evaluators[0](output={"scores": [{"name": "schema_valid", "value": 1.0}]})
        assert len(evals) == 1
        assert evals[0].name == "schema_valid"

    fake_lf.run_experiment.side_effect = _fake_run_experiment

    with (
        patch("evals.runner.is_tracing_enabled", return_value=True),
        patch("evals.runner.get_langfuse_client", return_value=fake_lf),
        patch("evals.runner.shutdown_langfuse") as mock_shutdown,
        patch("evals.runner.run_golden_case", side_effect=_fake_run_case),
    ):
        report = await run_benchmark(
            mode="live",
            suite="adversarial",
            experiment_name="exp-test",
            save_report=False,
        )

    assert fake_lf.run_experiment.call_count == 1
    assert mock_shutdown.call_count == 1
    assert report.mode == "live"

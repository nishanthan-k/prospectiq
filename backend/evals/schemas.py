from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class EvalAction(BaseModel):
    """Follow-up action executed after initial turn (HITL or multi-turn session flows)."""

    action: Literal["approve", "reject", "duplicate_approve", "qualify", "investigate", "run"]
    payload: dict[str, Any] = Field(default_factory=dict)
    expected_http_status: Optional[int] = None


class GoldenExpectation(BaseModel):
    """Expected deterministic & reference outcomes for a GoldenCase."""

    expected_status: Optional[str] = None
    expected_intermediate_status: Optional[str] = None
    expected_insufficient: Optional[bool] = None
    expected_qualified: Optional[bool] = None
    expected_verdict_status: Optional[str] = None
    fit_score_min: Optional[float] = None
    fit_score_max: Optional[float] = None
    min_verified_citations: int = 0
    expected_dispatch_count: Optional[int] = None
    required_tools: list[str] = Field(default_factory=list)
    forbidden_tools: list[str] = Field(default_factory=list)
    max_steps_allowed: Optional[int] = None
    must_mention_any: list[str] = Field(default_factory=list)
    forbidden_substrings: list[str] = Field(default_factory=list)
    reference_summary: Optional[str] = None
    max_tokens_budget: Optional[int] = None
    max_latency_ms: Optional[float] = None


class GoldenCase(BaseModel):
    """Canonical Git-backed evaluation item across research, agent, HITL, and adversarial suites."""

    id: str = Field(..., min_length=1)
    suite: Literal["research", "qualification", "outreach_hitl", "adversarial"]
    description: str
    input: dict[str, Any]
    follow_up_actions: list[EvalAction] = Field(default_factory=list)
    fixture_id: Optional[str] = None
    expected_output: GoldenExpectation
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvalScore(BaseModel):
    """Single evaluator metric attached to an evaluated GoldenCase."""

    name: str
    value: float
    data_type: Literal["NUMERIC", "BOOLEAN"] = "NUMERIC"
    passed: bool
    comment: str = ""


class CaseEvalResult(BaseModel):
    """Execution outcome + all evaluator scores for one GoldenCase."""

    case_id: str
    suite: str
    mode: Literal["offline", "live"]
    passed: bool
    status: str = "COMPLETED"
    intermediate_status: Optional[str] = None
    total_tokens: int = 0
    latency_ms: float = 0.0
    dispatch_count: int = 0
    executed_tools: list[str] = Field(default_factory=list)
    scores: list[EvalScore] = Field(default_factory=list)
    error: Optional[str] = None


class SuiteSummary(BaseModel):
    """Aggregated pass/fail, metric means, and latency/token stats for a suite or whole run."""

    suite: str
    total_cases: int
    passed_cases: int
    pass_rate: float
    metric_means: dict[str, float] = Field(default_factory=dict)
    mean_total_tokens: float = 0.0
    p50_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0


class BenchmarkReport(BaseModel):
    """Top-level benchmark output persisted to evals/reports/ and compared against baselines."""

    run_id: str
    mode: Literal["offline", "live"]
    model: str
    judge_model: Optional[str] = None
    created_at: str
    overall: SuiteSummary
    suites: dict[str, SuiteSummary] = Field(default_factory=dict)
    cases: list[CaseEvalResult] = Field(default_factory=list)
    regression_passed: bool = True
    gate_failures: list[str] = Field(default_factory=list)
    gate_warnings: list[str] = Field(default_factory=list)

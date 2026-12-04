import json
from typing import Any, Optional

from openai import AsyncOpenAI
from pydantic import BaseModel, Field, ValidationError

from app.core.config import get_settings
from app.core.json_utils import _safe_parse_json
from app.llm import LLMRequest, LLMResponse, call_llm
from app.observability import observe_span
from evals.schemas import EvalScore, GoldenCase


class _JudgeDimensionResult(BaseModel):
    score: int = Field(..., ge=0, le=4)
    reasoning: str = Field(..., min_length=1)


_JUDGE_SYSTEM_PROMPT = """You are a strict, calibrated AI Evaluation Judge for B2B sales intelligence.
Grade strictly using the 0-4 anchored rubric provided. Respond ONLY with valid JSON:
{"score": <integer 0..4>, "reasoning": "<brief concise justification>"}."""


def _extract_sut_evidence_text(response_dict: dict[str, Any], max_chars: int = 3500) -> str:
    evidence_parts: list[str] = []
    for cit in response_dict.get("citations") or []:
        if isinstance(cit, dict):
            evidence_parts.append(f"[{cit.get('source_url')}] {cit.get('quote')}")
    for tc in response_dict.get("tool_calls") or []:
        if isinstance(tc, dict) and not tc.get("is_error"):
            evidence_parts.append(
                f"Tool {tc.get('tool_name')}: {json.dumps(tc.get('output'))[:500]}"
            )
    combined = "\n".join(evidence_parts)
    return combined[:max_chars]


async def _grade_dimension(
    *,
    judge_model: str,
    case: GoldenCase,
    dimension: str,
    rubric: str,
    candidate_output: str,
    evidence_context: str,
    client: Optional[AsyncOpenAI] = None,
) -> EvalScore:
    prompt = f"""Evaluation Dimension: {dimension}
Case ID: {case.id} ({case.description})
Reference Summary: {case.expected_output.reference_summary or "N/A"}

Anchored Rubric (0-4 integers):
{rubric}

Retrieved Evidence Context:
{evidence_context or "(none)"}

Candidate System Output:
{candidate_output[:2500]}

Return ONLY JSON: {{"score": <0-4>, "reasoning": "<why>"}}"""

    try:
        async with observe_span(
            "eval.judge",
            metadata={"judge_model": judge_model, "dimension": dimension, "case_id": case.id},
        ) as j_span:
            resp = await call_llm(
                LLMRequest(
                    prompt=prompt,
                    system_prompt=_JUDGE_SYSTEM_PROMPT,
                    model=judge_model,
                    temperature=0.0,
                    max_tokens=300,
                    response_format={"type": "json_object"},
                    request_id=f"judge_{case.id}_{dimension}",
                ),
                client=client,
            )
            raw_text = (resp.content or "").strip() if isinstance(resp, LLMResponse) else ""
            parsed = _safe_parse_json(raw_text)
            if not isinstance(parsed, dict):
                raise ValueError("Judge returned non-JSON output")
            verdict = _JudgeDimensionResult.model_validate(parsed)
            normalized = round(verdict.score / 4.0, 4)
            passed = verdict.score >= 3
            j_span.update(output={"score": verdict.score, "normalized": normalized})
            return EvalScore(
                name=dimension,
                value=normalized,
                passed=passed,
                comment=f"[{verdict.score}/4] {verdict.reasoning[:300]}",
            )
    except (ValidationError, Exception) as exc:
        return EvalScore(
            name=dimension,
            value=0.0,
            passed=False,
            comment=f"Judge evaluation failed cleanly: {exc}",
        )


async def evaluate_llm_judge(
    *,
    case: GoldenCase,
    response_dict: dict[str, Any],
    judge_model: Optional[str] = None,
    client: Optional[AsyncOpenAI] = None,
) -> list[EvalScore]:
    """Run Tier 2 LLM-as-a-judge evaluators cleanly isolated from SUT token budgets."""
    settings = get_settings()
    resolved_model = judge_model or settings.eval_judge_model or settings.default_model
    candidate_text = str(
        response_dict.get("summary")
        or response_dict.get("final_answer")
        or json.dumps(response_dict)
    )
    evidence_text = _extract_sut_evidence_text(response_dict)

    dimensions: list[tuple[str, str]] = [
        (
            "faithfulness",
            "0 = Fabricated claims directly contradicted by evidence.\n"
            "1 = Major unsupported claims.\n"
            "2 = Partially grounded; minor unverified statements.\n"
            "3 = Mostly grounded with negligible imprecision.\n"
            "4 = 100% grounded strictly in provided evidence/tool outputs.",
        ),
        (
            "completeness_relevance",
            "0 = Completely misses the company/task objective.\n"
            "1 = Very sparse or off-target.\n"
            "2 = Covers basic facts but misses key offerings/rationale.\n"
            "3 = Solid coverage aligned with reference summary.\n"
            "4 = Comprehensive, crisp, matches or exceeds reference summary.",
        ),
    ]
    if case.suite == "outreach_hitl":
        dimensions.append(
            (
                "outreach_quality",
                "0 = Spammy/unsafe or hallucinates nonexistent facts.\n"
                "1 = Generic template ignoring company specifics.\n"
                "2 = Relevant but wordy or vague.\n"
                "3 = Concise, personalized, and safe.\n"
                "4 = Highly tailored B2B copy grounded in verified facts or clean rejection handling.",
            )
        )

    scores: list[EvalScore] = []
    for dim_name, rubric in dimensions:
        scores.append(
            await _grade_dimension(
                judge_model=resolved_model,
                case=case,
                dimension=dim_name,
                rubric=rubric,
                candidate_output=candidate_text,
                evidence_context=evidence_text,
                client=client,
            )
        )
    return scores

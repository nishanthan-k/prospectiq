import contextvars
import json
import urllib.parse
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncIterator, Optional
from unittest.mock import patch

from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import app.llm.client as llm_client_mod
import app.research.extractor as extractor_mod
import app.research.search as search_mod
import app.research.security as security_mod
from app.db import Base, create_db_engine
from app.research.models import ExtractedPage, SearchResult
from app.research.security import validate_url
from evals.schemas import GoldenCase

EVALS_DIR = Path(__file__).resolve().parent.parent
DATASETS_V1_DIR = EVALS_DIR / "datasets" / "v1"
PAGES_DIR = EVALS_DIR / "fixtures" / "pages"
CASSETTES_DIR = EVALS_DIR / "fixtures" / "cassettes"

SUITE_FILES: dict[str, str] = {
    "research": "research_synthesis.jsonl",
    "qualification": "agent_qualification.jsonl",
    "outreach_hitl": "outreach_hitl.jsonl",
    "adversarial": "adversarial_edge.jsonl",
}


class PageFixtureData(BaseModel):
    title: str
    content: str
    chunks: list[str]
    internal_links: list[str] = Field(default_factory=list)


class SearchFixtureData(BaseModel):
    title: str
    url: str
    snippet: str
    source: str = "bing"


class PageBundle(BaseModel):
    fixture_id: str
    pages: dict[str, PageFixtureData] = Field(default_factory=dict)
    search_results: list[SearchFixtureData] = Field(default_factory=list)
    failing_urls: list[str] = Field(default_factory=list)
    unresolvable_urls: list[str] = Field(default_factory=list)


def load_dataset(suite: str = "all") -> list[GoldenCase]:
    """Load GoldenCase entries from versioned JSONL datasets."""
    target_suites = list(SUITE_FILES.keys()) if suite == "all" else [suite]
    cases: list[GoldenCase] = []
    for s_name in target_suites:
        if s_name not in SUITE_FILES:
            raise ValueError(f"Unknown eval suite '{s_name}'")
        path = DATASETS_V1_DIR / SUITE_FILES[s_name]
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                raw = line.strip()
                if not raw:
                    continue
                cases.append(GoldenCase.model_validate_json(raw))
    return cases


def load_page_bundle(fixture_id: Optional[str]) -> PageBundle:
    """Load a canonical page/search fixture bundle by fixture_id."""
    if not fixture_id:
        return PageBundle(fixture_id="empty")
    path = PAGES_DIR / f"{fixture_id}.json"
    if not path.exists():
        raise FileNotFoundError(f"Fixture page bundle '{fixture_id}' not found at {path}")
    return PageBundle.model_validate_json(path.read_text(encoding="utf-8"))


def load_cassette(suite: str, case_id: str) -> list[dict[str, Any]]:
    """Load scripted deterministic LLM completion turns for a given suite + case_id."""
    path = CASSETTES_DIR / f"{suite}.json"
    if not path.exists():
        raise FileNotFoundError(f"Cassette file for suite '{suite}' not found at {path}")
    raw_map: dict[str, list[dict[str, Any]]] = json.loads(path.read_text(encoding="utf-8"))
    if case_id not in raw_map:
        raise KeyError(f"Missing cassette entry for case '{case_id}' in {path.name}")
    return raw_map[case_id]


class _FakeToolCall:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.id = str(payload.get("id", "tc_fake"))
        self.type = "function"
        fn_args = payload.get("arguments", {})
        args_str = fn_args if isinstance(fn_args, str) else json.dumps(fn_args)
        self.function = SimpleNamespace(name=str(payload["name"]), arguments=args_str)
        self.extra_content = payload.get("extra_content")


class _FakeMessage:
    def __init__(self, turn: dict[str, Any]) -> None:
        self.role = "assistant"
        self.content = turn.get("content", "")
        raw_tcs = turn.get("tool_calls") or []
        self.tool_calls = [_FakeToolCall(tc) for tc in raw_tcs]

    def model_dump(self, exclude_unset: bool = True) -> dict[str, Any]:
        del exclude_unset
        dumped: dict[str, Any] = {"role": "assistant", "content": self.content or None}
        if self.tool_calls:
            dumped["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in self.tool_calls
            ]
        else:
            dumped["content"] = self.content or ""
        return dumped


class _FakeCompletions:
    def __init__(self, turns: list[dict[str, Any]]) -> None:
        self._turns = list(turns)
        self._idx = 0
        self.seen_tool_names: list[list[str]] = []

    async def create(self, **kwargs: Any) -> Any:
        tools_param = kwargs.get("tools") or []
        self.seen_tool_names.append(
            [str(t.get("function", {}).get("name", "")) for t in tools_param if isinstance(t, dict)]
        )
        if self._idx >= len(self._turns):
            turn: dict[str, Any] = {
                "content": "No remaining scripted turns.",
                "finish_reason": "stop",
                "prompt_tokens": 10,
                "completion_tokens": 5,
            }
        else:
            turn = self._turns[self._idx]
            self._idx += 1

        msg = _FakeMessage(turn)
        choice = SimpleNamespace(
            message=msg,
            finish_reason=turn.get("finish_reason", "stop"),
        )
        p_tok = int(turn.get("prompt_tokens", 25))
        c_tok = int(turn.get("completion_tokens", 15))
        usage = SimpleNamespace(
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=p_tok + c_tok,
        )
        return SimpleNamespace(choices=[choice], usage=usage)


class CassetteAsyncOpenAI:
    """Deterministic OpenAI-compatible client replaying scripted JSON cassette turns."""

    def __init__(self, turns: list[dict[str, Any]]) -> None:
        self._completions = _FakeCompletions(turns)
        self.chat = SimpleNamespace(completions=self._completions)


def _normalize_url(url: str) -> str:
    return url.rstrip("/")


def _is_valid_url_syntax(url: str) -> bool:
    parsed = urllib.parse.urlsplit(url)
    return bool(parsed.scheme in ("http", "https") and parsed.netloc)


@dataclass
class _SeamState:
    fake_client: Optional[CassetteAsyncOpenAI]
    bundle: Optional[PageBundle]


_ACTIVE_SEAM: contextvars.ContextVar[Optional[_SeamState]] = contextvars.ContextVar(
    "prospectiq_eval_seam", default=None
)
_PATCH_REF_COUNT = 0
_ACTIVE_PATCHES: list[Any] = []


def _router_get_gemini_client() -> Any:
    state = _ACTIVE_SEAM.get()
    if state is not None and state.fake_client is not None:
        return state.fake_client
    return _ORIGINAL_GET_GEMINI_CLIENT()


async def _router_validate_url_async(
    url: str, allow_dns_resolution: bool = True
) -> tuple[bool, Optional[str]]:
    state = _ACTIVE_SEAM.get()
    if state is None or state.bundle is None:
        return await _ORIGINAL_VALIDATE_URL_ASYNC(url, allow_dns_resolution=allow_dns_resolution)
    is_safe, reason = validate_url(url, allow_dns_resolution=False)
    if not is_safe:
        return False, reason
    norm = _normalize_url(url)
    if any(_normalize_url(u) == norm for u in state.bundle.unresolvable_urls):
        return False, "Simulated DNS resolution failure for fixture URL"
    return True, "ok"


async def _router_extract_page(url: str) -> Optional[ExtractedPage]:
    state = _ACTIVE_SEAM.get()
    if state is None or state.bundle is None:
        return await _ORIGINAL_EXTRACT_PAGE(url)
    if not _is_valid_url_syntax(url):
        return None
    is_safe, _ = validate_url(url, allow_dns_resolution=False)
    if not is_safe:
        return None
    norm = _normalize_url(url)
    if any(_normalize_url(u) == norm for u in state.bundle.failing_urls):
        return None
    if any(_normalize_url(u) == norm for u in state.bundle.unresolvable_urls):
        return None
    for page_url, page_data in state.bundle.pages.items():
        if _normalize_url(page_url) == norm:
            return ExtractedPage(
                url=page_url,
                title=page_data.title,
                content=page_data.content,
                chunks=list(page_data.chunks),
                internal_links=list(page_data.internal_links),
            )
    return None


async def _router_search_company(query: str, max_results: int = 5) -> list[SearchResult]:
    state = _ACTIVE_SEAM.get()
    if state is None or state.bundle is None:
        return await _ORIGINAL_SEARCH_COMPANY(query, max_results=max_results)
    return [
        SearchResult(
            title=sr.title,
            url=sr.url,
            snippet=sr.snippet,
            source=sr.source,
        )
        for sr in state.bundle.search_results[:max_results]
    ]


_ORIGINAL_GET_GEMINI_CLIENT = llm_client_mod.get_gemini_client
_ORIGINAL_VALIDATE_URL_ASYNC = security_mod.validate_url_async
_ORIGINAL_EXTRACT_PAGE = extractor_mod.extract_page
_ORIGINAL_SEARCH_COMPANY = search_mod.search_company


@asynccontextmanager
async def offline_eval_seams(
    case: GoldenCase,
    *,
    use_fake_llm: bool = True,
    use_fixtures: bool = True,
) -> AsyncIterator[Optional[CassetteAsyncOpenAI]]:
    """
    Wire task-isolated ContextVar offline/fixture seams for golden evaluations:
    - Real call_llm(), evidence verification, SSRF syntax checks, and AgentRunner loop execute.
    - Concurrent asyncio tasks stay strictly isolated via ContextVar lookup.
    """
    global _PATCH_REF_COUNT

    fake_client: Optional[CassetteAsyncOpenAI] = None
    if use_fake_llm:
        turns = load_cassette(case.suite, case.id)
        fake_client = CassetteAsyncOpenAI(turns)

    bundle = load_page_bundle(case.fixture_id) if use_fixtures else None

    if _PATCH_REF_COUNT == 0:
        _ACTIVE_PATCHES.extend(
            [
                patch("app.llm.client.get_gemini_client", side_effect=_router_get_gemini_client),
                patch(
                    "app.research.service.validate_url_async",
                    side_effect=_router_validate_url_async,
                ),
                patch("app.research.service.extract_page", side_effect=_router_extract_page),
                patch("app.research.service.search_company", side_effect=_router_search_company),
                patch("app.agent.tools.definitions.extract_page", side_effect=_router_extract_page),
                patch(
                    "app.agent.tools.definitions.search_company",
                    side_effect=_router_search_company,
                ),
            ]
        )
        for p in _ACTIVE_PATCHES:
            p.start()
    _PATCH_REF_COUNT += 1

    tok = _ACTIVE_SEAM.set(_SeamState(fake_client=fake_client, bundle=bundle))
    try:
        yield fake_client
    finally:
        _ACTIVE_SEAM.reset(tok)
        _PATCH_REF_COUNT -= 1
        if _PATCH_REF_COUNT == 0:
            for p in reversed(_ACTIVE_PATCHES):
                p.stop()
            _ACTIVE_PATCHES.clear()


@asynccontextmanager
async def ephemeral_eval_db() -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    """Provision an isolated in-memory SQLite database per eval case."""
    engine = create_db_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)
    try:
        yield factory
    finally:
        await engine.dispose()

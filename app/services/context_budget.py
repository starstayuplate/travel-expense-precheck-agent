"""为模型决策构造确定性、有上限的上下文视图。"""

from collections.abc import Callable, Iterable
import json
import math
import re
from typing import TypeVar

from app.models.agent_decision import (
    ContextBudgetPolicy,
    ContextBudgetReport,
    DECISION_SYSTEM_CONSTRAINTS,
    DecisionContext,
)
from app.models.agent_loop import AgentLoopState
from app.models.rag_tool import Citation, RagToolResult
from app.models.context_summary import TaskContextSummary
from app.models.tool_observation import ToolObservation


TokenCounter = Callable[[str], int]
DEFAULT_CONTEXT_BUDGET_POLICY = ContextBudgetPolicy()
_TOKEN_PIECE = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff]|[A-Za-z0-9_]+|[^\s]"
)
_T = TypeVar("_T")


class ContextBudgetExceeded(RuntimeError):
    """系统约束与原始任务本身已经放不进输入预算。"""


def estimate_tokens(text: str) -> int:
    """无外部Tokenizer时使用的确定性近似计数。

    中文字符和标点各按一个Token估算；连续ASCII按每四个字符
    一个Token向上取整。供应商的真实Tokenizer仍可能不同，
    因此策略中另留安全余量。
    """

    total = 0
    for piece in _TOKEN_PIECE.findall(text):
        if piece.isascii() and (
            piece.replace("_", "a").isalnum()
        ):
            total += math.ceil(len(piece) / 4)
        else:
            total += 1
    return total


def _jsonable(value: object) -> object:
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        return model_dump(mode="json")
    return value


def _decision_input_payload(
    *,
    trusted_task: str,
    working_context: Iterable[str],
    retained_citations: Iterable[Citation],
    observations: Iterable[object],
    metadata_ready: bool,
    successful_tool_names: Iterable[str],
    structured_summary: TaskContextSummary | None,
) -> dict[str, object]:
    return {
        "trusted_task": trusted_task,
        "unfinished_items": list(working_context),
        "retained_citations": [
            _jsonable(item)
            for item in retained_citations
        ],
        "structured_summary": _jsonable(structured_summary),
        "untrusted_observations": [
            _jsonable(item)
            for item in observations
        ],
        "control_state": {
            "metadata_ready": metadata_ready,
            "successful_tool_names": list(successful_tool_names),
        },
    }


def serialize_decision_input(context: DecisionContext) -> str:
    """使用与预算测量完全相同的格式生成模型输入。"""

    payload = _decision_input_payload(
        trusted_task=context.trusted_task,
        working_context=context.working_context,
        retained_citations=context.retained_citations,
        observations=context.untrusted_observations,
        metadata_ready=context.metadata_ready,
        successful_tool_names=context.successful_tool_names,
        structured_summary=context.structured_summary,
    )
    return json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def count_decision_context_tokens(
    context: DecisionContext,
    token_counter: TokenCounter = estimate_tokens,
) -> int:
    instructions = "\n".join(context.system_constraints)
    return token_counter(instructions) + token_counter(
        serialize_decision_input(context)
    )


def _metadata_is_ready(
    observations: Iterable[ToolObservation],
) -> bool:
    return any(
        observation.action.tool_name
        == "list_document_metadata"
        and observation.result is not None
        for observation in observations
    )


def _successful_tool_names(
    observations: Iterable[ToolObservation],
) -> tuple[str, ...]:
    """提取不会随正文裁剪而丢失的成功工具控制状态。"""

    return tuple(
        dict.fromkeys(
            observation.action.tool_name
            for observation in observations
            if (
                observation.result is not None
                and observation.error is None
            )
        )
    )


def _collect_citations(state: AgentLoopState) -> tuple[Citation, ...]:
    """收集显式引用和观察中的引用，并按证据标识去重。"""

    collected = list(state.citations)
    for observation in state.observations:
        if isinstance(observation.result, RagToolResult):
            collected.extend(observation.result.citations)

    unique: list[Citation] = []
    seen: set[tuple[str | None, str]] = set()
    for citation in collected:
        key = (citation.document_id, citation.chunk_id)
        if key in seen:
            continue
        seen.add(key)
        unique.append(citation)
    return tuple(unique)


def _context_from_parts(
    *,
    state: AgentLoopState,
    working_context: Iterable[str],
    citations: Iterable[Citation],
    observations: Iterable[ToolObservation],
    metadata_ready: bool,
    successful_tool_names: tuple[str, ...],
    structured_summary: TaskContextSummary | None,
    report: ContextBudgetReport | None = None,
) -> DecisionContext:
    return DecisionContext(
        system_constraints=DECISION_SYSTEM_CONSTRAINTS,
        trusted_task=state.resolved_task or state.task,
        working_context=tuple(working_context),
        retained_citations=tuple(citations),
        structured_summary=structured_summary,
        untrusted_observations=tuple(observations),
        metadata_ready=metadata_ready,
        successful_tool_names=successful_tool_names,
        budget_report=report,
    )


def _try_add_recent_first(
    *,
    source: tuple[_T, ...],
    selected: dict[int, _T],
    fits: Callable[[dict[int, _T]], bool],
    skip_indexes: set[int] | None = None,
) -> None:
    skipped = skip_indexes or set()
    for index in range(len(source) - 1, -1, -1):
        if index in skipped:
            continue
        candidate = {**selected, index: source[index]}
        if fits(candidate):
            selected[index] = source[index]


def _ordered(selected: dict[int, _T]) -> tuple[_T, ...]:
    return tuple(selected[index] for index in sorted(selected))


def build_budgeted_decision_context(
    state: AgentLoopState,
    *,
    policy: ContextBudgetPolicy = DEFAULT_CONTEXT_BUDGET_POLICY,
    token_counter: TokenCounter = estimate_tokens,
) -> DecisionContext:
    """构造不超过预算的视图，不修改或删除原始循环状态。"""

    all_working = tuple(state.context)
    all_citations = _collect_citations(state)
    all_observations = tuple(state.observations)
    metadata_ready = (
        state.allowed_document_ids is not None
        or _metadata_is_ready(all_observations)
    )
    successful_tool_names = _successful_tool_names(
        all_observations
    )

    selected_working: dict[int, str] = {}
    selected_citations: dict[int, Citation] = {}
    selected_observations: dict[int, ToolObservation] = {}

    def current_context(
        *,
        working: dict[int, str] | None = None,
        citations: dict[int, Citation] | None = None,
        observations: dict[int, ToolObservation] | None = None,
    ) -> DecisionContext:
        return _context_from_parts(
            state=state,
            working_context=_ordered(
                selected_working
                if working is None
                else working
            ),
            citations=_ordered(
                selected_citations
                if citations is None
                else citations
            ),
            observations=_ordered(
                selected_observations
                if observations is None
                else observations
            ),
            metadata_ready=metadata_ready,
            successful_tool_names=successful_tool_names,
            structured_summary=state.context_summary,
        )

    required = current_context()
    required_tokens = count_decision_context_tokens(
        required,
        token_counter,
    )
    if required_tokens > policy.input_token_limit:
        raise ContextBudgetExceeded(
            "系统约束与原始任务超过模型输入Token预算"
        )

    def working_fits(candidate: dict[int, str]) -> bool:
        return count_decision_context_tokens(
            current_context(working=candidate),
            token_counter,
        ) <= policy.input_token_limit

    def citations_fit(
        candidate: dict[int, Citation],
    ) -> bool:
        return count_decision_context_tokens(
            current_context(citations=candidate),
            token_counter,
        ) <= policy.input_token_limit

    def observations_fit(
        candidate: dict[int, ToolObservation],
    ) -> bool:
        return count_decision_context_tokens(
            current_context(observations=candidate),
            token_counter,
        ) <= policy.input_token_limit

    # 未完成事项和引用同属高优先级：先各尝试保留最新一项，
    # 再分别从新到旧填充，最后才允许低优先级观察占空间。
    latest_working: set[int] = set()
    if all_working:
        latest_index = len(all_working) - 1
        latest_working.add(latest_index)
        if working_fits({latest_index: all_working[latest_index]}):
            selected_working[latest_index] = all_working[latest_index]

    latest_citation: set[int] = set()
    if all_citations:
        latest_index = len(all_citations) - 1
        latest_citation.add(latest_index)
        candidate = {
            latest_index: all_citations[latest_index]
        }
        if citations_fit(candidate):
            selected_citations.update(candidate)

    _try_add_recent_first(
        source=all_working,
        selected=selected_working,
        fits=working_fits,
        skip_indexes=latest_working,
    )
    _try_add_recent_first(
        source=all_citations,
        selected=selected_citations,
        fits=citations_fit,
        skip_indexes=latest_citation,
    )
    _try_add_recent_first(
        source=all_observations,
        selected=selected_observations,
        fits=observations_fit,
    )

    bounded = current_context()
    used_tokens = count_decision_context_tokens(
        bounded,
        token_counter,
    )
    report = ContextBudgetReport(
        max_context_tokens=policy.max_context_tokens,
        input_token_limit=policy.input_token_limit,
        used_input_tokens=used_tokens,
        reserved_output_tokens=policy.reserved_output_tokens,
        reserved_tool_schema_tokens=(
            policy.reserved_tool_schema_tokens
        ),
        safety_margin_tokens=policy.safety_margin_tokens,
        kept_unfinished_items=len(selected_working),
        omitted_unfinished_items=(
            len(all_working) - len(selected_working)
        ),
        kept_citations=len(selected_citations),
        omitted_citations=(
            len(all_citations) - len(selected_citations)
        ),
        kept_observations=len(selected_observations),
        omitted_observations=(
            len(all_observations) - len(selected_observations)
        ),
    )
    return bounded.model_copy(
        update={"budget_report": report}
    )

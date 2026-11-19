"""结构化摘要保留关键字段但不提升资料权限。"""

from pydantic import ValidationError
import pytest

from app.models.agent_loop import AgentLoopState, RemainingBudget
from app.models.context_summary import TaskContextSummary
from app.models.rag_tool import Citation, RagToolResult
from app.models.tool_action import ToolAction
from app.models.tool_observation import ToolObservation
from app.services.context_summary import (
    ContextCompactionPolicy,
    compact_loop_state,
)


def _rag_observation(label: str) -> ToolObservation:
    return ToolObservation(
        action=ToolAction(
            tool_name="rag_ask",
            arguments={"question": label},
        ),
        attempts=1,
        result=RagToolResult(
            status="answered",
            answer=f"答案正文-{label}",
            citations=[
                Citation(
                    evidence_rank=1,
                    document_id=f"doc-{label}",
                    source_filename=f"{label}.md",
                    page_number=None,
                    chunk_id=f"chunk-{label}",
                    snippet=f"证据正文-{label}",
                )
            ],
            detail=None,
        ),
        error=None,
    )


def _state() -> AgentLoopState:
    return AgentLoopState(
        task="核查制度",
        context=["未完成A", "未完成B", "未完成C"],
        pending_action=None,
        observations=[
            _rag_observation("old"),
            _rag_observation("recent"),
        ],
        citations=[],
        business_finding=None,
        stop_reason=None,
        decision_rounds=2,
        tool_attempts=2,
        remaining_budget=RemainingBudget(
            decision_rounds=6,
            tool_attempts=3,
            time_seconds=100,
        ),
        awaiting_user_input=False,
        task_constraints=("只允许只读调查",),
        pending_user_fields=("出差城市",),
    )


def test_compaction_preserves_fixed_key_facts_without_body_text() -> None:
    compacted = compact_loop_state(
        _state(),
        policy=ContextCompactionPolicy(
            keep_recent_context_items=1,
            keep_recent_observations=1,
        ),
    )

    assert compacted.context == ["未完成C"]
    assert len(compacted.observations) == 1
    summary = compacted.context_summary
    assert summary is not None
    assert summary.task_constraints == ("只允许只读调查",)
    assert summary.unfinished_items == ("未完成A", "未完成B")
    assert summary.pending_user_fields == ("出差城市",)
    assert summary.completed_tools == ("rag_ask",)
    assert summary.compacted_context_items == 2
    assert summary.compacted_observations == 1
    assert summary.evidence_references[0].document_id == "doc-old"
    dumped = summary.model_dump_json()
    assert "证据正文-old" not in dumped
    assert "答案正文-old" not in dumped


def test_repeated_compaction_accumulates_counts_without_reexpanding() -> None:
    policy = ContextCompactionPolicy(
        keep_recent_context_items=1,
        keep_recent_observations=1,
    )
    first = compact_loop_state(_state(), policy=policy)
    payload = first.model_dump()
    payload["context"] = [*first.context, "未完成D"]
    payload["observations"] = [
        *first.observations,
        _rag_observation("new"),
    ]
    second = compact_loop_state(
        AgentLoopState.model_validate(payload),
        policy=policy,
    )

    assert second.context == ["未完成D"]
    assert second.context_summary is not None
    assert second.context_summary.compacted_context_items == 3
    assert second.context_summary.compacted_observations == 2
    assert [
        reference.chunk_id
        for reference in second.context_summary.evidence_references
    ] == ["chunk-old", "chunk-recent"]


def test_summary_rejects_unknown_dynamic_field() -> None:
    with pytest.raises(ValidationError):
        TaskContextSummary.model_validate(
            {"schema_version": "1.0", "api_key": "secret"}
        )

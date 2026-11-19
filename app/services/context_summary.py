"""把较旧工作材料压成固定字段，而不是自由文本提示词。"""

from pydantic import BaseModel, ConfigDict, Field

from app.models.agent_loop import AgentLoopState
from app.models.context_summary import (
    EvidenceReference,
    TaskContextSummary,
)
from app.models.rag_tool import RagToolResult
from app.models.tool_observation import ToolObservation
from app.services.agent_loop_transition import validate_state_transition


class ContextCompactionPolicy(BaseModel):
    """控制原文保留量和摘要字段上限。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    keep_recent_context_items: int = Field(default=2, ge=0)
    keep_recent_observations: int = Field(default=2, ge=0)
    max_summary_unfinished_items: int = Field(default=8, ge=1)
    max_summary_evidence_refs: int = Field(default=16, ge=1)
    max_item_characters: int = Field(default=200, ge=20)


DEFAULT_COMPACTION_POLICY = ContextCompactionPolicy()


def _stable_unique(values: list[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(values))


def _bounded_items(
    values: list[str],
    *,
    limit: int,
    max_characters: int,
) -> tuple[str, ...]:
    normalized = [value[:max_characters] for value in values if value]
    return _stable_unique(normalized)[-limit:]


def _evidence_from_observations(
    observations: list[ToolObservation],
) -> list[EvidenceReference]:
    references: list[EvidenceReference] = []
    for observation in observations:
        if not isinstance(observation.result, RagToolResult):
            continue
        for citation in observation.result.citations:
            references.append(
                EvidenceReference(
                    document_id=citation.document_id,
                    chunk_id=citation.chunk_id,
                )
            )
    return references


def _unique_evidence(
    references: list[EvidenceReference],
    limit: int,
) -> tuple[EvidenceReference, ...]:
    selected: dict[tuple[str | None, str], EvidenceReference] = {}
    for reference in references:
        selected[(reference.document_id, reference.chunk_id)] = reference
    return tuple(selected.values())[-limit:]


def _completed_tools(
    observations: list[ToolObservation],
) -> list[str]:
    return [
        observation.action.tool_name
        for observation in observations
        if observation.result is not None
        and observation.action.tool_name
        in {
            "list_documents",
            "list_document_metadata",
            "rag_ask",
        }
    ]


def compact_loop_state(
    state: AgentLoopState,
    *,
    policy: ContextCompactionPolicy = DEFAULT_COMPACTION_POLICY,
) -> AgentLoopState:
    """裁掉较旧原文并把必要事实合并到固定字段摘要。"""

    context_cut = max(
        0,
        len(state.context) - policy.keep_recent_context_items,
    )
    observation_cut = max(
        0,
        len(state.observations) - policy.keep_recent_observations,
    )
    old_context = state.context[:context_cut]
    old_observations = state.observations[:observation_cut]
    previous = state.context_summary

    should_create_summary = any(
        (
            previous is not None,
            bool(old_context),
            bool(old_observations),
            bool(state.task_constraints),
            bool(state.pending_user_fields),
            state.business_finding is not None,
        )
    )
    if not should_create_summary:
        return state

    previous_unfinished = list(
        previous.unfinished_items if previous else ()
    )
    previous_evidence = list(
        previous.evidence_references if previous else ()
    )
    previous_tools = list(previous.completed_tools if previous else ())

    summary = TaskContextSummary(
        task_constraints=_stable_unique(
            [
                *(previous.task_constraints if previous else ()),
                *state.task_constraints,
            ]
        ),
        unfinished_items=_bounded_items(
            [*previous_unfinished, *old_context],
            limit=policy.max_summary_unfinished_items,
            max_characters=policy.max_item_characters,
        ),
        business_finding=(
            state.business_finding
            or (previous.business_finding if previous else None)
        ),
        evidence_references=_unique_evidence(
            [
                *previous_evidence,
                *_evidence_from_observations(old_observations),
            ],
            policy.max_summary_evidence_refs,
        ),
        pending_user_fields=state.pending_user_fields,
        completed_tools=_stable_unique(
            [*previous_tools, *_completed_tools(old_observations)]
        ),
        compacted_context_items=(
            (previous.compacted_context_items if previous else 0)
            + len(old_context)
        ),
        compacted_observations=(
            (previous.compacted_observations if previous else 0)
            + len(old_observations)
        ),
    )

    payload = state.model_dump()
    payload["context"] = state.context[context_cut:]
    payload["observations"] = state.observations[observation_cut:]
    payload["context_summary"] = summary
    compacted = AgentLoopState.model_validate(payload)
    validate_state_transition(state, compacted)
    return compacted

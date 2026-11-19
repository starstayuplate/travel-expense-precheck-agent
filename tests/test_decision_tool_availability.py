from app.models.agent_decision import DecisionContext
from app.models.tool_action import ToolAction
from app.models.tool_observation import ToolObservation
from app.services.openai_decision_provider import (
    _available_function_tools,
)


def context_with_successes(*tool_names: str) -> DecisionContext:
    observations = tuple(
        ToolObservation(
            action=ToolAction(tool_name=name, arguments={}),
            attempts=1,
            result=[],
            error=None,
        )
        for name in tool_names
    )
    return DecisionContext(
        trusted_task="核查制度",
        working_context=(),
        untrusted_observations=observations,
    )


def names(context: DecisionContext) -> list[str]:
    return [
        str(tool["name"])
        for tool in _available_function_tools(context)
    ]


def test_first_decision_only_exposes_required_metadata() -> None:
    assert names(context_with_successes()) == [
        "list_document_metadata"
    ]


def test_successful_metadata_is_not_offered_again() -> None:
    assert names(context_with_successes("list_document_metadata")) == [
        "list_documents",
        "rag_ask",
    ]


def test_each_successful_list_action_is_offered_at_most_once() -> None:
    assert names(
        context_with_successes(
            "list_document_metadata",
            "list_documents",
        )
    ) == ["rag_ask"]


def test_pruned_successful_list_action_is_still_not_offered() -> None:
    context = DecisionContext(
        trusted_task="核查制度",
        working_context=(),
        untrusted_observations=(),
        metadata_ready=True,
        successful_tool_names=(
            "list_document_metadata",
            "list_documents",
        ),
    )

    assert names(context) == ["rag_ask"]

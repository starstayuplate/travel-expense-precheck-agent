from pydantic import ValidationError

from app.models.rag_api import RagAskArguments
from app.models.tool_action import ToolAction


ALLOWED_READ_ONLY_TOOLS = frozenset(
    {
        "rag_ask",
        "list_documents",
        "list_document_metadata",
    }
)


def guard_tool_action(
    action: ToolAction,
) -> tuple[bool, str | None]:
    if action.tool_name not in ALLOWED_READ_ONLY_TOOLS:
        return False, "permission_denied"

    if action.tool_name == "rag_ask":
        try:
            RagAskArguments.model_validate(
                action.arguments
            )
        except ValidationError:
            return False, "invalid_arguments"

    else:
        if action.arguments:
            return False, "invalid_arguments"

    return True, None
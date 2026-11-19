"""把 Web 请求、RAG 工具和受控循环连接起来。"""

from datetime import date

from pydantic import ValidationError

from app.clients.rag_client import RagClient
from app.models.agent_loop import AgentLoopState, RemainingBudget
from app.models.rag_api import RagAskArguments
from app.models.stability import StabilityPolicy
from app.models.task_api import AgentTaskRequest
from app.models.tool_action import ToolAction
from app.models.tool_execution import (
    DocumentListExecution,
    DocumentMetadataListExecution,
    RagAskExecution,
)
from app.services.citation_metadata import (
    select_active_document_ids,
)
from app.tools.rag_tools import (
    run_list_document_metadata_tool,
    run_list_documents_tool,
    run_rag_ask_with_retry,
)


def build_initial_loop_state(
    request: AgentTaskRequest,
    policy: StabilityPolicy,
) -> AgentLoopState:
    """把已通过 Web Schema 的请求转换为循环初始状态。"""

    return AgentLoopState(
        task=request.question,
        context=[],
        pending_action=None,
        observations=[],
        citations=[],
        business_finding=None,
        stop_reason=None,
        decision_rounds=0,
        tool_attempts=0,
        remaining_budget=RemainingBudget(
            decision_rounds=policy.max_decision_rounds,
            tool_attempts=policy.max_tool_attempts,
            time_seconds=policy.total_timeout_seconds,
        ),
        awaiting_user_input=False,
    )


class RagToolRunner:
    """把守卫通过的动作分发给真实 RAG 只读工具。"""

    def __init__(
        self,
        *,
        client: RagClient,
        policy: StabilityPolicy,
        session_id: str,
        as_of: date | None = None,
        initial_allowed_document_ids: tuple[str, ...] | None = None,
    ) -> None:
        self._client = client
        self._policy = policy
        self._session_id = session_id
        self._as_of = as_of or date.today()
        self._allowed_document_ids: set[str] | None = (
            set(initial_allowed_document_ids)
            if initial_allowed_document_ids is not None
            else None
        )

    async def __call__(
        self,
        action: ToolAction,
        remaining_tool_attempts: int,
    ) -> (
        RagAskExecution
        | DocumentListExecution
        | DocumentMetadataListExecution
    ):
        if action.tool_name == "list_documents":
            return await run_list_documents_tool(
                self._client
            )

        if action.tool_name == "list_document_metadata":
            execution = await run_list_document_metadata_tool(
                self._client
            )
            if execution.result is not None:
                self._allowed_document_ids = (
                    select_active_document_ids(
                        execution.result,
                        self._as_of,
                    )
                )
            return execution

        if action.tool_name != "rag_ask":
            raise ValueError(
                f"没有工具执行器：{action.tool_name}"
            )

        if self._allowed_document_ids is None:
            return RagAskExecution(
                attempts=0,
                result=None,
                error="invalid_arguments",
            )

        try:
            arguments = RagAskArguments.model_validate(
                action.arguments
            )
        except ValidationError:
            return RagAskExecution(
                attempts=0,
                result=None,
                error="invalid_arguments",
            )

        return await run_rag_ask_with_retry(
            client=self._client,
            session_id=self._session_id,
            question=arguments.question,
            remaining_tool_attempts=remaining_tool_attempts,
            policy=self._policy,
            allowed_document_ids=self._allowed_document_ids,
        )

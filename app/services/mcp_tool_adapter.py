"""复用现有 RAG 工具契约的最小 MCP 适配层。"""

from datetime import date

from pydantic import ValidationError

from app.clients.rag_client import RagClient
from app.models.rag_api import RagAskArguments
from app.models.stability import StabilityPolicy
from app.models.tool_execution import (
    DocumentListExecution,
    DocumentMetadataListExecution,
    RagAskExecution,
)
from app.services.citation_metadata import select_active_document_ids
from app.tools.rag_tools import (
    run_list_document_metadata_tool,
    run_list_documents_tool,
    run_rag_ask_with_retry,
)


class McpRagToolAdapter:
    """把MCP调用转交给既有只读工具，不复制HTTP和错误映射逻辑。"""

    def __init__(
        self,
        *,
        client: RagClient,
        policy: StabilityPolicy,
        as_of: date | None = None,
    ) -> None:
        self._client = client
        self._policy = policy
        self._as_of = as_of or date.today()

    async def list_documents(self) -> DocumentListExecution:
        return await run_list_documents_tool(self._client)

    async def list_document_metadata(
        self,
    ) -> DocumentMetadataListExecution:
        return await run_list_document_metadata_tool(self._client)

    async def rag_ask(
        self,
        *,
        session_id: str,
        question: str,
    ) -> RagAskExecution:
        """服务端校验active范围后问答，不信任模型提供文档范围。"""

        try:
            arguments = RagAskArguments(
                session_id=session_id,
                question=question,
            )
        except ValidationError:
            return RagAskExecution(
                attempts=0,
                result=None,
                error="invalid_arguments",
            )

        metadata = await self.list_document_metadata()
        if metadata.result is None:
            return RagAskExecution(
                attempts=metadata.attempts,
                result=None,
                error=metadata.error,
            )

        allowed_document_ids = select_active_document_ids(
            metadata.result,
            self._as_of,
        )
        return await run_rag_ask_with_retry(
            client=self._client,
            session_id=arguments.session_id,
            question=arguments.question,
            remaining_tool_attempts=(
                self._policy.max_tool_attempts
            ),
            policy=self._policy,
            allowed_document_ids=allowed_document_ids,
        )

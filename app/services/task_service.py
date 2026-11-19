"""Web API 与具体 Agent 控制器之间的可替换服务边界。"""

from collections.abc import Mapping
from functools import lru_cache
import json
from os import environ
from pathlib import Path

import httpx

from app.clients.rag_client import RagClient
from app.models.agent_decision import DecisionContext
from app.models.agent_loop import AgentLoopState
from app.models.decision_config import (
    DecisionConfigurationError,
    DecisionModelSettings,
    load_decision_model_settings,
)
from app.models.live_config import (
    LiveConfigurationError,
    LiveRagSettings,
    load_live_rag_settings,
)
from app.models.stability import StabilityPolicy
from app.models.task_api import AgentTaskRequest, AgentTaskResponse
from app.models.tool_action import ToolAction
from app.services.agent_loop_controller import run_controlled_loop
from app.services.agent_loop_nodes import DecisionProvider
from app.services.agent_loop_runtime import (
    RagToolRunner,
    build_initial_loop_state,
)
from app.services.openai_decision_provider import (
    DecisionProviderError,
    OpenAIDecisionProvider,
)
from app.services.task_result_mapper import (
    build_loop_task_response,
)
from app.services.clarification import (
    InMemoryAgentSessionRegistry,
    clarification_question_for_fields,
    clarification_question_for,
    missing_travel_fields,
)
from app.services.agent_recovery import resume_awaiting_state
from app.services.checkpoint_store import (
    CheckpointStore,
    JsonCheckpointStore,
)


SUPPORTED_DEMO_QUESTION = "晚餐报销需要什么材料？"
DEMO_WARNING = "受控Mock演示，不代表真实RAG查询结果。"


class LiveModeUnavailable(RuntimeError):
    """请求了live模式，但真实RAG连接尚未配置。"""


class AgentTaskService:
    async def run_task(
        self,
        request: AgentTaskRequest,
    ) -> AgentTaskResponse:
        raise RuntimeError("Agent任务服务尚未配置")


def _demo_rag(request: httpx.Request) -> httpx.Response:
    """受控RAG HTTP替身：已知问题有证据，未知问题明确拒答。"""

    if (
        request.method == "GET"
        and request.url.path == "/documents/metadata"
    ):
        return httpx.Response(
            200,
            json=[
                {
                    "document_id": "doc-011-demo",
                    "source_filename": "DOC-011_加班餐费补贴规定.md",
                    "stored_filename": "doc-011-demo.md",
                    "content_hash": "a" * 64,
                    "size_bytes": 256,
                    "policy_id": "DOC-011",
                    "version": "1.0",
                    "status": "active",
                    "effective_date": "2025-01-01",
                    "metadata_source": "frontmatter",
                }
            ],
        )

    if request.method != "POST" or request.url.path != "/chat":
        return httpx.Response(
            404,
            json={"detail": "demo route not found"},
        )

    payload = json.loads(request.content)
    if payload["question"] == SUPPORTED_DEMO_QUESTION:
        return httpx.Response(
            200,
            json={
                "status": "answered",
                "answer": "申请时需提供加班审批记录和合规发票。",
                "citations": [
                    {
                        "evidence_rank": 1,
                        "document_id": "doc-011-demo",
                        "source_filename": "DOC-011_加班餐费补贴规定.md",
                        "page_number": None,
                        "chunk_id": "material-policy-011-materials",
                        "snippet": "申请人应提供加班审批记录和合规发票。",
                    }
                ],
                "detail": None,
            },
        )

    return httpx.Response(
        200,
        json={
            "status": "refused",
            "answer": None,
            "citations": [],
            "detail": "受控演示没有该问题的预设证据。",
        },
    )


def _demo_decision_provider(
    request: AgentTaskRequest,
) -> DecisionProvider:
    """确定性Demo也走两轮控制器，用于离线验证真实路由。"""

    def decide(context: DecisionContext) -> ToolAction:
        if not context.metadata_ready:
            return ToolAction(
                tool_name="list_document_metadata",
                arguments={},
            )

        return ToolAction(
            tool_name="rag_ask",
            arguments={
                "session_id": request.session_id,
                "question": context.trusted_task,
            },
        )

    return decide


async def _run_loop_task(
    *,
    request: AgentTaskRequest,
    http_client: httpx.AsyncClient,
    policy: StabilityPolicy,
    decide: DecisionProvider,
    warnings: list[str] | None = None,
    missing_user_fields: list[str] | None = None,
    clarification_question: str | None = None,
    initial_state: AgentLoopState | None = None,
) -> AgentTaskResponse:
    state = initial_state or build_initial_loop_state(request, policy)
    final_state = await run_controlled_loop(
        state,
        decide,
        RagToolRunner(
            client=RagClient(http_client),
            policy=policy,
            session_id=request.session_id,
            initial_allowed_document_ids=(
                state.allowed_document_ids
            ),
        ),
        missing_user_fields=missing_user_fields,
    )
    return build_loop_task_response(
        request=request,
        state=final_state,
        base_warnings=warnings,
        clarification_question=clarification_question,
    )


async def _build_clarification_response(
    request: AgentTaskRequest,
    clarification_question: str,
    *,
    missing_user_fields: list[str] | None = None,
    initial_state: AgentLoopState | None = None,
) -> tuple[AgentTaskResponse, AgentLoopState]:
    """在任何模型或工具调用前提交等待用户状态。"""

    def unexpected_decision(context: object) -> ToolAction:
        raise AssertionError("等待追问时不应调用模型")

    async def unexpected_tool(
        action: ToolAction,
        remaining_attempts: int,
    ) -> object:
        raise AssertionError("等待追问时不应调用工具")

    state = initial_state or build_initial_loop_state(
        request,
        StabilityPolicy(),
    )
    final_state = await run_controlled_loop(
        state,
        unexpected_decision,
        unexpected_tool,  # type: ignore[arg-type]
        missing_user_fields=(
            missing_user_fields or ["指代对象"]
        ),
    )
    response = build_loop_task_response(
        request=request,
        state=final_state,
        clarification_question=clarification_question,
    )
    return response, final_state


class DemoAgentTaskService(AgentTaskService):
    async def run_task(
        self,
        request: AgentTaskRequest,
        initial_state: AgentLoopState | None = None,
    ) -> AgentTaskResponse:
        if request.mode != "demo":
            raise LiveModeUnavailable("真实RAG地址尚未配置")

        transport = httpx.MockTransport(_demo_rag)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://demo-rag.test",
        ) as http_client:
            return await _run_loop_task(
                request=request,
                http_client=http_client,
                policy=StabilityPolicy(),
                decide=_demo_decision_provider(request),
                warnings=[DEMO_WARNING],
                initial_state=initial_state,
            )


class LiveAgentTaskService(AgentTaskService):
    """使用真实模型决策器和真实RAG执行受控循环。"""

    def __init__(
        self,
        settings: LiveRagSettings,
        transport: httpx.AsyncBaseTransport | None = None,
        decide: DecisionProvider | None = None,
        decision_settings: DecisionModelSettings | None = None,
        stability_policy: StabilityPolicy | None = None,
    ) -> None:
        self._settings = settings
        self._transport = transport
        self._decide = decide
        self._decision_settings = decision_settings
        self._stability_policy = stability_policy

    async def run_task(
        self,
        request: AgentTaskRequest,
        initial_state: AgentLoopState | None = None,
    ) -> AgentTaskResponse:
        if request.mode != "live":
            raise ValueError(
                "LiveAgentTaskService只处理live模式"
            )

        if not self._settings.configured:
            raise LiveModeUnavailable(
                "真实RAG地址尚未配置"
            )

        policy = self._stability_policy or StabilityPolicy(
            rag_timeout_seconds=self._settings.timeout_seconds
        )

        async with httpx.AsyncClient(
            base_url=str(
                self._settings.base_url
            ),
            timeout=self._settings.timeout_seconds,
            transport=self._transport,
        ) as http_client:
            try:
                if self._decide is not None:
                    return await _run_loop_task(
                        request=request,
                        http_client=http_client,
                        policy=policy,
                        decide=self._decide,
                        initial_state=initial_state,
                    )

                decision_settings = self._decision_settings
                if (
                    decision_settings is None
                    or not decision_settings.configured
                ):
                    raise LiveModeUnavailable(
                        "模型决策配置缺失"
                    )

                api_key = decision_settings.api_key
                if api_key is None:
                    raise LiveModeUnavailable(
                        "模型决策配置缺失"
                    )

                # Demo模式无需导入模型SDK，也不承担其启动开销。
                from openai import AsyncOpenAI

                async with AsyncOpenAI(
                    api_key=api_key.get_secret_value(),
                    base_url=(
                        str(decision_settings.base_url)
                        if decision_settings.base_url is not None
                        else None
                    ),
                    timeout=decision_settings.timeout_seconds,
                    max_retries=0,
                ) as model_client:
                    decide = OpenAIDecisionProvider(
                        client=model_client,
                        model=decision_settings.model,
                        session_id=request.session_id,
                        reasoning_effort=(
                            decision_settings.reasoning_effort
                        ),
                    )
                    return await _run_loop_task(
                        request=request,
                        http_client=http_client,
                        policy=policy,
                        decide=decide,
                        initial_state=initial_state,
                    )
            except DecisionProviderError as error:
                raise LiveModeUnavailable(
                    "模型决策服务暂时不可用"
                ) from error


class RoutedAgentTaskService(AgentTaskService):
    """根据显式mode选择Demo或Live，不允许静默切换。"""

    def __init__(
        self,
        environment: Mapping[str, str] | None = None,
        live_transport: (
            httpx.AsyncBaseTransport | None
        ) = None,
        live_decide: DecisionProvider | None = None,
        session_registry: (
            InMemoryAgentSessionRegistry | None
        ) = None,
        checkpoint_store: CheckpointStore | None = None,
        stability_policy: StabilityPolicy | None = None,
    ) -> None:
        self._environment = environment
        self._live_transport = live_transport
        self._live_decide = live_decide
        self._session_registry = (
            session_registry
            or InMemoryAgentSessionRegistry()
        )
        self._checkpoint_store = checkpoint_store
        self._stability_policy = stability_policy

    async def run_task(
        self,
        request: AgentTaskRequest,
    ) -> AgentTaskResponse:
        initial_state: AgentLoopState | None = None
        if self._checkpoint_store is not None:
            checkpoint = self._checkpoint_store.load(
                mode=request.mode,
                session_id=request.session_id,
            )
            if checkpoint is not None:
                if checkpoint.state.awaiting_user_input:
                    initial_state = resume_awaiting_state(
                        checkpoint.state,
                        request.question,
                    )
                else:
                    initial_state = checkpoint.state

        has_prior_turn = (
            self._session_registry.has_prior_turn(
                mode=request.mode,
                session_id=request.session_id,
            )
        )
        missing_fields: tuple[str, ...] = ()
        if initial_state is not None:
            missing_fields = missing_travel_fields(
                initial_state.resolved_task or initial_state.task
            )
        elif not has_prior_turn:
            if clarification_question_for(
                request.question,
                has_prior_turn=False,
            ) is not None:
                missing_fields = ("指代对象",)
            else:
                missing_fields = missing_travel_fields(
                    request.question
                )
        if missing_fields:
            clarification_question = clarification_question_for_fields(
                missing_fields
            )
            response, waiting_state = await _build_clarification_response(
                request,
                clarification_question,
                missing_user_fields=list(missing_fields),
                initial_state=initial_state,
            )
            if self._checkpoint_store is not None:
                self._checkpoint_store.save(
                    mode=request.mode,
                    session_id=request.session_id,
                    state=waiting_state,
                )
            return response

        if request.mode == "demo":
            response = await DemoAgentTaskService().run_task(
                request,
                initial_state=initial_state,
            )
            self._finalize_task(request, response)
            return response

        try:
            settings = load_live_rag_settings(
                self._environment
            )
        except LiveConfigurationError as error:
            raise LiveModeUnavailable(
                "真实RAG配置非法"
            ) from error

        if not settings.configured:
            raise LiveModeUnavailable(
                "真实RAG地址尚未配置"
            )

        decision_settings: DecisionModelSettings | None = None
        if self._live_decide is None:
            try:
                decision_settings = (
                    load_decision_model_settings(
                        self._environment
                    )
                )
            except DecisionConfigurationError as error:
                raise LiveModeUnavailable(
                    "模型决策配置非法"
                ) from error

            if not decision_settings.configured:
                raise LiveModeUnavailable(
                    "模型决策配置缺失"
                )

        response = await LiveAgentTaskService(
            settings=settings,
            transport=self._live_transport,
            decide=self._live_decide,
            decision_settings=decision_settings,
            stability_policy=self._stability_policy,
        ).run_task(request, initial_state=initial_state)
        self._finalize_task(request, response)
        return response

    def _finalize_task(
        self,
        request: AgentTaskRequest,
        response: AgentTaskResponse,
    ) -> None:
        self._remember_completed_turn(request, response)
        if (
            self._checkpoint_store is not None
            and response.stop_reason != "awaiting_user_input"
        ):
            self._checkpoint_store.delete(
                mode=request.mode,
                session_id=request.session_id,
            )

    def _remember_completed_turn(
        self,
        request: AgentTaskRequest,
        response: AgentTaskResponse,
    ) -> None:
        if (
            response.stop_reason == "completed"
            and response.business_finding in {
                "answered",
                "insufficient_evidence",
                "conflict_needs_review",
            }
        ):
            self._session_registry.mark_prior_turn(
                mode=request.mode,
                session_id=request.session_id,
            )


@lru_cache(maxsize=1)
def get_task_service() -> AgentTaskService:
    """FastAPI依赖入口；测试可以替换它。"""

    ttl_seconds = int(
        environ.get("AGENT_CHECKPOINT_TTL_SECONDS", "86400")
    )
    checkpoint_dir = Path(
        environ.get(
            "AGENT_CHECKPOINT_DIR",
            str(
                Path(__file__).resolve().parents[2]
                / ".runtime"
                / "checkpoints"
            ),
        )
    )
    return RoutedAgentTaskService(
        checkpoint_store=JsonCheckpointStore(
            checkpoint_dir,
            ttl_seconds=ttl_seconds,
        )
    )

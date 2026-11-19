"""统一受控 Agent 循环的前三个节点。"""

from collections.abc import Awaitable, Callable
from inspect import isawaitable
from typing import Literal
from datetime import date

from app.models.agent_decision import (
    ContextBudgetPolicy,
    DecisionContext,
)
from app.models.agent_loop import AgentLoopState, BusinessFinding
from app.models.evaluation import StopReason
from app.models.tool_action import ToolAction
from app.models.tool_execution import (
    DocumentListExecution,
    DocumentMetadataListExecution,
    RagAskExecution,
)
from app.models.tool_observation import ToolObservation
from app.services.agent_loop_transition import validate_state_transition
from app.services.action_guard import guard_tool_action
from app.models.rag_tool import Citation
from app.services.context_budget import (
    DEFAULT_CONTEXT_BUDGET_POLICY,
    TokenCounter,
    build_budgeted_decision_context,
    estimate_tokens,
)
from app.services.citation_metadata import select_active_document_ids

DecisionProvider = Callable[
    [DecisionContext],
    ToolAction | Awaitable[ToolAction],
]
ToolExecution = (
    RagAskExecution
    | DocumentListExecution
    | DocumentMetadataListExecution
)
ToolRunner = Callable[
    [ToolAction, int],
    Awaitable[ToolExecution],
]
GuardError = Literal[
    "no_pending_action",
    "tool_budget_exhausted",
    "permission_denied",
    "invalid_arguments",
]


def prepare_context(
    state: AgentLoopState,
    *,
    context_policy: ContextBudgetPolicy = (
        DEFAULT_CONTEXT_BUDGET_POLICY
    ),
    token_counter: TokenCounter = estimate_tokens,
) -> DecisionContext:
    """整理决策材料，但不调用模型、不执行工具，也不修改状态。"""

    return build_budgeted_decision_context(
        state,
        policy=context_policy,
        token_counter=token_counter,
    )


def model_decide(
    state: AgentLoopState,
    decide: DecisionProvider,
    *,
    context_policy: ContextBudgetPolicy = (
        DEFAULT_CONTEXT_BUDGET_POLICY
    ),
    token_counter: TokenCounter = estimate_tokens,
) -> AgentLoopState:
    """取得一个候选动作，并准确记录一次模型决策。"""
    _validate_decision_state(state)

    action = decide(
        prepare_context(
            state,
            context_policy=context_policy,
            token_counter=token_counter,
        )
    )
    if isawaitable(action):
        raise TypeError(
            "异步决策器必须由统一控制器调用"
        )

    return _commit_decision(state, action)


async def model_decide_async(
    state: AgentLoopState,
    decide: DecisionProvider,
    *,
    context_policy: ContextBudgetPolicy = (
        DEFAULT_CONTEXT_BUDGET_POLICY
    ),
    token_counter: TokenCounter = estimate_tokens,
) -> AgentLoopState:
    """兼容同步测试决策器和生产异步模型决策器。"""

    _validate_decision_state(state)

    action = decide(
        prepare_context(
            state,
            context_policy=context_policy,
            token_counter=token_counter,
        )
    )
    if isawaitable(action):
        action = await action

    return _commit_decision(state, action)


def _validate_decision_state(state: AgentLoopState) -> None:
    if state.stop_reason is not None:
        raise ValueError("循环已经停止，不能再次决策")

    if state.pending_action is not None:
        raise ValueError("已有待执行动作，不能再次决策")

    if state.remaining_budget.decision_rounds == 0:
        raise ValueError("决策预算已耗尽")


def _commit_decision(
    state: AgentLoopState,
    action: ToolAction,
) -> AgentLoopState:
    """只提交已经取得的候选动作，不负责调用模型。"""

    payload = state.model_dump()
    payload["pending_action"] = action
    payload["decision_rounds"] = state.decision_rounds + 1
    payload["remaining_budget"]["decision_rounds"] = state.remaining_budget.decision_rounds - 1

    current = AgentLoopState.model_validate(payload)
    validate_state_transition(state, current)
    return current


def guard_action(
    state: AgentLoopState,
) -> tuple[bool, GuardError | None]:
    """在工具执行前检查待执行动作与剩余工具预算。"""
    if state.pending_action is None:
        return False, "no_pending_action"

    if state.remaining_budget.tool_attempts == 0:
        return False, "tool_budget_exhausted"

    return guard_tool_action(state.pending_action)


async def execute_tool(
    state: AgentLoopState,
    run_tool: ToolRunner,
) -> ToolObservation:
    if state.stop_reason is not None:
        raise ValueError("循环已经停止，不能执行工具")
    action = state.pending_action

    if action is None:
        raise ValueError("没有待执行动作")

    allowed, guard_error = guard_action(state)

    if not allowed:
        if guard_error == "tool_budget_exhausted":
            raise ValueError("工具预算已耗尽")

        if guard_error in {
            "invalid_arguments",
            "permission_denied",
        }:
            return ToolObservation(
                action=action,
                attempts=0,
                result=None,
                error=guard_error,
            )

        raise ValueError(f"工具动作不可执行：{guard_error}")

    execution = await run_tool(
        action,
        state.remaining_budget.tool_attempts,
    )

    return ToolObservation(
        action=action,
        attempts=execution.attempts,
        result=execution.result,
        error=execution.error,
    )


def record_observation(
    state: AgentLoopState,
    observation: ToolObservation,
) -> AgentLoopState:
    """把一次工具观察提交到循环状态。"""

    if state.pending_action is None:
        raise ValueError("没有待记录的执行动作")

    if observation.action != state.pending_action:
        raise ValueError("观察对应的动作与待执行动作不一致")

    if (
        observation.attempts
        > state.remaining_budget.tool_attempts
    ):
        raise ValueError("实际尝试次数超过剩余工具预算")

    payload = state.model_dump()

    payload["observations"] = [
        *state.observations,
        observation,
    ]
    payload["pending_action"] = None
    payload["tool_attempts"]= state.tool_attempts + observation.attempts
    payload["remaining_budget"]["tool_attempts"] = state.remaining_budget.tool_attempts - observation.attempts

    if (
        observation.action.tool_name == "list_document_metadata"
        and isinstance(observation.result, list)
    ):
        payload["allowed_document_ids"] = sorted(
            select_active_document_ids(
                observation.result,  # type: ignore[arg-type]
                date.today(),
            )
        )

    current = AgentLoopState.model_validate(payload)
    validate_state_transition(state, current)
    return current


def evaluate_stop(
    state: AgentLoopState,
    *,
    task_complete: bool,
    missing_user_fields: list[str] | None = None,
) -> StopReason | None:
    """判断循环是否应该停止，但不修改状态。"""

    if state.stop_reason is not None:
        raise ValueError("循环已经停止，不能再次判断")

    if state.pending_action is not None:
        raise ValueError("仍有待执行动作，不能判断停止原因")

    if missing_user_fields:
        return "awaiting_user_input"

    if task_complete:
        return "completed"

    budget = state.remaining_budget

    if budget.time_seconds == 0:
        return "timeout"

    if budget.decision_rounds == 0:
        return "decision_limit"

    if budget.tool_attempts == 0:
        return "step_limit"

    return None


def finish(
    state: AgentLoopState,
    *,
    business_finding: BusinessFinding,
    stop_reason: StopReason,
    citations: list[Citation] | None = None,
) -> AgentLoopState:
    """提交一个非等待用户的终止状态。"""

    if state.stop_reason is not None:
        raise ValueError("循环已经停止，不能再次结束")

    if state.pending_action is not None:
        raise ValueError("仍有待执行动作，不能结束循环")

    if stop_reason == "awaiting_user_input":
        raise ValueError(
            "等待用户必须使用await_user节点"
        )

    payload = state.model_dump()
    payload["business_finding"] = business_finding
    payload["stop_reason"] = stop_reason
    payload["awaiting_user_input"] = False

    if state.context_summary is not None:
        payload["context_summary"]["business_finding"] = (
            business_finding
        )

    if citations is not None:
        payload["citations"] = citations

    current = AgentLoopState.model_validate(payload)
    validate_state_transition(state, current)
    return current


def await_user(state: AgentLoopState) -> AgentLoopState:
    """提交等待用户补充资料的终止状态。"""

    if state.stop_reason is not None:
        raise ValueError("循环已经停止，不能重复等待")

    if state.pending_action is not None:
        raise ValueError(
            "仍有待执行动作，不能等待用户"
        )

    payload = state.model_dump()
    payload["business_finding"] = "unresolved"
    payload["stop_reason"] = "awaiting_user_input"
    payload["awaiting_user_input"] = True

    if state.context_summary is not None:
        payload["context_summary"]["business_finding"] = "unresolved"

    current = AgentLoopState.model_validate(payload)
    validate_state_transition(state, current)
    return current

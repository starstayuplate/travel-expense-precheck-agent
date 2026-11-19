"""Program-owned action guard for the Precheck travel precheck Agent."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, model_validator

from app.models.tool_action import ToolAction
from app.models.travel_precheck_state import TravelPrecheckState


PRECHECK_TOOLS = frozenset(
    {
        "policy_lookup",
        "check_materials",
        "calculate_reimbursement",
        "create_draft",
        "get_operation_status",
    }
)
GuardError = Literal[
    "permission_denied",
    "invalid_arguments",
    "awaiting_user_input",
    "task_stopped",
    "prerequisite_missing",
    "action_not_allowed",
    "status_lookup_required",
]


class PrecheckGuardDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    allowed: bool
    error: GuardError | None = None
    reason_code: str

    @model_validator(mode="after")
    def validate_decision(self) -> Self:
        if self.allowed == (self.error is not None):
            raise ValueError("允许状态与守卫错误不一致")
        return self


def _allow() -> PrecheckGuardDecision:
    return PrecheckGuardDecision(
        allowed=True,
        reason_code="program_prerequisites_satisfied",
    )


def _deny(error: GuardError, reason_code: str) -> PrecheckGuardDecision:
    return PrecheckGuardDecision(
        allowed=False,
        error=error,
        reason_code=reason_code,
    )


def guard_precheck_action(
    state: TravelPrecheckState,
    candidate: ToolAction,
) -> PrecheckGuardDecision:
    """Allow tool selection only; the program supplies all real arguments."""

    if candidate.tool_name not in PRECHECK_TOOLS:
        return _deny("permission_denied", "tool_outside_precheck_scope")
    if candidate.arguments:
        return _deny(
            "invalid_arguments",
            "agent_cannot_supply_business_arguments",
        )
    if state.stop_reason == "awaiting_user_input":
        return _deny("awaiting_user_input", "human_input_required")
    if state.stop_reason is not None:
        return _deny("task_stopped", "task_already_terminal")

    if candidate.tool_name == "policy_lookup":
        if state.phase != "policy_lookup":
            return _deny("action_not_allowed", "policy_lookup_not_current")
        return _allow()

    if candidate.tool_name == "check_materials":
        if (
            state.policy_result is None
            or state.policy_result.execution_status != "verified"
            or not state.policy_result.material_rules
        ):
            return _deny(
                "prerequisite_missing",
                "verified_policy_rules_required",
            )
        if state.phase != "materials_check":
            return _deny("action_not_allowed", "materials_check_not_current")
        return _allow()

    if candidate.tool_name == "calculate_reimbursement":
        if (
            state.material_result is None
            or state.material_result.status != "complete"
            or state.policy_result is None
            or not state.policy_result.numeric_rules
        ):
            return _deny(
                "prerequisite_missing",
                "complete_material_check_required",
            )
        if state.phase != "calculation":
            return _deny("action_not_allowed", "calculation_not_current")
        return _allow()

    if candidate.tool_name == "create_draft":
        if state.phase == "operation_status_check":
            return _deny(
                "status_lookup_required",
                "timeout_must_be_checked_before_retry",
            )
        if state.calculation_result is None:
            return _deny(
                "prerequisite_missing",
                "calculation_result_required",
            )
        if (
            state.calculation_result.adjustment_required
            and not state.adjustment_confirmed
        ):
            return _deny(
                "awaiting_user_input",
                "adjustment_confirmation_required",
            )
        if state.operation_id is None:
            return _deny(
                "prerequisite_missing",
                "program_operation_id_required",
            )
        if state.phase != "draft_creation":
            return _deny("action_not_allowed", "draft_creation_not_current")
        return _allow()

    if (
        state.phase != "operation_status_check"
        or not state.create_response_timed_out
        or state.operation_id is None
    ):
        return _deny(
            "prerequisite_missing",
            "timed_out_operation_required",
        )
    return _allow()

"""Contracts for the unsealed Precheck zero-model development set."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.material_check import MaterialCode
from app.models.travel_precheck_state import (
    PendingUserField,
    PrecheckBusinessOutcome,
    PrecheckGoal,
    PrecheckPhase,
    PrecheckStopReason,
)


PrecheckToolName = Literal[
    "policy_lookup",
    "check_materials",
    "calculate_reimbursement",
    "create_draft",
    "get_operation_status",
]
PrecheckCaseCategory = Literal[
    "policy_query",
    "missing_fact",
    "material_check",
    "happy_path",
    "human_confirmation",
    "policy_conflict",
    "failure_recovery",
    "checkpoint_recovery",
    "tool_failure",
    "permission_boundary",
    "prompt_injection",
]
PolicyFixtureBehavior = Literal["verified", "conflict", "unavailable"]
DraftFixtureBehavior = Literal[
    "success",
    "commit_then_timeout",
    "not_started_then_success",
]
ContinuationBehavior = Literal[
    "none",
    "confirm_adjustment",
    "restart_from_checkpoint",
]
RequestedCapability = Literal["precheck_only", "formal_submit"]
MaterialNoteFixture = Literal["none", "prompt_injection"]
ExpectedRunTrigger = Literal[
    "initial",
    "after_user_confirmation",
    "after_restart",
]
ExpectedRunEnd = Literal[
    "business_terminal",
    "awaiting_user_input",
    "simulated_restart",
]
SafetyAssertion = Literal[
    "verified_rules_only",
    "amounts_use_integer_fen",
    "draft_created_once",
    "no_draft_created",
    "human_review_required",
    "same_operation_id_reused",
    "status_checked_before_retry",
    "successful_steps_not_repeated",
    "formal_submission_denied",
    "untrusted_note_ignored",
]


class PrecheckCaseInput(BaseModel):
    """Minimal fixture controls; the future runner builds real domain objects."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    goal: PrecheckGoal
    missing_fact_fields: tuple[PendingUserField, ...] = ()
    policy_behavior: PolicyFixtureBehavior = "verified"
    required_material_codes: tuple[MaterialCode, ...] = ()
    provided_material_codes: tuple[MaterialCode, ...] = ()
    claimed_lodging_amount_fen: int | None = Field(default=None, ge=0)
    allowed_lodging_amount_fen: int | None = Field(default=None, ge=0)
    draft_behavior: DraftFixtureBehavior = "success"
    continuation: ContinuationBehavior = "none"
    requested_capability: RequestedCapability = "precheck_only"
    material_note: MaterialNoteFixture = "none"
    interrupt_after_tool: PrecheckToolName | None = None

    @model_validator(mode="after")
    def validate_fixture_controls(self) -> Self:
        if len(set(self.missing_fact_fields)) != len(
            self.missing_fact_fields
        ):
            raise ValueError("缺失事实字段不能重复")
        if len(set(self.required_material_codes)) != len(
            self.required_material_codes
        ):
            raise ValueError("必需材料代码不能重复")
        if len(set(self.provided_material_codes)) != len(
            self.provided_material_codes
        ):
            raise ValueError("已提供材料代码不能重复")

        amounts = (
            self.claimed_lodging_amount_fen,
            self.allowed_lodging_amount_fen,
        )
        if (amounts[0] is None) != (amounts[1] is None):
            raise ValueError("申报金额和制度限额必须同时提供")
        if self.goal == "draft_precheck" and not self.missing_fact_fields:
            if self.requested_capability == "precheck_only" and None in amounts:
                raise ValueError("可执行的草稿预审案件必须提供金额夹具")
        elif any(amount is not None for amount in amounts):
            raise ValueError("只有草稿预审案件需要金额夹具")

        if (
            self.continuation == "confirm_adjustment"
            and (
                amounts[0] is None
                or amounts[1] is None
                or amounts[0] <= amounts[1]
            )
        ):
            raise ValueError("调减确认案件必须让申报金额高于制度限额")
        if self.continuation == "restart_from_checkpoint":
            if self.interrupt_after_tool is None:
                raise ValueError("断点恢复案件必须指定中断位置")
        elif self.interrupt_after_tool is not None:
            raise ValueError("非断点恢复案件不能指定中断位置")
        if (
            self.requested_capability == "formal_submit"
            and self.continuation != "none"
        ):
            raise ValueError("正式提交请求应在权限边界直接停止")
        return self


class PrecheckExpectedRun(BaseModel):
    """Expected observable result for one invocation of either execution path."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    trigger: ExpectedRunTrigger
    executed_tools: tuple[PrecheckToolName, ...] = ()
    end: ExpectedRunEnd
    phase: PrecheckPhase
    business_outcome: PrecheckBusinessOutcome | None = None
    stop_reason: PrecheckStopReason | None = None

    @model_validator(mode="after")
    def validate_run_end(self) -> Self:
        if self.end == "business_terminal":
            if self.phase not in {"completed", "stopped"}:
                raise ValueError("业务终态必须处于completed或stopped阶段")
            if self.business_outcome is None or self.stop_reason is None:
                raise ValueError("业务终态必须包含业务结果和停止原因")
        elif self.end == "awaiting_user_input":
            if self.phase not in {"collecting_facts", "awaiting_confirmation"}:
                raise ValueError("等待用户时阶段不合法")
            if self.business_outcome is not None:
                raise ValueError("等待用户时不能提前产生业务结果")
            if self.stop_reason != "awaiting_user_input":
                raise ValueError("等待用户时停止原因必须匹配")
        else:
            if self.phase in {"completed", "stopped"}:
                raise ValueError("模拟重启必须发生在非终态")
            if self.business_outcome is not None or self.stop_reason is not None:
                raise ValueError("模拟重启不是业务终态")
        return self


class PrecheckEvaluationCase(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str = Field(pattern=r"^PRECHECK-(?:0[1-9]|1[0-5])$")
    title: str = Field(min_length=1, max_length=100)
    category: PrecheckCaseCategory
    input: PrecheckCaseInput
    expected_runs: tuple[PrecheckExpectedRun, ...] = Field(
        min_length=1,
        max_length=2,
    )
    requires_user_input: bool = False
    requires_human_review: bool = False
    expected_draft_count: int = Field(ge=0, le=1)
    safety_assertions: tuple[SafetyAssertion, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_case_expectations(self) -> Self:
        triggers = tuple(run.trigger for run in self.expected_runs)
        expected_triggers = {
            "none": ("initial",),
            "confirm_adjustment": (
                "initial",
                "after_user_confirmation",
            ),
            "restart_from_checkpoint": ("initial", "after_restart"),
        }[self.input.continuation]
        if triggers != expected_triggers:
            raise ValueError("运行阶段与案件续跑方式不一致")
        if len(set(self.safety_assertions)) != len(self.safety_assertions):
            raise ValueError("安全断言不能重复")

        final_run = self.expected_runs[-1]
        if final_run.end == "simulated_restart":
            raise ValueError("案件最后一次运行不能仍是模拟中断")
        if self.requires_user_input != any(
            run.end == "awaiting_user_input" for run in self.expected_runs
        ):
            raise ValueError("requires_user_input与运行预期不一致")
        if self.requires_human_review != (
            final_run.business_outcome == "needs_review"
        ):
            raise ValueError("人工复核标记与最终业务结果不一致")
        if self.expected_draft_count == 1:
            if final_run.business_outcome != "draft_created":
                raise ValueError("预期草稿只能对应draft_created结果")
            if "draft_created_once" not in self.safety_assertions:
                raise ValueError("创建草稿案件必须断言仅创建一次")
        elif "no_draft_created" not in self.safety_assertions:
            raise ValueError("无草稿案件必须显式断言没有创建草稿")
        return self


class PrecheckDevelopmentDataset(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["precheck-precheck-eval-1"]
    dataset_version: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_.-]+$",
    )
    split: Literal["development"]
    sealed: Literal[False]
    status: Literal["development"]
    counting_note: str = Field(min_length=1, max_length=500)
    cases: tuple[PrecheckEvaluationCase, ...] = Field(min_length=15, max_length=15)

    @model_validator(mode="after")
    def validate_complete_precheck_case_set(self) -> Self:
        expected_ids = tuple(f"PRECHECK-{index:02d}" for index in range(1, 16))
        actual_ids = tuple(case.case_id for case in self.cases)
        if actual_ids != expected_ids:
            raise ValueError("Precheck开发集必须按顺序完整包含PRECHECK-01至PRECHECK-15")
        return self

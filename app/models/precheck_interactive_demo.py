"""HTTP contracts for the interactive PRECHECK RAG-versus-Agent demo."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.agentic_precheck_state import (
    ResolvedWorkItemFact,
    WorkItemAdjustmentStatus,
    WorkItemCalculationStatus,
    WorkItemDisposition,
    WorkItemMaterialStatus,
    WorkItemPolicyStatus,
    WorkItemRiskFlag,
)
from app.models.precheck_rag_agent_demo import (
    PrecheckDemoDecision,
    PrecheckRagSingleQuestionResult,
)
from app.models.reimbursement_calculation import ExpenseCategory


PRECHECK_INTERACTIVE_DEMO_SCHEMA_VERSION = "precheck-interactive-demo-1"
PrecheckInteractivePhase = Literal[
    "awaiting_facts",
    "awaiting_adjustment",
    "completed",
]


class PrecheckInteractiveFactPromptItem(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    work_item_id: str
    field: Literal[
        "designated_hotel_proof",
        "organizer_provided_meals",
    ]
    prompt: str = Field(min_length=1)
    input_kind: Literal["boolean", "integer"]
    minimum: int | None = None
    maximum: int | None = None


class PrecheckInteractiveFactPrompt(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    request_id: str
    items: tuple[PrecheckInteractiveFactPromptItem, ...] = Field(
        min_length=1
    )


class PrecheckInteractiveAdjustmentPrompt(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    request_id: str
    work_item_id: str
    claimed_amount_fen: int = Field(ge=0)
    confirmable_amount_fen: int = Field(ge=0)
    adjustment_amount_fen: int = Field(gt=0)
    prompt: str = Field(min_length=1)


class PrecheckInteractiveWorkItem(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    work_item_id: str
    expense_category: ExpenseCategory
    policy_status: WorkItemPolicyStatus
    material_status: WorkItemMaterialStatus
    calculation_status: WorkItemCalculationStatus
    adjustment_status: WorkItemAdjustmentStatus
    disposition: WorkItemDisposition
    risk_flags: tuple[WorkItemRiskFlag, ...] = ()
    resolved_facts: tuple[ResolvedWorkItemFact, ...] = ()
    calculated_confirmable_amount_fen: int = Field(ge=0)
    calculated_adjustment_amount_fen: int = Field(ge=0)
    draft_contribution_amount_fen: int = Field(ge=0)


class PrecheckInteractiveDemoSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["precheck-interactive-demo-1"] = (
        PRECHECK_INTERACTIVE_DEMO_SCHEMA_VERSION
    )
    session_id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    fixture_id: Literal["PRECHECK-AGENT-01"] = "PRECHECK-AGENT-01"
    data_classification: Literal[
        "fully_synthetic_development_fixture"
    ] = "fully_synthetic_development_fixture"
    phase: PrecheckInteractivePhase
    state_version: int = Field(ge=1)
    rag: PrecheckRagSingleQuestionResult
    decisions: tuple[PrecheckDemoDecision, ...] = ()
    work_items: tuple[PrecheckInteractiveWorkItem, ...] = Field(
        min_length=1
    )
    interactions_completed: int = Field(ge=0, le=2)
    pending_fact_request: PrecheckInteractiveFactPrompt | None = None
    pending_adjustment_confirmation: (
        PrecheckInteractiveAdjustmentPrompt | None
    ) = None
    draft_id: str | None = None
    included_work_item_ids: tuple[str, ...] = ()
    deferred_work_item_ids: tuple[str, ...] = ()
    total_confirmable_amount_fen: int = Field(ge=0)
    total_adjustment_amount_fen: int = Field(ge=0)
    formal_submission_performed: Literal[False] = False
    payment_performed: Literal[False] = False

    @model_validator(mode="after")
    def validate_phase_shape(self) -> Self:
        if self.phase == "awaiting_facts":
            if (
                self.pending_fact_request is None
                or self.pending_adjustment_confirmation is not None
                or self.draft_id is not None
            ):
                raise ValueError("等待事实阶段的响应结构不一致")
        elif self.phase == "awaiting_adjustment":
            if (
                self.pending_fact_request is not None
                or self.pending_adjustment_confirmation is None
                or self.draft_id is not None
            ):
                raise ValueError("等待调减确认阶段的响应结构不一致")
        elif (
            self.pending_fact_request is not None
            or self.pending_adjustment_confirmation is not None
            or self.draft_id is None
        ):
            raise ValueError("完成阶段必须且只能包含最终模拟草稿")

        sequences = tuple(item.sequence for item in self.decisions)
        if sequences != tuple(range(1, len(self.decisions) + 1)):
            raise ValueError("交互演示的决策序号必须连续")
        return self


class PrecheckInteractiveFactAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    request_id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    designated_hotel_proof: bool = Field(strict=True)
    organizer_provided_meals: int = Field(
        ge=0,
        le=366,
        strict=True,
    )


class PrecheckInteractiveAdjustmentAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    request_id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    accepted: bool = Field(strict=True)

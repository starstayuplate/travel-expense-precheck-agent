"""Typed user responses for resuming a paused source-backed Agent."""

from __future__ import annotations

from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.source_backed_precheck_input import (
    ExpenseInputCategory,
    LocalTransportExpenseInput,
    LodgingExpenseInput,
    MealExpenseInput,
    TransportExpenseInput,
    TravelMaterialInput,
)


WorkItemExpenseReplacement = Annotated[
    TransportExpenseInput
    | LodgingExpenseInput
    | MealExpenseInput
    | LocalTransportExpenseInput,
    Field(discriminator="category"),
]


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SourceBackedWorkItemInputUpdate(_FrozenModel):
    work_item_id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    category: ExpenseInputCategory
    replacement_expense: WorkItemExpenseReplacement
    replacement_materials: tuple[TravelMaterialInput, ...] = ()

    @model_validator(mode="after")
    def validate_scope(self) -> Self:
        if self.replacement_expense.work_item_id != self.work_item_id:
            raise ValueError("替换费用数据必须属于目标工作项")
        if self.replacement_expense.category != self.category:
            raise ValueError("替换费用数据类别与目标工作项不一致")
        if any(
            item.work_item_id != self.work_item_id
            for item in self.replacement_materials
        ):
            raise ValueError("补交材料必须属于目标工作项")
        material_ids = [item.material_id for item in self.replacement_materials]
        if len(set(material_ids)) != len(material_ids):
            raise ValueError("补交材料ID不能重复")
        return self


class SourceBackedAdjustmentDecision(_FrozenModel):
    work_item_id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    calculation_id: str = Field(pattern=r"^source-calculation-[0-9a-f]{20}$")
    proposed_adjustment_fen: int = Field(gt=0)
    accepted: bool


class SourceBackedUserResponse(_FrozenModel):
    request_id: str = Field(pattern=r"^source-user-[0-9a-f]{20}$")
    input_updates: tuple[SourceBackedWorkItemInputUpdate, ...] = ()
    adjustment_decisions: tuple[SourceBackedAdjustmentDecision, ...] = ()

    @model_validator(mode="after")
    def validate_unique_targets(self) -> Self:
        update_ids = [item.work_item_id for item in self.input_updates]
        decision_ids = [item.work_item_id for item in self.adjustment_decisions]
        if len(set(update_ids)) != len(update_ids):
            raise ValueError("同一工作项不能重复提交输入更新")
        if len(set(decision_ids)) != len(decision_ids):
            raise ValueError("同一工作项不能重复提交核减决定")
        if set(update_ids).intersection(decision_ids):
            raise ValueError("同一回答不能同时修改并确认同一工作项")
        if not self.input_updates and not self.adjustment_decisions:
            raise ValueError("用户回答不能为空")
        return self

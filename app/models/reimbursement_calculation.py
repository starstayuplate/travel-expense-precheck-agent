"""Precheck contracts for deterministic reimbursement calculations."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.rag_tool import Citation


ExpenseCategory = Literal[
    "transport",
    "lodging",
    "meals",
    "local_transport",
    "other",
]
LimitUnit = Literal["per_trip", "per_day", "per_night", "per_item"]


class VerifiedNumericRule(BaseModel):
    """One reviewed numeric rule selected for a claim category."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rule_id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_.-]+$",
    )
    verification_status: Literal["verified"] = "verified"
    category: ExpenseCategory
    limit_amount_fen: int = Field(ge=0, le=1_000_000_000_000)
    unit: LimitUnit
    currency: Literal["CNY"] = "CNY"
    citation: Citation


class ExpenseClaimLine(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    claim_id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_.-]+$",
    )
    category: ExpenseCategory
    claimed_amount_fen: int = Field(ge=0, le=1_000_000_000_000)
    quantity: int = Field(default=1, ge=1, le=366)


class ReimbursementCalculationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    material_check_id: str = Field(min_length=1, max_length=80)
    material_check_status: Literal["complete"] = "complete"
    verified_rules: tuple[VerifiedNumericRule, ...] = Field(min_length=1)
    claim_lines: tuple[ExpenseClaimLine, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_rule_selection(self) -> Self:
        rule_ids = [rule.rule_id for rule in self.verified_rules]
        if len(set(rule_ids)) != len(rule_ids):
            raise ValueError("数字规则ID不能重复")

        claim_ids = [line.claim_id for line in self.claim_lines]
        if len(set(claim_ids)) != len(claim_ids):
            raise ValueError("申报明细ID不能重复")

        rules_by_category: dict[str, list[VerifiedNumericRule]] = {}
        for rule in self.verified_rules:
            rules_by_category.setdefault(rule.category, []).append(rule)
        claim_categories = {line.category for line in self.claim_lines}
        if set(rules_by_category) != claim_categories:
            raise ValueError("每个申报费用类型必须且只能提供对应数字规则")
        if any(len(rules) != 1 for rules in rules_by_category.values()):
            raise ValueError("同一费用类型只能使用一条已核验数字规则")

        claims_by_category: dict[str, list[ExpenseClaimLine]] = {}
        for line in self.claim_lines:
            claims_by_category.setdefault(line.category, []).append(line)
            rule = rules_by_category[line.category][0]
            if rule.unit == "per_trip" and line.quantity != 1:
                raise ValueError("按次规则的quantity必须为1")
        for category, lines in claims_by_category.items():
            rule = rules_by_category[category][0]
            if rule.unit == "per_trip" and len(lines) != 1:
                raise ValueError("同一按次规则只能对应一条申报明细")
        return self


class ReimbursementLineResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    claim_id: str
    category: ExpenseCategory
    claimed_amount_fen: int = Field(ge=0)
    rule_id: str
    limit_amount_fen: int = Field(ge=0)
    unit: LimitUnit
    quantity: int = Field(ge=1)
    policy_cap_fen: int = Field(ge=0)
    confirmable_amount_fen: int = Field(ge=0)
    adjustment_amount_fen: int = Field(ge=0)
    currency: Literal["CNY"] = "CNY"
    citation: Citation

    @model_validator(mode="after")
    def validate_amounts(self) -> Self:
        if self.confirmable_amount_fen > self.claimed_amount_fen:
            raise ValueError("可确认金额不能超过申报金额")
        if self.confirmable_amount_fen > self.policy_cap_fen:
            raise ValueError("可确认金额不能超过制度上限")
        if (
            self.claimed_amount_fen - self.confirmable_amount_fen
            != self.adjustment_amount_fen
        ):
            raise ValueError("拟核减金额计算不一致")
        return self


class ReimbursementCalculationResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    calculation_id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    task_id: str
    material_check_id: str
    currency: Literal["CNY"] = "CNY"
    lines: tuple[ReimbursementLineResult, ...] = Field(min_length=1)
    total_claimed_amount_fen: int = Field(ge=0)
    total_confirmable_amount_fen: int = Field(ge=0)
    total_adjustment_amount_fen: int = Field(ge=0)
    adjustment_required: bool

    @model_validator(mode="after")
    def validate_totals(self) -> Self:
        claimed = sum(line.claimed_amount_fen for line in self.lines)
        confirmable = sum(
            line.confirmable_amount_fen for line in self.lines
        )
        adjustment = sum(
            line.adjustment_amount_fen for line in self.lines
        )
        if self.total_claimed_amount_fen != claimed:
            raise ValueError("申报总额与逐项金额不一致")
        if self.total_confirmable_amount_fen != confirmable:
            raise ValueError("可确认总额与逐项金额不一致")
        if self.total_adjustment_amount_fen != adjustment:
            raise ValueError("拟核减总额与逐项金额不一致")
        if self.adjustment_required != (adjustment > 0):
            raise ValueError("核减标记与拟核减金额不一致")
        return self


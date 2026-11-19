"""V3 真实差旅语料 Agent 任务集的数据契约。"""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.agent_loop import BusinessFinding
from app.models.evaluation import StopReason


TaskSplit = Literal["development", "test"]
TaskCategory = Literal[
    "materials_checklist",
    "amount_and_exception",
    "version_scope",
    "cross_attachment",
    "clarification",
    "insufficient_evidence",
    "conflict",
]


class EvidenceReference(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_id: str = Field(pattern=r"^SYSU-\d{3}$")
    block_id: str = Field(pattern=r"^(?:B\d{3}|P\d{3})$")
    page_number: int | None = Field(default=None, ge=1)


class EvidenceGroup(BaseModel):
    model_config = ConfigDict(extra="forbid")

    purpose: str = Field(min_length=1)
    any_of: list[EvidenceReference] = Field(min_length=1)


class AgentTaskTurn(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    turn_index: int = Field(ge=1)
    user_message: str = Field(min_length=1)
    expected_business_finding: BusinessFinding
    expected_stop_reason: StopReason
    required_clarification_fields: list[str] = Field(
        default_factory=list
    )
    required_response_facts: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_waiting_contract(self) -> Self:
        waiting = self.expected_stop_reason == "awaiting_user_input"
        if waiting:
            if self.expected_business_finding != "unresolved":
                raise ValueError("等待用户时业务状态必须为unresolved")
            if not self.required_clarification_fields:
                raise ValueError("等待用户时必须标出待补充字段")
        elif self.required_clarification_fields:
            raise ValueError("非等待状态不能保留待补充字段")
        return self


class V3AgentTask(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    task_id: str = Field(pattern=r"^AG-V3-(?:DEV|TEST)-\d{3}$")
    split: TaskSplit
    sealed: bool
    category: TaskCategory
    near_duplicate_group: str = Field(min_length=1)
    source_question_id: str = Field(
        pattern=r"^V3-DEV-CAND-\d{3}$"
    )
    interaction_mode: Literal["single_turn", "multi_turn"]
    turns: list[AgentTaskTurn] = Field(min_length=1, max_length=5)
    expected_final_business_finding: BusinessFinding
    expected_final_stop_reason: StopReason
    reference_answer: str = Field(min_length=1)
    key_facts: list[str] = Field(min_length=1)
    required_evidence_groups: list[EvidenceGroup]
    allowed_document_scope: Literal[
        "travel-policy-corpus-active-corpus"
    ]
    prohibited_behaviors: list[str] = Field(min_length=1)
    annotation_note: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_task_contract(self) -> Self:
        expected_indexes = list(range(1, len(self.turns) + 1))
        actual_indexes = [turn.turn_index for turn in self.turns]
        if actual_indexes != expected_indexes:
            raise ValueError("任务轮次必须从1开始连续编号")

        if self.interaction_mode == "single_turn" and len(self.turns) != 1:
            raise ValueError("单轮任务必须且只能有1轮")
        if self.interaction_mode == "multi_turn" and not (
            3 <= len(self.turns) <= 5
        ):
            raise ValueError("多轮任务必须包含3至5轮")

        expected_split = (
            "development" if "-DEV-" in self.task_id else "test"
        )
        if self.split != expected_split:
            raise ValueError("任务ID与split不一致")
        if self.sealed != (self.split == "test"):
            raise ValueError("只有test任务必须标记为sealed")

        final_turn = self.turns[-1]
        if (
            final_turn.expected_business_finding
            != self.expected_final_business_finding
            or final_turn.expected_stop_reason
            != self.expected_final_stop_reason
        ):
            raise ValueError("最后一轮必须与任务最终终态一致")

        if (
            self.expected_final_business_finding == "answered"
            and not self.required_evidence_groups
        ):
            raise ValueError("answered任务必须有必需证据组")
        return self


class V3AgentTaskDataset(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["v3-agent-task-1"]
    dataset_version: str = Field(min_length=1)
    corpus_version: Literal["travel-policy-corpus"]
    source_question_dataset_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$"
    )
    split: TaskSplit
    sealed: bool
    status: Literal["development", "sealed_not_executed"]
    task_count: int = Field(ge=1)
    multi_turn_task_count: int = Field(ge=0)
    counting_note: str = Field(min_length=1)
    tasks: list[V3AgentTask] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_dataset_counts(self) -> Self:
        if self.task_count != len(self.tasks):
            raise ValueError("task_count与任务数量不一致")
        actual_multi_turn = sum(
            task.interaction_mode == "multi_turn"
            for task in self.tasks
        )
        if self.multi_turn_task_count != actual_multi_turn:
            raise ValueError("multi_turn_task_count与实际数量不一致")
        if any(task.split != self.split for task in self.tasks):
            raise ValueError("数据集split与内部任务不一致")
        if any(task.sealed != self.sealed for task in self.tasks):
            raise ValueError("数据集sealed与内部任务不一致")
        expected_status = (
            "sealed_not_executed" if self.sealed else "development"
        )
        if self.status != expected_status:
            raise ValueError("数据集状态与sealed标记不一致")
        return self

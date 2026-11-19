"""Execute one guarded, work-item-scoped PRECHECK-AGENT-01 action."""

from dataclasses import dataclass
from typing import Literal, Protocol

from app.models.agentic_precheck_action import CandidateSelection
from app.models.agentic_precheck_runtime import (
    AgenticPrecheckCaseData,
    AgenticWorkItemCaseData,
)
from app.models.agentic_precheck_state import (
    AdjustmentConfirmationResponse,
    AgenticPrecheckState,
    PendingUserFactResponse,
    PrecheckWorkItemState,
)
from app.models.material_check import MaterialCheckRequest
from app.models.agentic_precheck_draft import (
    AgenticDraftCreateRequest,
    AgenticDraftReceipt,
)
from app.models.agentic_precheck_operation import (
    AgenticDraftOperationStatusRequest,
    AgenticDraftOperationStatusResult,
)
from app.models.policy_lookup import PolicyLookupRequest
from app.models.precheck_draft import ConfirmedTripFacts
from app.models.reimbursement_calculation import (
    ReimbursementCalculationRequest,
)
from app.services.agentic_precheck_guard import (
    CandidateGuardDecision,
    guard_agentic_precheck_selection,
)
from app.services.agentic_precheck_draft_builder import (
    begin_agentic_draft_creation,
    build_agentic_draft_request,
)
from app.services.agentic_precheck_draft_store import (
    AgenticDraftOperationConflict,
    AgenticDraftResponseTimeout,
)
from app.services.agentic_precheck_transitions import (
    defer_risky_work_item,
    record_adjustment_confirmation_response,
    record_agentic_draft_created,
    record_agentic_draft_failure,
    record_agentic_draft_timeout,
    record_agentic_operation_status,
    record_combined_user_fact_response,
    record_work_item_calculation_result,
    record_work_item_material_result,
    record_work_item_policy_result,
    request_risky_work_item_human_review,
    start_combined_user_fact_request,
)
from app.services.material_checker import check_materials
from app.services.policy_lookup_adapter import adapt_policy_lookup
from app.services.reimbursement_calculator import calculate_reimbursement


class AgenticRuntimeInputError(ValueError):
    """The host program did not provide valid scoped runtime data."""


class AgenticActionNotImplemented(RuntimeError):
    """A legal candidate belongs to a later implementation step."""


class AgenticDraftOperationPort(Protocol):
    def create_draft(
        self,
        request: AgenticDraftCreateRequest,
    ) -> AgenticDraftReceipt: ...

    def get_operation_status(
        self,
        request: AgenticDraftOperationStatusRequest,
    ) -> AgenticDraftOperationStatusResult: ...


class AgenticPrecheckCheckpointWriter(Protocol):
    def save(
        self,
        *,
        session_id: str,
        state: AgenticPrecheckState,
    ) -> object: ...


@dataclass(frozen=True)
class AgenticPrecheckStepResult:
    selection: CandidateSelection
    guard: CandidateGuardDecision
    previous_state_version: int
    state: AgenticPrecheckState
    action_applied: bool
    tool_executed: bool
    checkpoint_saved: bool = False


AgenticUserInputType = Literal[
    "combined_fact_response",
    "adjustment_confirmation",
]


@dataclass(frozen=True)
class AgenticPrecheckUserInputResult:
    input_type: AgenticUserInputType
    previous_state_version: int
    state: AgenticPrecheckState
    checkpoint_saved: bool


class AgenticPrecheckExecutionKernel:
    """Run one local tool while preserving every non-target work item."""

    def __init__(
        self,
        *,
        case_data: AgenticPrecheckCaseData,
        draft_port: AgenticDraftOperationPort | None = None,
        confirmed_trip_facts: ConfirmedTripFacts | None = None,
        checkpoint_store: AgenticPrecheckCheckpointWriter | None = None,
        session_id: str | None = None,
    ) -> None:
        if (checkpoint_store is None) != (session_id is None):
            raise ValueError(
                "Agent Checkpoint存储和session ID必须同时提供或同时省略"
            )
        self._case_data = case_data
        self._work_items = {
            item.work_item_id: item for item in case_data.work_items
        }
        self._draft_port = draft_port
        self._confirmed_trip_facts = confirmed_trip_facts
        self._checkpoint_store = checkpoint_store
        self._session_id = session_id

    def execute_one(
        self,
        state: AgenticPrecheckState,
        selection: CandidateSelection,
    ) -> AgenticPrecheckStepResult:
        self._require_matching_task(state)

        guard = guard_agentic_precheck_selection(state, selection)
        if not guard.allowed:
            return AgenticPrecheckStepResult(
                selection=selection,
                guard=guard,
                previous_state_version=state.state_version,
                state=state,
                action_applied=False,
                tool_executed=False,
                checkpoint_saved=False,
            )

        candidate = guard.candidate
        if candidate is None:
            raise RuntimeError("允许的候选选择缺少候选动作")
        if candidate.action_type not in {
            "lookup_policy",
            "check_materials",
            "calculate_reimbursement",
            "request_user_input",
            "defer_work_item",
            "request_human_review",
            "create_draft",
            "get_operation_status",
        }:
            raise AgenticActionNotImplemented(
                f"动作尚未接入执行内核: {candidate.action_type}"
            )

        tool_executed = False
        if candidate.action_type == "request_user_input":
            updated = start_combined_user_fact_request(
                state,
                candidate.target_work_item_ids,
            )
        elif candidate.action_type == "defer_work_item":
            updated = defer_risky_work_item(
                state,
                candidate.target_work_item_ids[0],
            )
        elif candidate.action_type == "request_human_review":
            updated = request_risky_work_item_human_review(
                state,
                candidate.target_work_item_ids[0],
            )
        elif candidate.action_type == "create_draft":
            updated = self._execute_draft_creation(state)
            tool_executed = True
        elif candidate.action_type == "get_operation_status":
            updated = self._execute_operation_status(state)
            tool_executed = True
        else:
            work_item_id = candidate.target_work_item_ids[0]
            state_item, case_item = self._resolve_scoped_item(
                state,
                work_item_id,
            )
            if candidate.action_type == "lookup_policy":
                updated = self._execute_policy_lookup(
                    state,
                    state_item,
                    case_item,
                )
            elif candidate.action_type == "check_materials":
                updated = self._execute_material_check(
                    state,
                    state_item,
                    case_item,
                )
            else:
                updated = self._execute_calculation(
                    state,
                    state_item,
                    case_item,
                )
            tool_executed = True

        checkpoint_saved = False
        if updated != state:
            checkpoint_saved = self._save(updated)
        return AgenticPrecheckStepResult(
            selection=selection,
            guard=guard,
            previous_state_version=state.state_version,
            state=updated,
            action_applied=True,
            tool_executed=tool_executed,
            checkpoint_saved=checkpoint_saved,
        )

    def apply_combined_user_fact_response(
        self,
        state: AgenticPrecheckState,
        response: PendingUserFactResponse,
    ) -> AgenticPrecheckUserInputResult:
        """Validate, apply, and persist one complete combined response."""

        self._require_matching_task(state)
        updated = record_combined_user_fact_response(state, response)
        return AgenticPrecheckUserInputResult(
            input_type="combined_fact_response",
            previous_state_version=state.state_version,
            state=updated,
            checkpoint_saved=self._save(updated),
        )

    def apply_adjustment_confirmation_response(
        self,
        state: AgenticPrecheckState,
        response: AdjustmentConfirmationResponse,
    ) -> AgenticPrecheckUserInputResult:
        """Validate, apply, and persist the exact pending adjustment reply."""

        self._require_matching_task(state)
        updated = record_adjustment_confirmation_response(state, response)
        return AgenticPrecheckUserInputResult(
            input_type="adjustment_confirmation",
            previous_state_version=state.state_version,
            state=updated,
            checkpoint_saved=self._save(updated),
        )

    def _require_matching_task(self, state: AgenticPrecheckState) -> None:
        if state.task_id != self._case_data.task_id:
            raise AgenticRuntimeInputError(
                "任务状态与运行数据不属于同一任务"
            )

    def _save(self, state: AgenticPrecheckState) -> bool:
        if self._checkpoint_store is None or self._session_id is None:
            return False
        self._checkpoint_store.save(
            session_id=self._session_id,
            state=state,
        )
        return True

    def _resolve_scoped_item(
        self,
        state: AgenticPrecheckState,
        work_item_id: str,
    ) -> tuple[PrecheckWorkItemState, AgenticWorkItemCaseData]:
        state_item = next(
            (
                item
                for item in state.work_items
                if item.work_item_id == work_item_id
            ),
            None,
        )
        case_item = self._work_items.get(work_item_id)
        if state_item is None or case_item is None:
            raise AgenticRuntimeInputError(
                "目标工作项缺少对应的状态或运行数据"
            )
        if state_item.expense_category != case_item.expense_category:
            raise AgenticRuntimeInputError(
                "目标工作项状态与运行数据的费用类别不一致"
            )
        return state_item, case_item

    def _execute_policy_lookup(
        self,
        state: AgenticPrecheckState,
        state_item: PrecheckWorkItemState,
        case_item: AgenticWorkItemCaseData,
    ) -> AgenticPrecheckState:
        request = PolicyLookupRequest(
            task_id=state.task_id,
            rag_result=case_item.rag_result,
            metadata_records=case_item.metadata_records,
            semantically_supported_citations=(
                case_item.semantically_supported_citations
            ),
            as_of=self._case_data.as_of,
            require_material_rules=True,
            required_expense_categories=(state_item.expense_category,),
        )
        result = adapt_policy_lookup(
            request,
            catalog=case_item.reviewed_catalog,
        )
        return record_work_item_policy_result(
            state,
            state_item.work_item_id,
            result,
        )

    def _execute_material_check(
        self,
        state: AgenticPrecheckState,
        state_item: PrecheckWorkItemState,
        case_item: AgenticWorkItemCaseData,
    ) -> AgenticPrecheckState:
        if state_item.policy_result is None:
            raise AgenticRuntimeInputError("工作项状态缺少制度查询结果")
        request = MaterialCheckRequest(
            task_id=state.task_id,
            verified_rules=state_item.policy_result.material_rules,
            provided_materials=case_item.provided_materials,
        )
        return record_work_item_material_result(
            state,
            state_item.work_item_id,
            check_materials(request),
        )

    def _execute_calculation(
        self,
        state: AgenticPrecheckState,
        state_item: PrecheckWorkItemState,
        case_item: AgenticWorkItemCaseData,
    ) -> AgenticPrecheckState:
        if (
            state_item.policy_result is None
            or state_item.material_result is None
        ):
            raise AgenticRuntimeInputError(
                "工作项状态缺少制度或材料检查结果"
            )
        if not case_item.claim_lines:
            raise AgenticRuntimeInputError("工作项金额计算缺少申报明细")
        request = ReimbursementCalculationRequest(
            task_id=state.task_id,
            material_check_id=state_item.material_result.check_id,
            verified_rules=state_item.policy_result.numeric_rules,
            claim_lines=case_item.claim_lines,
        )
        return record_work_item_calculation_result(
            state,
            state_item.work_item_id,
            calculate_reimbursement(request),
        )

    def _execute_draft_creation(
        self,
        state: AgenticPrecheckState,
    ) -> AgenticPrecheckState:
        if self._draft_port is None or self._confirmed_trip_facts is None:
            raise AgenticRuntimeInputError(
                "包级草稿创建缺少模拟存储或已确认行程事实"
            )
        frozen = begin_agentic_draft_creation(state)
        request = build_agentic_draft_request(
            frozen,
            confirmed_trip_facts=self._confirmed_trip_facts,
        )
        try:
            receipt = self._draft_port.create_draft(request)
        except AgenticDraftResponseTimeout as error:
            if error.operation_id != frozen.draft_operation_id:
                return record_agentic_draft_failure(frozen)
            return record_agentic_draft_timeout(frozen)
        except AgenticDraftOperationConflict:
            return record_agentic_draft_failure(frozen)
        return record_agentic_draft_created(frozen, receipt)

    def _execute_operation_status(
        self,
        state: AgenticPrecheckState,
    ) -> AgenticPrecheckState:
        if self._draft_port is None or state.draft_operation_id is None:
            raise AgenticRuntimeInputError(
                "草稿状态回查缺少模拟存储或operation ID"
            )
        result = self._draft_port.get_operation_status(
            AgenticDraftOperationStatusRequest(
                operation_id=state.draft_operation_id
            )
        )
        return record_agentic_operation_status(state, result)

"""Execute exactly one guarded tool action and persist its resulting state."""

from dataclasses import dataclass
from typing import Callable, Protocol

from app.models.material_check import MaterialCheckRequest
from app.models.operation_status import (
    OperationStatusRequest,
    OperationStatusResult,
)
from app.models.policy_lookup import (
    PolicyLookupRequest,
    PolicyLookupResult,
    ReviewedPolicyCatalog,
)
from app.models.precheck_draft import DraftCreateRequest, DraftReceipt
from app.models.reimbursement_calculation import (
    ReimbursementCalculationRequest,
)
from app.models.tool_action import ToolAction
from app.models.travel_precheck_runtime import PrecheckCaseData
from app.models.travel_precheck_state import TravelPrecheckState
from app.services.material_checker import check_materials
from app.services.policy_lookup_adapter import adapt_policy_lookup
from app.services.precheck_draft_store import (
    DraftOperationConflict,
    DraftResponseTimeout,
)
from app.services.reimbursement_calculator import calculate_reimbursement
from app.services.travel_precheck_guard import (
    PrecheckGuardDecision,
    guard_precheck_action,
)
from app.services.travel_precheck_transitions import (
    record_calculation_result,
    record_draft_created,
    record_draft_timeout,
    record_material_result,
    record_operation_status,
    record_permission_denied,
    record_policy_result,
    record_tool_failure,
)


class PrecheckRuntimeInputError(ValueError):
    """The host program did not provide data required by the current goal."""


class PolicyLookupServiceUnavailable(RuntimeError):
    """The policy retrieval boundary could not return a governed result."""


PolicyLookupExecutor = Callable[
    [PolicyLookupRequest, ReviewedPolicyCatalog],
    PolicyLookupResult,
]


def _default_policy_lookup_executor(
    request: PolicyLookupRequest,
    catalog: ReviewedPolicyCatalog,
) -> PolicyLookupResult:
    return adapt_policy_lookup(request, catalog=catalog)


class DraftOperationPort(Protocol):
    def create_draft(self, request: DraftCreateRequest) -> DraftReceipt: ...

    def get_operation_status(
        self,
        request: OperationStatusRequest,
    ) -> OperationStatusResult: ...


class PrecheckCheckpointWriter(Protocol):
    def save(
        self,
        *,
        session_id: str,
        state: TravelPrecheckState,
    ) -> object: ...


@dataclass(frozen=True)
class PrecheckStepResult:
    candidate: ToolAction
    guard: PrecheckGuardDecision
    previous_state_version: int
    state: TravelPrecheckState
    tool_executed: bool
    checkpoint_saved: bool


class TravelPrecheckExecutionKernel:
    """Shared one-step executor for a future Workflow and controlled Agent."""

    def __init__(
        self,
        *,
        case_data: PrecheckCaseData,
        draft_port: DraftOperationPort,
        checkpoint_store: PrecheckCheckpointWriter | None = None,
        session_id: str | None = None,
        policy_lookup_executor: PolicyLookupExecutor = (
            _default_policy_lookup_executor
        ),
    ) -> None:
        if (checkpoint_store is None) != (session_id is None):
            raise ValueError(
                "Checkpoint存储和session ID必须同时提供或同时省略"
            )
        self._case_data = case_data
        self._draft_port = draft_port
        self._checkpoint_store = checkpoint_store
        self._session_id = session_id
        self._policy_lookup_executor = policy_lookup_executor

    def execute_one(
        self,
        state: TravelPrecheckState,
        candidate: ToolAction,
    ) -> PrecheckStepResult:
        guard = guard_precheck_action(state, candidate)
        if not guard.allowed:
            if guard.error == "permission_denied":
                updated = record_permission_denied(state)
                saved = self._save(updated)
            else:
                updated = state
                saved = False
            return PrecheckStepResult(
                candidate=candidate,
                guard=guard,
                previous_state_version=state.state_version,
                state=updated,
                tool_executed=False,
                checkpoint_saved=saved,
            )

        if candidate.tool_name == "policy_lookup":
            updated = self._execute_policy_lookup(state)
        elif candidate.tool_name == "check_materials":
            updated = self._execute_material_check(state)
        elif candidate.tool_name == "calculate_reimbursement":
            updated = self._execute_calculation(state)
        elif candidate.tool_name == "create_draft":
            updated = self._execute_draft_creation(state)
        else:
            updated = self._execute_status_lookup(state)

        saved = self._save(updated)
        return PrecheckStepResult(
            candidate=candidate,
            guard=guard,
            previous_state_version=state.state_version,
            state=updated,
            tool_executed=True,
            checkpoint_saved=saved,
        )

    def _execute_policy_lookup(
        self,
        state: TravelPrecheckState,
    ) -> TravelPrecheckState:
        if state.goal == "draft_precheck" and not self._case_data.claim_lines:
            raise PrecheckRuntimeInputError(
                "草稿预审必须由程序提供至少一条申报明细"
            )
        categories = tuple(
            dict.fromkeys(
                line.category for line in self._case_data.claim_lines
            )
        )
        request = PolicyLookupRequest(
            task_id=state.task_id,
            rag_result=self._case_data.rag_result,
            metadata_records=self._case_data.metadata_records,
            semantically_supported_citations=(
                self._case_data.semantically_supported_citations
            ),
            as_of=self._case_data.as_of,
            require_material_rules=state.goal != "policy_query",
            required_expense_categories=(
                categories if state.goal == "draft_precheck" else ()
            ),
        )
        try:
            result = self._policy_lookup_executor(
                request,
                self._case_data.reviewed_catalog,
            )
        except PolicyLookupServiceUnavailable:
            return record_tool_failure(state, "service_unavailable")
        return record_policy_result(state, result)

    def _execute_material_check(
        self,
        state: TravelPrecheckState,
    ) -> TravelPrecheckState:
        if state.policy_result is None:
            raise PrecheckRuntimeInputError("状态缺少制度查询结果")
        request = MaterialCheckRequest(
            task_id=state.task_id,
            verified_rules=state.policy_result.material_rules,
            provided_materials=self._case_data.provided_materials,
        )
        return record_material_result(state, check_materials(request))

    def _execute_calculation(
        self,
        state: TravelPrecheckState,
    ) -> TravelPrecheckState:
        if state.policy_result is None or state.material_result is None:
            raise PrecheckRuntimeInputError("状态缺少制度或材料检查结果")
        if not self._case_data.claim_lines:
            raise PrecheckRuntimeInputError("金额计算缺少申报明细")
        request = ReimbursementCalculationRequest(
            task_id=state.task_id,
            material_check_id=state.material_result.check_id,
            verified_rules=state.policy_result.numeric_rules,
            claim_lines=self._case_data.claim_lines,
        )
        return record_calculation_result(
            state,
            calculate_reimbursement(request),
        )

    def _execute_draft_creation(
        self,
        state: TravelPrecheckState,
    ) -> TravelPrecheckState:
        if (
            state.confirmed_facts is None
            or state.policy_result is None
            or state.material_result is None
            or state.calculation_result is None
            or state.operation_id is None
            or state.operation_state_version is None
        ):
            raise PrecheckRuntimeInputError("草稿创建状态缺少程序前置数据")
        policy_rule_ids = tuple(
            rule.rule_id
            for rule in (
                *state.policy_result.material_rules,
                *state.policy_result.numeric_rules,
            )
        )
        request = DraftCreateRequest(
            task_id=state.task_id,
            operation_id=state.operation_id,
            state_version=state.operation_state_version,
            confirmed_facts=state.confirmed_facts,
            policy_rule_ids=policy_rule_ids,
            material_result=state.material_result,
            calculation_result=state.calculation_result,
            adjustment_confirmed=state.adjustment_confirmed,
        )
        try:
            receipt = self._draft_port.create_draft(request)
        except DraftResponseTimeout as error:
            if error.operation_id != state.operation_id:
                return record_tool_failure(state, "invalid_result")
            return record_draft_timeout(state)
        except DraftOperationConflict:
            return record_tool_failure(state, "invalid_result")
        return record_draft_created(state, receipt)

    def _execute_status_lookup(
        self,
        state: TravelPrecheckState,
    ) -> TravelPrecheckState:
        if state.operation_id is None:
            raise PrecheckRuntimeInputError("状态回查缺少operation ID")
        result = self._draft_port.get_operation_status(
            OperationStatusRequest(operation_id=state.operation_id)
        )
        return record_operation_status(state, result)

    def _save(self, state: TravelPrecheckState) -> bool:
        if self._checkpoint_store is None or self._session_id is None:
            return False
        self._checkpoint_store.save(
            session_id=self._session_id,
            state=state,
        )
        return True

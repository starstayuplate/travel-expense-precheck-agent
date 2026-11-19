"""In-memory, zero-model interactive sessions for the Precheck web demo."""

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from uuid import uuid4

from app.models.agentic_precheck_state import (
    AdjustmentConfirmationResponse,
    AgenticPrecheckState,
    PendingUserFactResponse,
    UserFactResponseItem,
)
from app.models.agentic_precheck_trace import (
    ControlledAgenticPrecheckRunResult,
)
from app.models.precheck_interactive_demo import (
    PrecheckInteractiveAdjustmentAnswer,
    PrecheckInteractiveAdjustmentPrompt,
    PrecheckInteractiveDemoSnapshot,
    PrecheckInteractiveFactAnswer,
    PrecheckInteractiveFactPrompt,
    PrecheckInteractiveFactPromptItem,
    PrecheckInteractiveWorkItem,
)
from app.models.precheck_rag_agent_demo import (
    PrecheckRagSingleQuestionResult,
)
from app.services.agentic_precheck_draft_store import (
    InMemoryAgenticPrecheckDraftStore,
)
from app.services.agentic_precheck_execution import (
    AgenticPrecheckExecutionKernel,
)
from app.services.agentic_precheck_loop import (
    run_controlled_agentic_precheck_loop,
)
from app.services.precheck_rag_agent_demo import (
    UncontestedItemsFirstDecisionProvider,
    collect_precheck_demo_decisions,
    load_precheck_demo_fixture,
    run_precheck_no_io,
    run_precheck_rag_single_question,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FIXTURE_PATH = (
    PROJECT_ROOT
    / "data"
    / "precheck"
    / "PRECHECK-AGENT-01-development-case.json"
)


class PrecheckDemoSessionNotFound(LookupError):
    """The requested local teaching session does not exist."""


class PrecheckDemoSessionConflict(ValueError):
    """The submitted answer does not match the session's current phase."""


@dataclass
class _InteractiveSession:
    state: AgenticPrecheckState
    kernel: AgenticPrecheckExecutionKernel
    rag: PrecheckRagSingleQuestionResult
    runs: list[ControlledAgenticPrecheckRunResult]
    interactions_completed: int = 0


_FACT_PROMPTS = {
    "designated_hotel_proof": (
        "本次住宿是否具有可核验的指定酒店证明？",
        "boolean",
        None,
        None,
    ),
    "organizer_provided_meals": (
        "主办方在本次行程中实际提供了几餐？",
        "integer",
        0,
        366,
    ),
}


class InMemoryPrecheckInteractiveDemoService:
    """Bounded local session storage; it performs no network or disk writes."""

    def __init__(
        self,
        *,
        fixture_path: Path = DEFAULT_FIXTURE_PATH,
        max_sessions: int = 32,
    ) -> None:
        if max_sessions < 1:
            raise ValueError("Precheck交互演示至少保留一个会话")
        self._fixture_path = fixture_path
        self._max_sessions = max_sessions
        self._sessions: OrderedDict[str, _InteractiveSession] = (
            OrderedDict()
        )
        self._lock = RLock()

    def start(self) -> PrecheckInteractiveDemoSnapshot:
        with self._lock:
            case_data, initial, trip_facts, _ = (
                load_precheck_demo_fixture(self._fixture_path)
            )
            draft_store = InMemoryAgenticPrecheckDraftStore()
            kernel = AgenticPrecheckExecutionKernel(
                case_data=case_data,
                draft_port=draft_store,
                confirmed_trip_facts=trip_facts,
            )
            run = self._run(initial, kernel)
            if (
                run.loop_stop_reason != "awaiting_user_input"
                or run.state.pending_user_request is None
            ):
                raise RuntimeError("Precheck交互演示没有停在事实补充阶段")
            session_id = f"precheck_{uuid4().hex}"
            session = _InteractiveSession(
                state=run.state,
                kernel=kernel,
                rag=run_precheck_rag_single_question(case_data),
                runs=[run],
            )
            self._sessions[session_id] = session
            while len(self._sessions) > self._max_sessions:
                self._sessions.popitem(last=False)
            return self._snapshot(session_id, session)

    def submit_facts(
        self,
        session_id: str,
        answer: PrecheckInteractiveFactAnswer,
    ) -> PrecheckInteractiveDemoSnapshot:
        with self._lock:
            session = self._get(session_id)
            pending = session.state.pending_user_request
            if pending is None:
                raise PrecheckDemoSessionConflict(
                    "当前会话不在等待事实补充阶段"
                )
            values = {
                "designated_hotel_proof": (
                    answer.designated_hotel_proof
                ),
                "organizer_provided_meals": (
                    answer.organizer_provided_meals
                ),
            }
            try:
                response = PendingUserFactResponse(
                    request_id=answer.request_id,
                    items=tuple(
                        UserFactResponseItem(
                            work_item_id=item.work_item_id,
                            field=item.field,
                            value=values[item.field],
                        )
                        for item in pending.items
                    ),
                )
                resumed = session.kernel.apply_combined_user_fact_response(
                    session.state,
                    response,
                ).state
                run = self._run(resumed, session.kernel)
            except (KeyError, ValueError) as error:
                raise PrecheckDemoSessionConflict(str(error)) from error

            session.state = run.state
            session.runs.append(run)
            session.interactions_completed += 1
            return self._snapshot(session_id, session)

    def submit_adjustment(
        self,
        session_id: str,
        answer: PrecheckInteractiveAdjustmentAnswer,
    ) -> PrecheckInteractiveDemoSnapshot:
        with self._lock:
            session = self._get(session_id)
            if session.state.pending_adjustment_confirmation is None:
                raise PrecheckDemoSessionConflict(
                    "当前会话不在等待调减确认阶段"
                )
            try:
                resumed = (
                    session.kernel.apply_adjustment_confirmation_response(
                        session.state,
                        AdjustmentConfirmationResponse(
                            request_id=answer.request_id,
                            accepted=answer.accepted,
                        ),
                    ).state
                )
                run = self._run(resumed, session.kernel)
            except ValueError as error:
                raise PrecheckDemoSessionConflict(str(error)) from error

            session.state = run.state
            session.runs.append(run)
            session.interactions_completed += 1
            return self._snapshot(session_id, session)

    def _get(self, session_id: str) -> _InteractiveSession:
        session = self._sessions.get(session_id)
        if session is None:
            raise PrecheckDemoSessionNotFound("Precheck演示会话不存在或已过期")
        self._sessions.move_to_end(session_id)
        return session

    @staticmethod
    def _run(
        state: AgenticPrecheckState,
        kernel: AgenticPrecheckExecutionKernel,
    ) -> ControlledAgenticPrecheckRunResult:
        return run_precheck_no_io(
            run_controlled_agentic_precheck_loop(
                state,
                decide=UncontestedItemsFirstDecisionProvider(),
                kernel=kernel,
            )
        )

    @staticmethod
    def _phase(state: AgenticPrecheckState) -> str:
        if state.pending_user_request is not None:
            return "awaiting_facts"
        if state.pending_adjustment_confirmation is not None:
            return "awaiting_adjustment"
        if state.status == "completed" and state.draft_receipt is not None:
            return "completed"
        raise RuntimeError("Precheck交互演示停在了不可展示的中间状态")

    def _snapshot(
        self,
        session_id: str,
        session: _InteractiveSession,
    ) -> PrecheckInteractiveDemoSnapshot:
        state = session.state
        fact_request = None
        if state.pending_user_request is not None:
            prompt_items = []
            for item in state.pending_user_request.items:
                prompt, input_kind, minimum, maximum = _FACT_PROMPTS[
                    item.field
                ]
                prompt_items.append(
                    PrecheckInteractiveFactPromptItem(
                        work_item_id=item.work_item_id,
                        field=item.field,
                        prompt=prompt,
                        input_kind=input_kind,
                        minimum=minimum,
                        maximum=maximum,
                    )
                )
            fact_request = PrecheckInteractiveFactPrompt(
                request_id=state.pending_user_request.request_id,
                items=tuple(prompt_items),
            )

        adjustment = None
        if state.pending_adjustment_confirmation is not None:
            pending = state.pending_adjustment_confirmation
            adjustment = PrecheckInteractiveAdjustmentPrompt(
                request_id=pending.request_id,
                work_item_id=pending.work_item_id,
                claimed_amount_fen=pending.claimed_amount_fen,
                confirmable_amount_fen=pending.confirmable_amount_fen,
                adjustment_amount_fen=pending.adjustment_amount_fen,
                prompt=(
                    "住宿申报金额超过当前可确认金额，"
                    "是否接受本次拟核减？"
                ),
            )

        receipt = state.draft_receipt
        work_items = []
        for item in state.work_items:
            calculation = item.calculation_result
            confirmable = (
                calculation.total_confirmable_amount_fen
                if calculation is not None
                else 0
            )
            adjustment_amount = (
                calculation.total_adjustment_amount_fen
                if calculation is not None
                else 0
            )
            work_items.append(
                PrecheckInteractiveWorkItem(
                    work_item_id=item.work_item_id,
                    expense_category=item.expense_category,
                    policy_status=item.policy_status,
                    material_status=item.material_status,
                    calculation_status=item.calculation_status,
                    adjustment_status=item.adjustment_status,
                    disposition=item.disposition,
                    risk_flags=item.risk_flags,
                    resolved_facts=item.resolved_facts,
                    calculated_confirmable_amount_fen=confirmable,
                    calculated_adjustment_amount_fen=adjustment_amount,
                    draft_contribution_amount_fen=(
                        confirmable
                        if item.disposition == "included_in_draft"
                        else 0
                    ),
                )
            )

        deferred_ids = tuple(
            sorted(
                item.work_item_id
                for item in state.work_items
                if item.disposition in {"deferred", "human_review"}
            )
        )
        return PrecheckInteractiveDemoSnapshot(
            session_id=session_id,
            phase=self._phase(state),
            state_version=state.state_version,
            rag=session.rag,
            decisions=collect_precheck_demo_decisions(session.runs),
            work_items=tuple(work_items),
            interactions_completed=session.interactions_completed,
            pending_fact_request=fact_request,
            pending_adjustment_confirmation=adjustment,
            draft_id=receipt.draft_id if receipt is not None else None,
            included_work_item_ids=(
                receipt.included_work_item_ids
                if receipt is not None
                else ()
            ),
            deferred_work_item_ids=deferred_ids,
            total_confirmable_amount_fen=(
                receipt.total_confirmable_amount_fen
                if receipt is not None
                else 0
            ),
            total_adjustment_amount_fen=(
                receipt.total_adjustment_amount_fen
                if receipt is not None
                else 0
            ),
        )


_default_service = InMemoryPrecheckInteractiveDemoService()


def get_precheck_interactive_demo_service(
) -> InMemoryPrecheckInteractiveDemoService:
    return _default_service

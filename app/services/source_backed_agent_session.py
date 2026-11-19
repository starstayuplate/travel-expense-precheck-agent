"""In-memory interactive sessions for the source-backed V2 Agent."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from threading import RLock
from uuid import uuid4

import httpx

from app.clients.source_policy_rag_client import SourcePolicyRagClient
from app.models.live_config import (
    LiveConfigurationError,
    load_live_rag_settings,
)
from app.models.decision_config import (
    DecisionConfigurationError,
    load_decision_model_settings,
)
from app.models.source_backed_agent_api import (
    SourceBackedAgentSessionSnapshot,
    SourceBackedAgentSessionStartRequest,
    SourceBackedCatalogMode,
    SourceBackedDecisionMode,
    SourceBackedPolicyBackend,
)
from app.models.source_backed_agent_loop import (
    SourceBackedAgentRunResult,
    SourceBackedAgentTraceEvent,
)
from app.models.source_backed_agent_state import (
    SourceBackedAgentState,
    initialize_source_backed_agent_state,
)
from app.models.source_backed_policy_lookup import (
    SourceBackedPolicyLookupRequest,
    SourceBackedPolicyLookupResult,
    SourceRetrievalEvidence,
)
from app.models.source_backed_material_review import MaterialReviewMode
from app.models.source_backed_rule_catalog import SourceBackedRuleCatalog
from app.models.source_backed_user_input import SourceBackedUserResponse
from app.services.openai_decision_provider import DecisionProviderError
from app.services.source_backed_agent_decision_provider import (
    DeterministicSourceBackedDecisionProvider,
    OpenAISourceBackedDecisionProvider,
)
from app.services.openai_source_backed_material_reviewer import (
    OpenAISourceBackedMaterialReviewer,
)
from app.services.source_backed_agent_execution import (
    PolicyLookupRunner,
    SourceBackedAgentExecutionKernel,
)
from app.services.source_backed_material_reviewer import (
    DeterministicStructuredMaterialReviewer,
    MaterialReviewProviderError,
    MaterialReviewRunner,
)
from app.services.source_backed_agent_loop import (
    SourceBackedDecisionProvider,
    run_source_backed_agent_loop,
)
from app.services.source_backed_precheck_draft_store import (
    InMemorySourceBackedDraftStore,
)
from app.services.source_backed_policy_lookup import (
    run_source_backed_policy_lookup,
)
from app.services.source_backed_rule_catalog import (
    load_source_backed_rule_catalog,
)


class SourceBackedSessionNotFound(LookupError):
    """The requested V2 session does not exist or was evicted."""


class SourceBackedSessionConflict(ValueError):
    """The submitted operation conflicts with the current session state."""


class SourceBackedSessionUnavailable(RuntimeError):
    """The requested decision or policy backend is not available."""


CatalogLoader = Callable[[], SourceBackedRuleCatalog]
PolicyLookupFactory = Callable[
    [SourceBackedRuleCatalog, SourceBackedCatalogMode],
    tuple[PolicyLookupRunner, SourceBackedPolicyBackend],
]


@dataclass
class _SourceBackedSession:
    state: SourceBackedAgentState
    catalog: SourceBackedRuleCatalog
    kernel: SourceBackedAgentExecutionKernel
    decide: SourceBackedDecisionProvider
    catalog_mode: SourceBackedCatalogMode
    decision_mode: SourceBackedDecisionMode
    decision_model: str | None
    material_review_mode: MaterialReviewMode
    material_review_model: str | None
    policy_backend: SourceBackedPolicyBackend
    runs: list[SourceBackedAgentRunResult]
    user_responses_applied: int = 0
    busy: bool = False


_DEVELOPMENT_NOTICE = (
    "开发演示模式：系统使用冻结公开来源和结构化规则的内存可执行副本，"
    "仅用于演示Agent流程，不代表这些公开页面在现实中当前有效，"
    "不执行正式提交或付款。"
)
_GOVERNED_NOTICE = (
    "HTTP RAG演示模式：系统通过HTTP检索冻结公开来源，核验来源身份、哈希"
    "与证据块，并绑定到已审核的演示规则执行包；该授权仅用于本项目流程演示，"
    "不代表现实制度当前有效，不执行正式提交或付款。"
)


class InMemorySourceBackedAgentSessionService:
    """Bounded process-local sessions with optimistic busy protection."""

    def __init__(
        self,
        *,
        catalog_loader: CatalogLoader = load_source_backed_rule_catalog,
        policy_lookup_factory: PolicyLookupFactory | None = None,
        model_decide: SourceBackedDecisionProvider | None = None,
        model_material_reviewer: MaterialReviewRunner | None = None,
        model_material_review_model: str | None = None,
        max_sessions: int = 32,
    ) -> None:
        if max_sessions < 1:
            raise ValueError("V2 Agent会话至少保留一个实例")
        self._catalog_loader = catalog_loader
        self._policy_lookup_factory = (
            policy_lookup_factory
            or build_source_backed_policy_lookup_factory()
        )
        self._model_decide = model_decide
        self._model_decision_model = (
            getattr(model_decide, "model_name", None)
            or ("configured-model" if model_decide is not None else None)
        )
        self._model_material_reviewer = model_material_reviewer
        if model_material_review_model is not None and (
            model_material_reviewer is None
        ):
            raise ValueError("材料审查模型名称必须对应已配置的模型审查器")
        self._model_material_review_model = (
            model_material_review_model
            or getattr(model_material_reviewer, "model_name", None)
            or ("configured-model" if model_material_reviewer is not None else None)
        )
        self._max_sessions = max_sessions
        self._sessions: OrderedDict[str, _SourceBackedSession] = OrderedDict()
        self._lock = RLock()

    async def start(
        self,
        request: SourceBackedAgentSessionStartRequest,
    ) -> SourceBackedAgentSessionSnapshot:
        base_catalog = self._catalog_loader()
        catalog = _development_demo_catalog(base_catalog)
        decide = self._decision_provider(request.decision_mode)
        material_reviewer = self._material_reviewer(
            request.material_review_mode
        )
        policy_lookup, backend = self._policy_lookup_factory(
            catalog,
            request.catalog_mode,
        )
        kernel = SourceBackedAgentExecutionKernel(
            catalog=catalog,
            policy_lookup=policy_lookup,
            draft_port=InMemorySourceBackedDraftStore(),
            material_reviewer=material_reviewer,
            material_review_mode=request.material_review_mode,
        )
        initial = initialize_source_backed_agent_state(
            request.application
        ).model_copy(
            update={"material_gap_strategy": request.material_gap_strategy}
        )
        try:
            run = await run_source_backed_agent_loop(
                initial,
                decide=decide,
                kernel=kernel,
                catalog=catalog,
            )
        except (DecisionProviderError, MaterialReviewProviderError) as error:
            raise SourceBackedSessionUnavailable(str(error)) from error

        session_id = f"sourcev2_{uuid4().hex}"
        session = _SourceBackedSession(
            state=run.state,
            catalog=catalog,
            kernel=kernel,
            decide=decide,
            catalog_mode=request.catalog_mode,
            decision_mode=request.decision_mode,
            decision_model=(
                self._model_decision_model
                if request.decision_mode == "model"
                else None
            ),
            material_review_mode=request.material_review_mode,
            material_review_model=(
                self._model_material_review_model
                if request.material_review_mode == "model"
                else None
            ),
            policy_backend=backend,
            runs=[run],
        )
        with self._lock:
            self._sessions[session_id] = session
            while len(self._sessions) > self._max_sessions:
                self._sessions.popitem(last=False)
        return self._snapshot(session_id, session)

    def get(self, session_id: str) -> SourceBackedAgentSessionSnapshot:
        with self._lock:
            session = self._get_locked(session_id)
            return self._snapshot(session_id, session)

    async def submit_response(
        self,
        session_id: str,
        response: SourceBackedUserResponse,
    ) -> SourceBackedAgentSessionSnapshot:
        session = self._begin_operation(session_id)
        try:
            try:
                resumed = session.kernel.apply_user_response(
                    session.state,
                    response,
                )
                run = await run_source_backed_agent_loop(
                    resumed,
                    decide=session.decide,
                    kernel=session.kernel,
                    catalog=session.catalog,
                )
            except (DecisionProviderError, MaterialReviewProviderError) as error:
                raise SourceBackedSessionUnavailable(str(error)) from error
            except ValueError as error:
                raise SourceBackedSessionConflict(str(error)) from error

            with self._lock:
                session.state = run.state
                session.runs.append(run)
                session.user_responses_applied += 1
                self._sessions.move_to_end(session_id)
                return self._snapshot(session_id, session)
        finally:
            with self._lock:
                session.busy = False

    def _decision_provider(
        self,
        mode: SourceBackedDecisionMode,
    ) -> SourceBackedDecisionProvider:
        if mode == "deterministic_local":
            return DeterministicSourceBackedDecisionProvider()
        if self._model_decide is None:
            raise SourceBackedSessionUnavailable("V2模型决策器尚未配置")
        return self._model_decide

    def _material_reviewer(
        self,
        mode: MaterialReviewMode,
    ) -> MaterialReviewRunner:
        if mode == "deterministic_structured":
            return DeterministicStructuredMaterialReviewer()
        if self._model_material_reviewer is None:
            raise SourceBackedSessionUnavailable("受约束模型材料审查器尚未配置")
        return self._model_material_reviewer

    def _begin_operation(self, session_id: str) -> _SourceBackedSession:
        with self._lock:
            session = self._get_locked(session_id)
            if session.busy:
                raise SourceBackedSessionConflict("V2 Agent会话正在处理另一请求")
            session.busy = True
            return session

    def _get_locked(self, session_id: str) -> _SourceBackedSession:
        session = self._sessions.get(session_id)
        if session is None:
            raise SourceBackedSessionNotFound("V2 Agent会话不存在或已过期")
        self._sessions.move_to_end(session_id)
        return session

    @staticmethod
    def _snapshot(
        session_id: str,
        session: _SourceBackedSession,
    ) -> SourceBackedAgentSessionSnapshot:
        trace: list[SourceBackedAgentTraceEvent] = []
        for run in session.runs:
            for event in run.trace_events:
                trace.append(
                    event.model_copy(update={"sequence": len(trace) + 1})
                )
        selected_action_types: list[str] = []
        for event in trace:
            selected = next(
                (
                    candidate
                    for candidate in event.candidates
                    if candidate.candidate_id == event.selected_candidate_id
                ),
                None,
            )
            if selected is not None:
                selected_action_types.append(selected.action_type)
        material_review_model_calls = sum(
            1
            for item in session.state.work_items
            if item.material_result is not None
            and item.material_result.semantic_review is not None
            and item.material_result.semantic_review.mode == "model"
        )
        return SourceBackedAgentSessionSnapshot(
            session_id=session_id,
            catalog_mode=session.catalog_mode,
            decision_mode=session.decision_mode,
            decision_model=session.decision_model,
            material_review_mode=session.material_review_mode,
            material_review_model=session.material_review_model,
            policy_backend=session.policy_backend,
            catalog_version=session.catalog.catalog_version,
            corpus_version=session.catalog.corpus_version,
            safety_notice=(
                _DEVELOPMENT_NOTICE
                if session.catalog_mode == "development_demo"
                else _GOVERNED_NOTICE
            ),
            state=session.state,
            latest_loop_stop_reason=session.runs[-1].loop_stop_reason,
            runs_completed=len(session.runs),
            user_responses_applied=session.user_responses_applied,
            rag_retrieval_calls=(
                selected_action_types.count("lookup_policy")
                if session.policy_backend == "http_rag"
                else 0
            ),
            decision_model_calls=(
                len(trace) if session.decision_mode == "model" else 0
            ),
            material_review_model_calls=material_review_model_calls,
            trace_events=tuple(trace),
        )


def _development_demo_catalog(
    catalog: SourceBackedRuleCatalog,
) -> SourceBackedRuleCatalog:
    raw = catalog.model_dump(mode="json")
    for source in raw["sources"]:
        source["policy_status"] = "declared_active"
    for group in (
        "transport_class_rules",
        "transport_actual_expense_rules",
        "lodging_limit_rules",
        "allowance_rules",
        "behavior_rules",
        "material_rules",
    ):
        for rule in raw[group]:
            rule["review"]["current_applicability_status"] = "verified_active"
    return SourceBackedRuleCatalog.model_validate(raw)


def _local_catalog_policy_lookup_factory(
    catalog: SourceBackedRuleCatalog,
    _mode: SourceBackedCatalogMode,
) -> tuple[PolicyLookupRunner, SourceBackedPolicyBackend]:
    async def lookup(
        request: SourceBackedPolicyLookupRequest,
    ) -> SourceBackedPolicyLookupResult:
        rules = [catalog.rule_by_id(rule_id) for rule_id in request.requested_rule_ids]
        routed_document_ids = catalog.source_ids_for_rules(
            request.requested_rule_ids
        )
        evidence_ids = tuple(
            dict.fromkeys(
                evidence_id
                for rule in rules
                for evidence_id in rule.evidence_ids
            )
        )
        evidence_by_id = {
            item.evidence_id: item for item in catalog.evidence_fragments
        }
        source_by_id = {item.source_id: item for item in catalog.sources}
        evidence = []
        for rank, evidence_id in enumerate(evidence_ids, start=1):
            fragment = evidence_by_id[evidence_id]
            source = source_by_id[fragment.source_id]
            evidence.append(
                SourceRetrievalEvidence(
                    rank=rank,
                    score=1.0,
                    document_id=source.source_id,
                    source_filename=f"{source.source_id}.md",
                    source_title=source.title,
                    source_url=source.url,
                    policy_status=_api_policy_status(source.policy_status),
                    snapshot_at_utc=catalog.collected_at_utc,
                    chunk_id=fragment.chunk_id,
                    source_block_ids=(fragment.block_id,),
                    snippet=fragment.source_text,
                )
            )

        executable = tuple(
            rule_id
            for rule_id in request.requested_rule_ids
            if catalog.automatic_execution_allowed(rule_id)
        )
        review_required = tuple(
            rule_id
            for rule_id in request.requested_rule_ids
            if rule_id not in executable
        )
        reasons = []
        bound_source_statuses = {
            source_by_id[evidence_by_id[evidence_id].source_id].policy_status
            for evidence_id in evidence_ids
        }
        if any("historical" in status for status in bound_source_statuses):
            reasons.append("source_historical")
        elif any(status != "declared_active" for status in bound_source_statuses):
            reasons.append("source_validity_unknown")
        if review_required:
            reasons.append("rule_not_execution_approved")

        return SourceBackedPolicyLookupResult(
            task_id=request.task_id,
            status="rules_ready" if not review_required else "human_review_required",
            retrieval_status="evidence_retrieved",
            question=request.question,
            retrieval_scope_document_ids=routed_document_ids,
            evidence=tuple(evidence),
            matched_evidence_ids=evidence_ids,
            matched_rule_ids=request.requested_rule_ids,
            executable_rule_ids=executable,
            review_required_rule_ids=review_required,
            reason_codes=tuple(reasons),
        )

    return lookup, "local_catalog_evidence"


def build_source_backed_policy_lookup_factory(
    *,
    environment: Mapping[str, str] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> PolicyLookupFactory:
    """Use local evidence for development and real HTTP RAG for governed runs."""

    def factory(
        catalog: SourceBackedRuleCatalog,
        mode: SourceBackedCatalogMode,
    ) -> tuple[PolicyLookupRunner, SourceBackedPolicyBackend]:
        if mode == "development_demo":
            return _local_catalog_policy_lookup_factory(catalog, mode)

        try:
            settings = load_live_rag_settings(environment)
        except LiveConfigurationError as error:
            raise SourceBackedSessionUnavailable(
                "受治理来源模式的HTTP RAG配置非法"
            ) from error
        if not settings.configured:
            raise SourceBackedSessionUnavailable(
                "受治理来源模式需要配置AGENT_RAG_BASE_URL"
            )

        async def lookup(
            request: SourceBackedPolicyLookupRequest,
        ) -> SourceBackedPolicyLookupResult:
            async with httpx.AsyncClient(
                base_url=str(settings.base_url),
                timeout=settings.timeout_seconds,
                transport=transport,
            ) as http_client:
                return await run_source_backed_policy_lookup(
                    client=SourcePolicyRagClient(http_client),
                    request=request,
                    catalog=catalog,
                    execution_profile="reviewed_demo",
                )

        return lookup, "http_rag"

    return factory


def _api_policy_status(source_status: str) -> str:
    if source_status == "declared_active":
        return "active"
    if "historical" in source_status:
        return "historical"
    return "validity_unknown"


@lru_cache(maxsize=1)
def get_source_backed_agent_session_service(
) -> InMemorySourceBackedAgentSessionService:
    """Build the process service after ``load_dotenv`` has run in app.main."""

    try:
        settings = load_decision_model_settings()
    except DecisionConfigurationError:
        # Deterministic mode remains usable; requesting model mode will return
        # the explicit unavailable error from the session service.
        return InMemorySourceBackedAgentSessionService()
    if not settings.configured:
        return InMemorySourceBackedAgentSessionService()

    from openai import AsyncOpenAI

    client_options: dict[str, object] = {
        "api_key": settings.api_key.get_secret_value(),
        "timeout": settings.timeout_seconds,
    }
    if settings.base_url is not None:
        client_options["base_url"] = str(settings.base_url)
    client = AsyncOpenAI(**client_options)
    return InMemorySourceBackedAgentSessionService(
        model_decide=OpenAISourceBackedDecisionProvider(
            client=client,
            model=settings.model,
            reasoning_effort=settings.reasoning_effort,
        ),
        model_material_reviewer=OpenAISourceBackedMaterialReviewer(
            client=client,
            model=settings.material_review_model,
            reasoning_effort=settings.reasoning_effort,
        ),
        model_material_review_model=settings.material_review_model,
    )

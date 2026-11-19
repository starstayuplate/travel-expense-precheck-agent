import pytest
from pydantic import ValidationError

from app.models.precheck_rag_agent_demo import (
    PrecheckAgentWholeTaskResult,
    PrecheckDemoCandidate,
    PrecheckDemoDecision,
    PrecheckDemoToolUsage,
    PrecheckDemoUserInteraction,
    PrecheckDemoWorkItemResult,
    PrecheckRagAgentDemoReport,
    PrecheckRagSingleQuestionResult,
)
from app.models.rag_tool import Citation


def _citation() -> Citation:
    return Citation(
        evidence_rank=1,
        document_id="policy-demo",
        source_filename="policy-demo.md",
        page_number=1,
        chunk_id="chunk-demo",
        snippet="完全合成的演示制度引用。",
    )


def _agent_result() -> PrecheckAgentWholeTaskResult:
    candidate = PrecheckDemoCandidate(
        action_type="lookup_policy",
        target_work_item_ids=("ITEM-RAIL-01",),
    )
    decision = PrecheckDemoDecision(
        sequence=1,
        state_version_before=1,
        legal_candidates=(candidate,),
        selected_action_type="lookup_policy",
        selected_target_work_item_ids=("ITEM-RAIL-01",),
        selected_reason_code="advance_unblocked_items",
        guard_outcome="allowed",
        tool_executed=True,
        state_version_after=2,
    )
    return PrecheckAgentWholeTaskResult(
        decisions=(
            decision,
            decision.model_copy(update={"sequence": 2}),
        ),
        user_interactions=(
            PrecheckDemoUserInteraction(
                sequence=1,
                interaction_type="combined_fact_response",
                target_work_item_ids=("ITEM-HOTEL-01",),
                supplied_fact_fields=("designated_hotel_proof",),
            ),
            PrecheckDemoUserInteraction(
                sequence=2,
                interaction_type="adjustment_confirmation",
                target_work_item_ids=("ITEM-HOTEL-01",),
                adjustment_amount_fen=28_000,
                accepted=True,
            ),
        ),
        tool_usage=(
            PrecheckDemoToolUsage(action_type="lookup_policy", count=1),
        ),
        work_items=(
            PrecheckDemoWorkItemResult(
                work_item_id="ITEM-HOTEL-01",
                expense_category="lodging",
                disposition="included_in_draft",
                confirmable_amount_fen=100_000,
                adjustment_amount_fen=28_000,
            ),
            PrecheckDemoWorkItemResult(
                work_item_id="ITEM-TAXI-01",
                expense_category="local_transport",
                disposition="deferred",
                confirmable_amount_fen=0,
                adjustment_amount_fen=0,
                risk_flags=("suspected_duplicate",),
            ),
        ),
        draft_id="agentic-draft-demo",
        included_work_item_ids=("ITEM-HOTEL-01",),
        deferred_work_item_ids=("ITEM-TAXI-01",),
        total_confirmable_amount_fen=100_000,
        total_adjustment_amount_fen=28_000,
    )


def test_report_keeps_rag_and_agent_capabilities_separate() -> None:
    report = PrecheckRagAgentDemoReport(
        rag=PrecheckRagSingleQuestionResult(
            question="武汉住宿费标准是什么？",
            answer="合成制度答案。",
            citations=(_citation(),),
        ),
        agent=_agent_result(),
    )

    assert report.rag.terminal_after_answer is True
    assert report.rag.maintained_work_item_count == 0
    assert report.rag.draft_created is False
    assert report.agent.completed is True
    assert len(report.agent.work_items) == 2


def test_agent_report_rejects_inconsistent_package_totals() -> None:
    payload = _agent_result().model_dump()
    payload["total_confirmable_amount_fen"] = 999_999

    with pytest.raises(ValidationError, match="可确认总额"):
        PrecheckAgentWholeTaskResult.model_validate(payload)


def test_allowed_decision_must_come_from_the_candidate_snapshot() -> None:
    with pytest.raises(ValidationError, match="合法候选集合"):
        PrecheckDemoDecision(
            sequence=1,
            state_version_before=1,
            legal_candidates=(
                PrecheckDemoCandidate(
                    action_type="lookup_policy",
                    target_work_item_ids=("ITEM-RAIL-01",),
                ),
            ),
            selected_action_type="create_draft",
            selected_target_work_item_ids=("ITEM-RAIL-01",),
            selected_reason_code="complete_draft_prerequisites",
            guard_outcome="allowed",
            tool_executed=True,
            state_version_after=2,
        )


def test_interaction_contract_separates_facts_from_money_confirmation() -> None:
    with pytest.raises(ValidationError, match="不能携带调减确认"):
        PrecheckDemoUserInteraction(
            sequence=1,
            interaction_type="combined_fact_response",
            target_work_item_ids=("ITEM-HOTEL-01",),
            supplied_fact_fields=("designated_hotel_proof",),
            adjustment_amount_fen=28_000,
            accepted=True,
        )

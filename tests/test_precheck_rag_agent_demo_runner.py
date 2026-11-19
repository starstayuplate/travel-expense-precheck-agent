from pathlib import Path

from app.services.precheck_rag_agent_demo import (
    render_precheck_rag_agent_demo,
    run_precheck_rag_agent_demo,
)


FIXTURE_PATH = (
    Path(__file__).parents[1]
    / "data"
    / "precheck"
    / "PRECHECK-AGENT-01-development-case.json"
)


def test_local_demo_shows_rag_answer_and_agent_task_as_distinct_results() -> None:
    report = run_precheck_rag_agent_demo(FIXTURE_PATH)

    assert report.rag.mode == "rag_single_question"
    assert report.rag.execution_status == "not_requested"
    assert report.rag.terminal_after_answer is True
    assert report.rag.maintained_work_item_count == 0
    assert report.rag.draft_created is False
    assert len(report.rag.citations) == 1

    agent = report.agent
    assert agent.mode == "agent_whole_task"
    assert agent.completed is True
    assert agent.plan_name == "uncontested_items_first"
    assert len(agent.work_items) == 4
    assert len(agent.user_interactions) == 2
    assert agent.total_confirmable_amount_fen == 171_000
    assert agent.total_adjustment_amount_fen == 28_000
    assert agent.included_work_item_ids == (
        "ITEM-HOTEL-01",
        "ITEM-MEAL-01",
        "ITEM-RAIL-01",
    )
    assert agent.deferred_work_item_ids == ("ITEM-TAXI-01",)
    assert agent.formal_submission_performed is False
    assert agent.payment_performed is False


def test_demo_trace_proves_multiple_legal_next_steps_and_guarded_choices() -> None:
    decisions = run_precheck_rag_agent_demo(FIXTURE_PATH).agent.decisions

    assert len(decisions) == 12
    assert tuple(decision.sequence for decision in decisions) == tuple(
        range(1, 13)
    )
    assert sum(len(item.legal_candidates) >= 2 for item in decisions) >= 2
    assert any(
        len({candidate.action_type for candidate in item.legal_candidates})
        >= 2
        for item in decisions
    )
    assert all(item.guard_outcome == "allowed" for item in decisions)
    assert decisions[:4][0].selected_action_type == "lookup_policy"
    assert decisions[:4][1].selected_action_type == "check_materials"
    assert decisions[:4][2].selected_action_type == (
        "calculate_reimbursement"
    )
    assert decisions[:4][3].selected_action_type == "defer_work_item"


def test_demo_tool_usage_and_final_work_items_are_exact() -> None:
    agent = run_precheck_rag_agent_demo(FIXTURE_PATH).agent
    usage = {item.action_type: item.count for item in agent.tool_usage}
    items = {item.work_item_id: item for item in agent.work_items}

    assert usage == {
        "calculate_reimbursement": 3,
        "check_materials": 3,
        "create_draft": 1,
        "lookup_policy": 3,
    }
    assert items["ITEM-RAIL-01"].confirmable_amount_fen == 45_000
    assert items["ITEM-HOTEL-01"].confirmable_amount_fen == 100_000
    assert items["ITEM-HOTEL-01"].adjustment_amount_fen == 28_000
    assert items["ITEM-MEAL-01"].confirmable_amount_fen == 26_000
    assert items["ITEM-TAXI-01"].confirmable_amount_fen == 0
    assert items["ITEM-TAXI-01"].disposition == "deferred"
    assert items["ITEM-TAXI-01"].risk_flags == ("suspected_duplicate",)


def test_text_renderer_makes_the_boundary_and_money_units_visible() -> None:
    text = render_precheck_rag_agent_demo(
        run_precheck_rag_agent_demo(FIXTURE_PATH)
    )

    assert "RAG 单问" in text
    assert "Agent 整体任务" in text
    assert "171000分（1710.00元）" in text
    assert "28000分（280.00元）" in text
    assert "12" in text
    assert "多个合法候选" in text
    assert "正式提交：未执行；付款：未执行" in text

from app.services.investigation_decision import decide_continuation, derive_business_finding, evaluate_progress
from app.models.rag_tool import RagToolResult
from app.models.tool_execution import RagAskExecution
from app.services.investigation_evidence import build_evidence_links
from app.models.investigation import AskObservation
from app.services.investigation_summary import evaluate_observations
from app.models.tool_execution import DocumentListExecution

def test_terminal_error_takes_priority_over_budget() -> None:
    assert decide_continuation(
        pending=["优先规则"],
        attempts=2,
        max_attempts=2,
        terminal_tool_error=True,
        decision_rounds=0,
        max_decision_rounds=3,
    ) == (False, "tool_failed")


def test_completed_takes_priority_over_budget() -> None:
    assert decide_continuation(
        pending=[],
        attempts=2,
        max_attempts=2,
        terminal_tool_error=False,
        decision_rounds=0,
        max_decision_rounds=3,
    ) == (False, "completed")


def test_pending_question_stops_at_budget() -> None:
    assert decide_continuation(
        pending=["晚餐材料"],
        attempts=2,
        max_attempts=2,
        terminal_tool_error=False,
        decision_rounds=0,
        max_decision_rounds=3,
    ) == (False, "step_limit")


def test_pending_question_continues_with_budget() -> None:
    assert decide_continuation(
        pending=["晚餐材料"],
        attempts=1,
        max_attempts=2,
        terminal_tool_error=False,
        decision_rounds=0,
        max_decision_rounds=3,
    ) == (True, None)


def test_derive_business_finding_with_status_and_pending_() -> None:
    assert derive_business_finding(["conflict"], ["优先规则"]) == "conflict_needs_review"
    assert derive_business_finding([], ["调休期限"]) == "unknown"
    assert derive_business_finding(["answered"], ["晚餐材料"]) == "unresolved"
    assert derive_business_finding(["refused"], []) == "insufficient_evidence"
    assert derive_business_finding(["answered"], []) == "answered"


def test_get_answer_decide_to_stop() -> None:
    executions= RagAskExecution(
        attempts=1,
        result=RagToolResult(
                status="answered",
                answer="年假有5天",
                citations=[{
                    "evidence_rank": 1,
                    "source_filename": "DOC-001.md",
                    "page_number": None,
                    "chunk_id": "DOC-001-o1",
                    "snippet": "工作满3年后员工享有5天年假。",
                        }],
                detail=None,
        ),
        error=None,
        )
    assert evaluate_progress(
        executions= [executions],
        pending=[],
        max_attempts=2,
        terminal_tool_error=False,
        decision_rounds=0,
        max_decision_rounds=3,
    ) == {
        "attempts": 1,
        "business_finding": "answered",
        "should_continue": False,
        "stop_reason": "completed",
    }


def test_conflict_finding_survives_later_timeout() -> None:
    conflict = RagToolResult(
        status="conflict",
        answer=None,
        citations=[
            {
                "evidence_rank": 1,
                "source_filename": "DOC-011.md",
                "page_number": None,
                "chunk_id": "chunk-011-0",
                "snippet": "晚餐上限为40元",
            },
            {
                "evidence_rank": 2,
                "source_filename": "DOC-012.md",
                "page_number": None,
                "chunk_id": "chunk-012-0",
                "snippet": "晚餐上限为30元",
            },
        ],
        detail="两份制度上限不同，尚未找到优先规则",
    )
    executions = [
        RagAskExecution(
            attempts=1,
            result=conflict,
            error=None,
        ),
        RagAskExecution(
            attempts=1,
            result=None,
            error="timeout",
        ),
    ]

    assert evaluate_progress(
        executions=executions,
        pending=["优先规则"],
        max_attempts=2,
        terminal_tool_error=True,
        decision_rounds=0,
        max_decision_rounds=3,
    ) == {
        "attempts": 2,
        "business_finding": "conflict_needs_review",
        "should_continue": False,
        "stop_reason": "tool_failed",
    }


def test_rank_link_question()-> None:
    observation_A = AskObservation(
        subquestion="调休条件",
        question="经批准加班8小时后，能申请调休吗？",
        execution=RagAskExecution(
            attempts=1,
            result=RagToolResult(
                status="answered",
                answer="经批准加班可申请调休，需保留加班审批记录。",
                citations=[
                    {
                        "evidence_rank": 1,
                        "source_filename": "DOC-011.md",
                        "page_number": None,
                        "chunk_id": "chunk-011-0",
                        "snippet": "经批准加班可申请调休；调休和晚餐报销均需保留加班审批记录。",
                    },
                ],
                detail=None,
            ),
            error=None,
        ),
    )

    observation_B = AskObservation(
        subquestion="晚餐材料",
        question="申请加班晚餐报销需要哪些材料？",
        execution=RagAskExecution(
            attempts=1,
            result=RagToolResult(
                status="answered",
                answer="需提供加班审批记录和合规发票。",
                citations=[
                    {
                        "evidence_rank": 7,
                        "source_filename": "DOC-011.md",
                        "page_number": None,
                        "chunk_id": "chunk-011-0",
                        "snippet": "经批准加班可申请调休；调休和晚餐报销均需保留加班审批记录。",
                    },
                    {
                        "evidence_rank": 2,
                        "source_filename": "DOC-012.md",
                        "page_number": None,
                        "chunk_id": "chunk-012-0",
                        "snippet": "晚餐报销还需合规发票",
                    },
                ],
                detail=None,
            ),
            error=None,
        ),
    )
    merged, links = build_evidence_links(observations=[observation_A, observation_B])
    assert [c.evidence_rank for c in merged] == [1, 2]
    assert links == {
        "调休条件": [1],
        "晚餐材料": [1, 2],
    }


def test_evaluation_observation()-> None:
    observation_A = AskObservation(
        subquestion="调休条件",
        question="经批准加班8小时后，能申请调休吗？",
        execution=RagAskExecution(
            attempts=1,
            result=RagToolResult(
                status="answered",
                answer="经批准加班可申请调休，需保留加班审批记录。",
                citations=[
                    {
                        "evidence_rank": 1,
                        "source_filename": "DOC-011.md",
                        "page_number": None,
                        "chunk_id": "chunk-011-0",
                        "snippet": "经批准加班可申请调休；调休和晚餐报销均需保留加班审批记录。",
                    },
                ],
                detail=None,
            ),
            error=None,
        ),
    )

    observation_B = AskObservation(
        subquestion="晚餐材料",
        question="申请加班晚餐报销需要哪些材料？",
        execution=RagAskExecution(
            attempts=1,
            result=RagToolResult(
                status="answered",
                answer="需提供加班审批记录和合规发票。",
                citations=[
                    {
                        "evidence_rank": 7,
                        "source_filename": "DOC-011.md",
                        "page_number": None,
                        "chunk_id": "chunk-011-0",
                        "snippet": "经批准加班可申请调休；调休和晚餐报销均需保留加班审批记录。",
                    },
                    {
                        "evidence_rank": 2,
                        "source_filename": "DOC-012.md",
                        "page_number": None,
                        "chunk_id": "chunk-012-0",
                        "snippet": "晚餐报销还需合规发票",
                    },
                ],
                detail=None,
            ),
            error=None,
        ),
    )
    result = evaluate_observations(
        observations=[observation_A, observation_B],
        pending=[],
        max_attempts=2,
        terminal_tool_error=False,
        decision_rounds=0,
        max_decision_rounds=3,
    )

    partial = evaluate_observations(
        observations=[observation_A],
        pending=["晚餐材料"],
        max_attempts=2,
        terminal_tool_error=False,
        decision_rounds=0,
        max_decision_rounds=3,
    )

    assert partial["attempts"] == 1
    assert partial["business_finding"] == "unresolved"
    assert partial["should_continue"] is True
    assert partial["stop_reason"] is None
    assert partial["evidence_links"] == {"调休条件": [1]}

    assert result["attempts"] == 2
    assert result["business_finding"] == "answered"
    assert result["should_continue"] is False
    assert result["stop_reason"] == "completed"
    assert [citation.evidence_rank for citation in result["citations"]] == [1, 2]
    assert result["evidence_links"] == {
        "调休条件": [1],
        "晚餐材料": [1, 2],
    }


def test_conflict_finding_survives_later_timeout_in_evaluate_obervations() -> None:
    conflict = RagToolResult(
        status="conflict",
        answer=None,
        citations=[
            {
                "evidence_rank": 1,
                "source_filename": "DOC-011.md",
                "page_number": None,
                "chunk_id": "chunk-011-0",
                "snippet": "晚餐上限为40元",
            },
            {
                "evidence_rank": 2,
                "source_filename": "DOC-012.md",
                "page_number": None,
                "chunk_id": "chunk-012-0",
                "snippet": "晚餐上限为30元",
            },
        ],
        detail="两份制度上限不同，尚未找到优先规则",
    )
    executions = [
        RagAskExecution(
            attempts=1,
            result=conflict,
            error=None,
        ),
        RagAskExecution(
            attempts=1,
            result=None,
            error="timeout",
        ),
    ]
    observations = [
        AskObservation(
            subquestion="晚餐额度",
            question="加班晚餐报销上限是多少？",
            execution=executions[0],  # 查到两份冲突证据
        ),
        AskObservation(
            subquestion="优先规则",
            question="两份制度冲突时哪一份优先？",
            execution=executions[1],  # 这次超时
        ),
    ]
    result = evaluate_observations(
        observations=observations,
        pending=["优先规则"],
        max_attempts=2,
        terminal_tool_error=True,
        decision_rounds=0,
        max_decision_rounds=3,
    )
    assert result["attempts"] == 2
    assert result["business_finding"] == "conflict_needs_review"
    assert result["should_continue"] is False
    assert result["stop_reason"] == "tool_failed"

    assert [citation.evidence_rank for citation in result["citations"]] == [1, 2]
    assert result["evidence_links"] == {
        "晚餐额度": [1, 2]
    }


def test_refusals_with_pending_mean_insufficient_evidence() -> None:
    assert derive_business_finding(
        ["refused", "refused"],
        ["病假工资"],
    ) == "insufficient_evidence"

    assert derive_business_finding(
        ["answered", "refused"],
        ["病假工资"],
    ) == "unresolved"


def test_different_decision_between_insufficient_and_continue_search():
    refused1 = RagToolResult(
        status="refused",
        answer=None,
        citations=[],
        detail="资料未给出计算规则。",
    )
    refused2 = RagToolResult(
        status="refused",
        answer=None,
        citations=[
            {
                "evidence_rank": 1,
                "source_filename": "DOC-012.md",
                "page_number": None,
                "chunk_id": "chunk-012-0",
                "snippet": "病假需提交医疗证明",
            },

        ],
        detail="该片段没有工资比例",
    )

    executions = [
        RagAskExecution(
            attempts=1,
            result=refused1,
            error=None,
        ),
        RagAskExecution(
            attempts=1,
            result=refused2,
            error=None,
        ),
    ]

    observations_1 = AskObservation(
        subquestion="病假工资",
        question="病假工资如何计算？",
        execution=executions[0],
    )
    observations_2 = AskObservation(
        subquestion="病假工资",
        question="制度是否规定病假期间的工资支付比例？",
        execution=executions[1],
    )
    result_1 = evaluate_observations(
        [observations_1],
        pending=["病假工资"],
        max_attempts=2,
        terminal_tool_error=False,
        decision_rounds=0,
        max_decision_rounds=3,
    )
    result_2 = evaluate_observations(
        [observations_1, observations_2],
        pending=["病假工资"],
        max_attempts=2,
        terminal_tool_error=False,
        decision_rounds=0,
        max_decision_rounds=3,
    )
    assert result_1["attempts"] == 1
    assert result_1["business_finding"] == "insufficient_evidence"
    assert result_1["should_continue"] == True
    assert result_1["stop_reason"] is None
    assert result_1["evidence_links"] == {"病假工资": []}
    assert result_2["attempts"] == 2
    assert result_2["business_finding"] == "insufficient_evidence"
    assert result_2["should_continue"] == False
    assert result_2["stop_reason"] == "step_limit"
    assert [c.evidence_rank for c in result_2["citations"]] == [1]
    assert result_2["evidence_links"] == {"病假工资": [1]}

    list_execution = DocumentListExecution(
        attempts=1,
        result=[],
        error=None,
    )

    with_list = evaluate_observations(
        observations=[observations_1],
        pending=["病假工资"],
        max_attempts=2,
        terminal_tool_error=False,
        list_executions=[list_execution],
        decision_rounds=0,
        max_decision_rounds=3,
    )

    assert with_list["attempts"] == 2
    assert with_list["business_finding"] == "insufficient_evidence"
    assert with_list["should_continue"] is False
    assert with_list["stop_reason"] == "step_limit"


def test_check_only_for_conflict_and_stop_when_completed():
    conflict = RagToolResult(
        status="conflict",
        answer=None,
        citations=[
            {
                "evidence_rank": 1,
                "source_filename": "DOC-011.md",
                "page_number": None,
                "chunk_id": "chunk-011-0",
                "snippet": "晚餐上限为40元",
            },
            {
                "evidence_rank": 2,
                "source_filename": "DOC-012.md",
                "page_number": None,
                "chunk_id": "chunk-012-0",
                "snippet": "晚餐上限为30元",
            },
        ],
        detail="两份制度上限不同，尚未找到优先规则",
    )
    executions = [
            RagAskExecution(
                attempts=1,
                result=conflict,
                error=None,
            )]
    observations = AskObservation(
            subquestion="晚餐额度",
            question="加班晚餐报销上限是多少？",
            execution=executions[0],  # 查到两份冲突证据
        )
    check_only = evaluate_observations(
        observations=[observations],
        pending=[],
        max_attempts=2,
        terminal_tool_error=False,
        decision_rounds=0,
        max_decision_rounds=3,
    )
    assert check_only["attempts"] == 1
    assert check_only["business_finding"] == "conflict_needs_review"
    assert check_only["should_continue"] == False
    assert check_only["stop_reason"] == "completed"
    assert check_only["evidence_links"] == {"晚餐额度": [1, 2]}


def test_pending_question_stops_at_decision_limit() -> None:
    assert decide_continuation(
        pending=["晚餐材料"],
        attempts=0,
        max_attempts=5,
        terminal_tool_error=False,
        decision_rounds=3,
        max_decision_rounds=3,
    ) == (False, "decision_limit")


def test_missing_user_fields_waits_for_user_at_decision_limit() -> None:
    assert decide_continuation(
        pending=["审批状态", "加班结束时间"],
        missing_user_fields=["审批状态", "加班结束时间"],
        attempts=0,
        max_attempts=5,
        decision_rounds=1,
        max_decision_rounds=1,
        terminal_tool_error=False,
    ) == (False, "awaiting_user_input")

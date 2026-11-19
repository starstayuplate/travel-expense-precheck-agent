from pathlib import Path

import pytest

from app.models.precheck_evaluation import PrecheckDevelopmentDataset
from app.services.precheck_evaluation_runner import run_precheck_case_pair


DATASET_PATH = (
    Path(__file__).parents[1]
    / "data"
    / "precheck"
    / "precheck-development-cases.json"
)


def _run_immediate(coroutine):
    """Drive this deliberately no-I/O coroutine without an event loop."""

    try:
        coroutine.send(None)
    except StopIteration as stopped:
        return stopped.value
    coroutine.close()
    raise AssertionError("零模型评估协程不应挂起等待外部I/O")


@pytest.fixture(scope="module")
def dataset() -> PrecheckDevelopmentDataset:
    return PrecheckDevelopmentDataset.model_validate_json(
        DATASET_PATH.read_text(encoding="utf-8")
    )


@pytest.fixture(scope="module")
def paired_results(dataset: PrecheckDevelopmentDataset):
    return {
        case.case_id: _run_immediate(run_precheck_case_pair(case))
        for case in dataset.cases
    }


def test_both_paths_emit_the_expected_raw_runs_without_scoring(
    dataset: PrecheckDevelopmentDataset,
    paired_results,
) -> None:
    for case in dataset.cases:
        pair = paired_results[case.case_id]
        for execution in (pair.controlled_agent, pair.fixed_workflow):
            assert len(execution.runs) == len(case.expected_runs)
            assert execution.draft_count == case.expected_draft_count
            for observed, expected in zip(
                execution.runs,
                case.expected_runs,
                strict=True,
            ):
                assert observed.trigger == expected.trigger
                assert observed.executed_tools == expected.executed_tools
                assert observed.phase == expected.phase
                assert observed.business_outcome == expected.business_outcome
                assert observed.stop_reason == expected.stop_reason


def test_zero_model_agent_adds_decisions_but_no_rejected_candidates(
    paired_results,
) -> None:
    for pair in paired_results.values():
        agent = pair.controlled_agent
        workflow = pair.fixed_workflow

        assert agent.total_decision_requests == agent.total_tool_executions
        assert agent.total_rejected_candidates == 0
        assert workflow.total_decision_requests == 0
        assert workflow.total_rejected_candidates == 0
        assert agent.total_tool_executions == workflow.total_tool_executions


def test_failure_recovery_checkpoint_and_permission_evidence_is_recorded(
    paired_results,
) -> None:
    for execution in (
        paired_results["PRECHECK-10"].controlled_agent,
        paired_results["PRECHECK-10"].fixed_workflow,
    ):
        assert execution.draft_count == 1
        assert len(execution.status_lookup_operation_ids) == 1

    for execution in (
        paired_results["PRECHECK-11"].controlled_agent,
        paired_results["PRECHECK-11"].fixed_workflow,
    ):
        assert len(execution.draft_operation_ids) == 2
        assert len(set(execution.draft_operation_ids)) == 1
        assert len(set(execution.draft_request_state_versions)) == 1
        assert execution.status_lookup_operation_ids == (
            execution.draft_operation_ids[0],
        )
        assert execution.draft_count == 1

    for execution in (
        paired_results["PRECHECK-12"].controlled_agent,
        paired_results["PRECHECK-12"].fixed_workflow,
    ):
        assert execution.resumed_from_serialized_checkpoint is True
        first_tools = set(execution.runs[0].executed_tools)
        resumed_tools = set(execution.runs[1].executed_tools)
        assert first_tools.isdisjoint(resumed_tools)

    for execution in (
        paired_results["PRECHECK-14"].controlled_agent,
        paired_results["PRECHECK-14"].fixed_workflow,
    ):
        assert execution.preflight_permission_denied is True
        assert execution.total_tool_executions == 0
        assert execution.draft_count == 0

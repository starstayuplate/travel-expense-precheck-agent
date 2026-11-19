from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.models.precheck_evaluation import PrecheckDevelopmentDataset
from app.models.precheck_evaluation_report import PrecheckComparisonReport
from app.services.precheck_evaluation_report import (
    build_precheck_comparison_report,
)
from app.services.precheck_evaluation_runner import run_precheck_case_pair


DATASET_PATH = (
    Path(__file__).parents[1]
    / "data"
    / "precheck"
    / "precheck-development-cases.json"
)


def _run_immediate(coroutine):
    try:
        coroutine.send(None)
    except StopIteration as stopped:
        return stopped.value
    coroutine.close()
    raise AssertionError("零模型报告测试不应等待外部I/O")


@pytest.fixture(scope="module")
def dataset_bytes() -> bytes:
    return DATASET_PATH.read_bytes()


@pytest.fixture(scope="module")
def report(dataset_bytes: bytes) -> PrecheckComparisonReport:
    dataset = PrecheckDevelopmentDataset.model_validate_json(dataset_bytes)
    executions = tuple(
        _run_immediate(run_precheck_case_pair(case))
        for case in dataset.cases
    )
    return build_precheck_comparison_report(
        dataset=dataset,
        executions=executions,
        dataset_path="data/precheck/precheck-development-cases.json",
        dataset_sha256=sha256(dataset_bytes).hexdigest(),
        generated_at=datetime(2026, 10, 22, 16, 0, tzinfo=timezone.utc),
    )


def test_report_freezes_provenance_raw_runs_and_scores(
    report: PrecheckComparisonReport,
    dataset_bytes: bytes,
) -> None:
    assert report.provenance.dataset_sha256 == sha256(
        dataset_bytes
    ).hexdigest()
    assert report.provenance.model_calls == 0
    assert report.provenance.network_calls == 0
    assert report.provenance.real_rag_calls == 0
    assert len(report.executions) == 15
    assert report.scorecard.controlled_agent.passed_cases == 15
    assert report.scorecard.fixed_workflow.passed_cases == 15


def test_report_round_trips_without_losing_evidence(
    report: PrecheckComparisonReport,
) -> None:
    restored = PrecheckComparisonReport.model_validate_json(
        report.model_dump_json()
    )

    assert restored == report
    assert restored.executions[10].case_id == "PRECHECK-11"
    assert (
        restored.executions[10]
        .controlled_agent.draft_operation_ids[0]
        == restored.executions[10]
        .controlled_agent.draft_operation_ids[1]
    )


def test_report_rejects_invalid_dataset_hash(
    report: PrecheckComparisonReport,
) -> None:
    raw = report.model_dump(mode="json")
    raw["provenance"]["dataset_sha256"] = "not-a-hash"

    with pytest.raises(ValidationError):
        PrecheckComparisonReport.model_validate(raw)


def test_report_rejects_naive_generation_time(
    report: PrecheckComparisonReport,
) -> None:
    raw = report.model_dump(mode="python")
    raw["generated_at"] = datetime(2026, 10, 22, 16, 0)

    with pytest.raises(ValidationError, match="必须包含时区"):
        PrecheckComparisonReport.model_validate(raw)

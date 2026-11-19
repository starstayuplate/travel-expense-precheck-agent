"""Build a frozen Precheck comparison report from already collected evidence."""

from collections.abc import Sequence
from datetime import datetime

from app.models.precheck_evaluation import PrecheckDevelopmentDataset
from app.models.precheck_evaluation_report import (
    PrecheckComparisonReport,
    PrecheckReportProvenance,
)
from app.models.precheck_evaluation_run import PrecheckPairedExecution
from app.services.precheck_evaluation_scorer import (
    score_precheck_development_set,
)


def build_precheck_comparison_report(
    *,
    dataset: PrecheckDevelopmentDataset,
    executions: Sequence[PrecheckPairedExecution],
    dataset_path: str,
    dataset_sha256: str,
    generated_at: datetime,
    report_id: str = "precheck-zero-model-comparison-01",
) -> PrecheckComparisonReport:
    """Combine provenance, raw paired runs, and deterministic scores."""

    scorecard = score_precheck_development_set(dataset, executions)
    return PrecheckComparisonReport(
        report_id=report_id,
        generated_at=generated_at,
        provenance=PrecheckReportProvenance(
            dataset_path=dataset_path,
            dataset_sha256=dataset_sha256,
            dataset_version=dataset.dataset_version,
        ),
        executions=tuple(executions),
        scorecard=scorecard,
    )

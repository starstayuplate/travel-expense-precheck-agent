from app.models.investigation import AskObservation
from app.services.investigation_decision import evaluate_progress
from app.models.tool_execution import DocumentListExecution
from app.models.rag_api import RagDocumentMetadataRecord
from app.models.rag_tool import Citation
from app.services.investigation_evidence import (
    build_evidence_layers,
    build_evidence_links,
)


def evaluate_observations(
    observations: list[AskObservation],
    pending: list[str],
    max_attempts: int,
    terminal_tool_error: bool,
    decision_rounds: int,
    max_decision_rounds: int,
    list_executions: (
        list[DocumentListExecution] | None
    ) = None,
    metadata_records: (
        list[RagDocumentMetadataRecord] | None
    ) = None,
    semantically_supported_citations: (
        list[Citation] | None
    ) = None,
):
    executions = []
    for observation in observations:
        executions.append(observation.execution)
    process = evaluate_progress(executions=executions,
            pending=pending,
            max_attempts=max_attempts,
            terminal_tool_error=terminal_tool_error,
            list_executions=list_executions,
            decision_rounds=decision_rounds,
            max_decision_rounds=max_decision_rounds,
    )
    merged, links = build_evidence_links(observations=observations)
    layers = build_evidence_layers(
        observations=observations,
        metadata_records=metadata_records,
        semantically_supported_citations=(
            semantically_supported_citations
        ),
    )

    return {
            **process,
            "citations": merged,
            "evidence_links": links,
            "raw_citations": layers.raw_citations,
            "verified_citations": layers.verified_citations,
            "supporting_citations": (
                layers.supporting_citations
            ),
        }
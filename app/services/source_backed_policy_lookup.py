"""Govern source-corpus HTTP evidence before exposing structured rules."""

from __future__ import annotations

import asyncio
from json import JSONDecodeError
from collections.abc import Callable
from typing import Literal

import httpx
from pydantic import ValidationError

from app.clients.source_policy_rag_client import SourcePolicyRagClient
from app.models.rag_api import PolicyStatus, RagDocumentMetadataRecord
from app.models.source_backed_policy_lookup import (
    PolicyLookupReason,
    SourceBackedPolicyLookupRequest,
    SourceBackedPolicyLookupResult,
    SourceRetrievalEvidence,
    SourceRetrievalResponse,
)
from app.models.source_backed_rule_catalog import (
    CatalogSourceRecord,
    SourceBackedRuleCatalog,
)


async def run_source_backed_policy_lookup(
    *,
    client: SourcePolicyRagClient,
    request: SourceBackedPolicyLookupRequest,
    catalog: SourceBackedRuleCatalog,
    execution_profile: Literal[
        "strict_governed",
        "reviewed_demo",
    ] = "strict_governed",
) -> SourceBackedPolicyLookupResult:
    """Retrieve evidence over HTTP, then apply every local safety boundary."""

    try:
        routed_document_ids = catalog.source_ids_for_rules(
            request.requested_rule_ids
        )
    except KeyError:
        return SourceBackedPolicyLookupResult(
            task_id=request.task_id,
            status="human_review_required",
            retrieval_status="no_evidence",
            question=request.question,
            retrieval_scope_document_ids=(),
            review_required_rule_ids=request.requested_rule_ids,
            reason_codes=("requested_rule_missing",),
        )

    if not routed_document_ids:
        return SourceBackedPolicyLookupResult(
            task_id=request.task_id,
            status="human_review_required",
            retrieval_status="no_evidence",
            question=request.question,
            retrieval_scope_document_ids=(),
            review_required_rule_ids=request.requested_rule_ids,
            reason_codes=("requested_rule_missing",),
        )

    routed_document_id_set = set(routed_document_ids)

    try:
        retrieval, metadata_records = await asyncio.gather(
            client.retrieve(
                session_id=request.session_id,
                question=request.question,
                allowed_document_ids=routed_document_id_set,
            ),
            client.list_document_metadata(),
        )
    except httpx.HTTPStatusError as error:
        reason: PolicyLookupReason = (
            "rag_timeout"
            if error.response.status_code == 504
            else "rag_http_error"
        )
        return _tool_error_result(
            request,
            reason=reason,
            detail=f"http_status_{error.response.status_code}",
            routed_document_ids=routed_document_ids,
        )
    except httpx.TimeoutException:
        return _tool_error_result(
            request,
            reason="rag_timeout",
            detail="timeout",
            routed_document_ids=routed_document_ids,
        )
    except httpx.RequestError:
        return _tool_error_result(
            request,
            reason="rag_connection_error",
            detail="connection_error",
            routed_document_ids=routed_document_ids,
        )
    except (ValidationError, JSONDecodeError, ValueError):
        return _tool_error_result(
            request,
            reason="rag_response_contract_error",
            detail="response_contract_error",
            routed_document_ids=routed_document_ids,
        )

    if retrieval.question != request.question:
        return _tool_error_result(
            request,
            reason="rag_response_contract_error",
            detail="question_echo_mismatch",
            routed_document_ids=routed_document_ids,
        )

    expected_scope = routed_document_id_set
    actual_scope = retrieval.trace.allowed_document_ids
    if actual_scope is None or set(actual_scope) != expected_scope:
        return _govern_retrieval(
            request=request,
            retrieval=retrieval,
            metadata_records=metadata_records,
            catalog=catalog,
            routed_document_ids=routed_document_ids,
            execution_profile=execution_profile,
            initial_reasons=("source_scope_mismatch",),
        )

    return _govern_retrieval(
        request=request,
        retrieval=retrieval,
        metadata_records=metadata_records,
        catalog=catalog,
        routed_document_ids=routed_document_ids,
        execution_profile=execution_profile,
    )


def _govern_retrieval(
    *,
    request: SourceBackedPolicyLookupRequest,
    retrieval: SourceRetrievalResponse,
    metadata_records: list[RagDocumentMetadataRecord],
    catalog: SourceBackedRuleCatalog,
    routed_document_ids: tuple[str, ...],
    execution_profile: Literal["strict_governed", "reviewed_demo"],
    initial_reasons: tuple[PolicyLookupReason, ...] = (),
) -> SourceBackedPolicyLookupResult:
    if retrieval.status == "no_evidence":
        if initial_reasons:
            return SourceBackedPolicyLookupResult(
                task_id=request.task_id,
                status="human_review_required",
                retrieval_status="no_evidence",
                question=request.question,
                retrieval_scope_document_ids=routed_document_ids,
                reason_codes=initial_reasons,
                review_required_rule_ids=request.requested_rule_ids,
            )
        return SourceBackedPolicyLookupResult(
            task_id=request.task_id,
            status="no_evidence",
            retrieval_status="no_evidence",
            question=request.question,
            retrieval_scope_document_ids=routed_document_ids,
            reason_codes=("rag_no_evidence",),
        )

    reasons: list[PolicyLookupReason] = list(initial_reasons)

    def add_reason(reason: PolicyLookupReason) -> None:
        if reason not in reasons:
            reasons.append(reason)

    allowed_source_ids = set(routed_document_ids)
    source_by_id = {item.source_id: item for item in catalog.sources}
    metadata_by_id = {item.document_id: item for item in metadata_records}
    if len(metadata_by_id) != len(metadata_records):
        add_reason("source_metadata_mismatch")

    relevant_metadata: list[RagDocumentMetadataRecord] = []
    seen_metadata_ids: set[str] = set()
    valid_evidence_source_ids: set[str] = set()
    for evidence in retrieval.evidence:
        if evidence.document_id not in allowed_source_ids:
            add_reason("source_outside_allowlist")
            continue

        catalog_source = source_by_id.get(evidence.document_id)
        metadata = metadata_by_id.get(evidence.document_id)
        if catalog_source is None or metadata is None:
            add_reason("source_metadata_missing")
            continue
        if metadata.document_id not in seen_metadata_ids:
            relevant_metadata.append(metadata)
            seen_metadata_ids.add(metadata.document_id)

        if not _metadata_matches_catalog(
            metadata=metadata,
            source=catalog_source,
            catalog=catalog,
            execution_profile=execution_profile,
        ):
            add_reason("source_metadata_mismatch")
            continue
        if not _evidence_matches_metadata(evidence, metadata):
            add_reason("source_metadata_mismatch")
            continue

        valid_evidence_source_ids.add(evidence.document_id)
        if execution_profile == "strict_governed":
            _add_policy_status_reason(metadata.status, add_reason)

    anchor_chunk_ids = set(retrieval.trace.anchor_chunk_ids)
    matched_evidence_ids: set[str] = set()
    for evidence in retrieval.evidence:
        if evidence.document_id not in valid_evidence_source_ids:
            continue
        returned_block_ids = set(evidence.source_block_ids)
        for fragment in catalog.evidence_fragments:
            if fragment.source_id != evidence.document_id:
                continue
            exact_chunk_retrieved = (
                fragment.chunk_id in anchor_chunk_ids
                or fragment.chunk_id == evidence.chunk_id
            )
            if fragment.block_id in returned_block_ids and exact_chunk_retrieved:
                matched_evidence_ids.add(fragment.evidence_id)

    if not matched_evidence_ids:
        add_reason("evidence_identity_not_catalogued")

    matched_rule_ids: list[str] = []
    executable_rule_ids: list[str] = []
    review_required_rule_ids: list[str] = []

    for rule_id in request.requested_rule_ids:
        try:
            rule = catalog.rule_by_id(rule_id)
        except KeyError:
            add_reason("requested_rule_missing")
            review_required_rule_ids.append(rule_id)
            continue

        if not set(rule.evidence_ids).issubset(matched_evidence_ids):
            add_reason("rule_evidence_not_retrieved")
            review_required_rule_ids.append(rule_id)
            continue

        matched_rule_ids.append(rule_id)
        if not catalog.automatic_execution_allowed(rule_id):
            add_reason("rule_not_execution_approved")
            review_required_rule_ids.append(rule_id)
            continue
        executable_rule_ids.append(rule_id)

    fatal_governance_reasons = {
        "source_outside_allowlist",
        "source_metadata_missing",
        "source_metadata_mismatch",
        "source_scope_mismatch",
    }
    if fatal_governance_reasons.intersection(reasons):
        executable_rule_ids.clear()
        review_required_rule_ids = list(request.requested_rule_ids)

    if executable_rule_ids and not review_required_rule_ids and not reasons:
        status = "rules_ready"
    else:
        status = "human_review_required"

    return SourceBackedPolicyLookupResult(
        task_id=request.task_id,
        status=status,
        retrieval_status="evidence_retrieved",
        question=request.question,
        retrieval_scope_document_ids=routed_document_ids,
        evidence=retrieval.evidence,
        relevant_metadata=tuple(relevant_metadata),
        matched_evidence_ids=tuple(sorted(matched_evidence_ids)),
        matched_rule_ids=tuple(matched_rule_ids),
        executable_rule_ids=tuple(executable_rule_ids),
        review_required_rule_ids=tuple(
            dict.fromkeys(review_required_rule_ids)
        ),
        reason_codes=tuple(reasons),
    )


def _metadata_matches_catalog(
    *,
    metadata: RagDocumentMetadataRecord,
    source: CatalogSourceRecord,
    catalog: SourceBackedRuleCatalog,
    execution_profile: Literal["strict_governed", "reviewed_demo"],
) -> bool:
    identity_matches = all(
        (
            metadata.source_filename == f"{source.source_id}.md",
            metadata.content_hash == source.input_sha256,
            metadata.version == catalog.corpus_version,
            metadata.effective_date == source.effective_date,
            metadata.metadata_source == "corpus_manifest",
            metadata.source_title == source.title,
            metadata.source_url == source.url,
            metadata.snapshot_at_utc == catalog.collected_at_utc,
        )
    )
    if not identity_matches:
        return False
    if execution_profile == "reviewed_demo":
        return metadata.status in {"active", "validity_unknown"}
    return metadata.status == _expected_api_status(source)


def _evidence_matches_metadata(
    evidence: SourceRetrievalEvidence,
    metadata: RagDocumentMetadataRecord,
) -> bool:
    return all(
        (
            evidence.source_filename == metadata.source_filename,
            evidence.source_title == metadata.source_title,
            evidence.source_url == metadata.source_url,
            evidence.policy_status == metadata.status,
            evidence.snapshot_at_utc == metadata.snapshot_at_utc,
        )
    )


def _expected_api_status(source: CatalogSourceRecord) -> PolicyStatus:
    if source.policy_status == "declared_active":
        return "active"
    if source.policy_status in {
        "historical_2022_not_current",
        "historical_guidance_before_2025_change",
    }:
        return "historical"
    return "validity_unknown"


def _add_policy_status_reason(
    status: PolicyStatus | None,
    add_reason: Callable[[PolicyLookupReason], None],
) -> None:
    if status == "validity_unknown":
        add_reason("source_validity_unknown")
    elif status == "historical":
        add_reason("source_historical")
    elif status != "active":
        add_reason("source_not_active")


def _tool_error_result(
    request: SourceBackedPolicyLookupRequest,
    *,
    reason: PolicyLookupReason,
    detail: str,
    routed_document_ids: tuple[str, ...],
) -> SourceBackedPolicyLookupResult:
    return SourceBackedPolicyLookupResult(
        task_id=request.task_id,
        status="tool_error",
        retrieval_status="tool_error",
        question=request.question,
        retrieval_scope_document_ids=routed_document_ids,
        reason_codes=(reason,),
        tool_error=detail,
    )

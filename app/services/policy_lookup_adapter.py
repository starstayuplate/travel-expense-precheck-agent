"""Turn governed RAG evidence into catalog-backed executable rules."""

from app.models.policy_lookup import (
    PolicyLookupRequest,
    PolicyLookupResult,
    ReviewedPolicyCatalog,
)
from app.services.citation_merge import citation_identity
from app.services.evidence_governance import govern_rag_evidence


def adapt_policy_lookup(
    request: PolicyLookupRequest,
    *,
    catalog: ReviewedPolicyCatalog,
) -> PolicyLookupResult:
    governed = govern_rag_evidence(
        result=request.rag_result,
        metadata_records=list(request.metadata_records),
        semantically_supported_citations=list(
            request.semantically_supported_citations
        ),
        as_of=request.as_of,
    )
    common = {
        "task_id": request.task_id,
        "explanation_status": request.rag_result.status,
        "answer_for_user": request.rag_result.answer,
        "detail_for_user": request.rag_result.detail,
        "raw_citations": tuple(governed.raw_citations),
        "supporting_citations": tuple(governed.supporting_citations),
    }

    if not request.execution_rules_requested:
        return PolicyLookupResult(
            **common,
            execution_status="not_requested",
        )

    if governed.business_finding == "insufficient_evidence":
        return PolicyLookupResult(
            **common,
            execution_status="insufficient_evidence",
        )
    if governed.business_finding == "conflict_needs_review":
        return PolicyLookupResult(
            **common,
            execution_status="conflict_needs_review",
        )

    supporting_identities = {
        citation_identity(citation)
        for citation in governed.supporting_citations
    }
    material_rules = tuple(
        rule
        for rule in catalog.material_rules
        if citation_identity(rule.citation) in supporting_identities
    )
    numeric_candidates = tuple(
        rule
        for rule in catalog.numeric_rules
        if citation_identity(rule.citation) in supporting_identities
        and rule.category in request.required_expense_categories
    )

    if request.require_material_rules and not material_rules:
        return PolicyLookupResult(
            **common,
            execution_status="insufficient_evidence",
        )

    selected_numeric_rules = []
    for category in request.required_expense_categories:
        matches = [
            rule
            for rule in numeric_candidates
            if rule.category == category
        ]
        if not matches:
            return PolicyLookupResult(
                **common,
                execution_status="insufficient_evidence",
            )
        if len(matches) > 1:
            return PolicyLookupResult(
                **common,
                execution_status="conflict_needs_review",
            )
        selected_numeric_rules.append(matches[0])

    return PolicyLookupResult(
        **common,
        execution_status="verified",
        material_rules=(material_rules if request.require_material_rules else ()),
        numeric_rules=tuple(selected_numeric_rules),
    )

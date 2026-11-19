"""Precheck deterministic material checker with no model dependency."""

from collections import defaultdict
from hashlib import sha256
import json

from app.models.material_check import (
    MaterialCheckRequest,
    MaterialCheckResult,
    MaterialCheckStatus,
    MaterialCode,
    MaterialRequirementCheck,
    RequirementStatus,
)
from app.models.rag_tool import Citation


MATERIAL_CODE_ORDER: tuple[MaterialCode, ...] = (
    "transport_ticket",
    "lodging_invoice",
    "prior_approval",
    "payment_record",
    "rental_contract",
    "travel_itinerary",
)


def _canonical_check_id(request: MaterialCheckRequest) -> str:
    """Build a stable ID while deliberately excluding untrusted note text."""

    payload = {
        "task_id": request.task_id,
        "rules": sorted(
            (
                {
                    "rule_id": rule.rule_id,
                    "required_material_codes": sorted(
                        rule.required_material_codes
                    ),
                    "citation": rule.citation.model_dump(mode="json"),
                }
                for rule in request.verified_rules
            ),
            key=lambda item: item["rule_id"],
        ),
        "materials": sorted(
            (
                {
                    "material_id": material.material_id,
                    "material_code": material.material_code,
                    "verification_status": material.verification_status,
                }
                for material in request.provided_materials
            ),
            key=lambda item: item["material_id"],
        ),
    }
    digest = sha256(
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return f"material-check-{digest[:20]}"


def _deduplicate_citations(
    citations: list[Citation],
) -> tuple[Citation, ...]:
    unique: dict[tuple[str | None, str], Citation] = {}
    for citation in citations:
        unique[(citation.document_id, citation.chunk_id)] = citation
    return tuple(unique.values())


def check_materials(
    request: MaterialCheckRequest,
) -> MaterialCheckResult:
    """Compare structured materials with reviewed, cited requirements."""

    rule_ids_by_code: dict[MaterialCode, list[str]] = defaultdict(list)
    citations_by_code: dict[MaterialCode, list[Citation]] = defaultdict(list)
    for rule in request.verified_rules:
        for code in rule.required_material_codes:
            rule_ids_by_code[code].append(rule.rule_id)
            citations_by_code[code].append(rule.citation)

    materials_by_code = defaultdict(list)
    for material in request.provided_materials:
        materials_by_code[material.material_code].append(material)

    requirements: list[MaterialRequirementCheck] = []
    required_codes = set(rule_ids_by_code)
    for code in MATERIAL_CODE_ORDER:
        if code not in required_codes:
            continue
        matching = materials_by_code.get(code, [])
        if any(
            item.verification_status == "verified" for item in matching
        ):
            status: RequirementStatus = "present"
        elif matching:
            status = "needs_review"
        else:
            status = "missing"
        requirements.append(
            MaterialRequirementCheck(
                material_code=code,
                status=status,
                source_rule_ids=tuple(rule_ids_by_code[code]),
                source_citations=_deduplicate_citations(
                    citations_by_code[code]
                ),
                provided_material_ids=tuple(
                    item.material_id for item in matching
                ),
            )
        )

    statuses = {item.status for item in requirements}
    overall: MaterialCheckStatus
    if "missing" in statuses:
        overall = "incomplete"
    elif "needs_review" in statuses:
        overall = "needs_review"
    else:
        overall = "complete"

    unexpected = tuple(
        code
        for code in MATERIAL_CODE_ORDER
        if code in materials_by_code and code not in required_codes
    )
    return MaterialCheckResult(
        check_id=_canonical_check_id(request),
        task_id=request.task_id,
        status=overall,
        requirements=tuple(requirements),
        unexpected_material_codes=unexpected,
    )


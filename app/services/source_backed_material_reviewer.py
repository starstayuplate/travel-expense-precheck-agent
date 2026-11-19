"""Build, execute, and validate bounded material-semantic reviews."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from hashlib import sha256
import json

from app.models.source_backed_material_check import (
    MaterialCheckIssue,
    SourceBackedMaterialCheckRequest,
    SourceBackedMaterialCheckResult,
)
from app.models.source_backed_material_review import (
    MaterialReviewCondition,
    MaterialReviewEvidence,
    MaterialReviewFinding,
    MaterialReviewMode,
    MaterialReviewProposal,
    SourceBackedMaterialReviewRequest,
    SourceBackedMaterialReviewResult,
)
from app.models.source_backed_precheck_input import TravelMaterialInput
from app.models.source_backed_rule_catalog import (
    MaterialRequirementRule,
    SourceBackedRuleCatalog,
)
from app.services.material_redaction import (
    SENSITIVE_KEY_FIELDS,
    redact_material_text,
)


class MaterialReviewProviderError(RuntimeError):
    """The semantic reviewer was unavailable or violated its contract."""


MaterialReviewRunner = Callable[
    [SourceBackedMaterialReviewRequest],
    Awaitable[MaterialReviewProposal],
]


def build_material_review_request(
    request: SourceBackedMaterialCheckRequest,
    structural_result: SourceBackedMaterialCheckResult,
    *,
    catalog: SourceBackedRuleCatalog,
) -> SourceBackedMaterialReviewRequest:
    """Reduce the reviewed catalog and user materials to one bounded task."""

    evaluation_by_rule = {
        item.rule_id: item for item in structural_result.evaluations
    }
    fragments = {
        item.evidence_id: item for item in catalog.evidence_fragments
    }
    conditions: list[MaterialReviewCondition] = []
    for rule_id in structural_result.evaluated_rule_ids:
        evaluation = evaluation_by_rule[rule_id]
        if not evaluation.triggered:
            continue
        rule = catalog.rule_by_id(rule_id)
        if not isinstance(rule, MaterialRequirementRule):
            continue
        policy_excerpt = "\n".join(
            fragments[evidence_id].source_text
            for evidence_id in rule.evidence_ids
        )[:1200]
        allowed_types = tuple(dict.fromkeys((*rule.required_all, *rule.required_any)))
        if rule.category == "lodging" and rule.trigger == "always":
            allowed_types = tuple(
                dict.fromkeys(
                    (
                        *allowed_types,
                        "lodging_itemized_bill",
                        "lodging_order",
                    )
                )
            )
        for index, material_type in enumerate(rule.required_all, start=1):
            conditions.append(
                MaterialReviewCondition(
                    condition_id=f"{rule.rule_id}:all:{index}",
                    rule_id=rule.rule_id,
                    kind="required_material",
                    expected_value=material_type,
                    allowed_material_types=(material_type,),
                    policy_excerpt=policy_excerpt,
                )
            )
        if rule.required_any:
            conditions.append(
                MaterialReviewCondition(
                    condition_id=f"{rule.rule_id}:any:1",
                    rule_id=rule.rule_id,
                    kind="required_any_material",
                    expected_value="|".join(rule.required_any),
                    allowed_material_types=rule.required_any,
                    policy_excerpt=policy_excerpt,
                )
            )
        for index, field_name in enumerate(rule.required_key_fields, start=1):
            conditions.append(
                MaterialReviewCondition(
                    condition_id=f"{rule.rule_id}:field:{index}",
                    rule_id=rule.rule_id,
                    kind="required_key_field",
                    expected_value=field_name,
                    allowed_material_types=allowed_types,
                    policy_excerpt=policy_excerpt,
                )
            )
        if rule.requires_user_explanation:
            conditions.append(
                MaterialReviewCondition(
                    condition_id=f"{rule.rule_id}:explanation:1",
                    rule_id=rule.rule_id,
                    kind="user_explanation",
                    expected_value="user_explanation",
                    allowed_material_types=allowed_types,
                    policy_excerpt=policy_excerpt,
                )
            )

    materials = tuple(
        MaterialReviewEvidence(
            material_id=material.material_id,
            material_type=material.material_type,
            evidence_text=_material_evidence_text(material),
        )
        for material in request.application.materials
        if material.work_item_id == request.work_item_id and material.present
    )
    return SourceBackedMaterialReviewRequest(
        task_id=request.task_id,
        work_item_id=request.work_item_id,
        category=structural_result.category,
        conditions=tuple(conditions),
        materials=materials,
    )


class DeterministicStructuredMaterialReviewer:
    """Reproducible baseline over host-parsed material types and key fields."""

    mode: MaterialReviewMode = "deterministic_structured"

    async def __call__(
        self,
        request: SourceBackedMaterialReviewRequest,
    ) -> MaterialReviewProposal:
        findings: list[MaterialReviewFinding] = []
        for condition in request.conditions:
            candidates = tuple(
                item
                for item in request.materials
                if (
                    not condition.allowed_material_types
                    or item.material_type in condition.allowed_material_types
                )
            )
            selected = _select_structured_evidence(condition, candidates)
            if selected is None:
                findings.append(
                    MaterialReviewFinding(
                        condition_id=condition.condition_id,
                        rule_id=condition.rule_id,
                        status="uncertain",
                        rationale="结构化材料中未找到足以支持该制度条件的字段。",
                    )
                )
                continue
            material, quote = selected
            findings.append(
                MaterialReviewFinding(
                    condition_id=condition.condition_id,
                    rule_id=condition.rule_id,
                    status="supported",
                    material_id=material.material_id,
                    evidence_quote=quote,
                    rationale="宿主解析的材料类型或关键字段支持该制度条件。",
                )
            )
        return MaterialReviewProposal(findings=tuple(findings))


async def run_material_review(
    request: SourceBackedMaterialReviewRequest,
    *,
    reviewer: MaterialReviewRunner,
    mode: MaterialReviewMode,
) -> SourceBackedMaterialReviewResult:
    """Run a reviewer and reject every result outside the host-owned scope."""

    if not request.conditions:
        return _result(request, mode=mode, findings=(), outcome="not_applicable")
    try:
        proposal = await reviewer(request)
    except MaterialReviewProviderError:
        raise
    except Exception as error:
        raise MaterialReviewProviderError("材料语义审查服务暂时不可用") from error
    findings = _validate_proposal(request, proposal)
    outcome = (
        "supported"
        if all(item.status == "supported" for item in findings)
        else "needs_review"
    )
    return _result(request, mode=mode, findings=findings, outcome=outcome)


def attach_material_review(
    structural_result: SourceBackedMaterialCheckResult,
    review: SourceBackedMaterialReviewResult,
) -> SourceBackedMaterialCheckResult:
    """Bind a guarded semantic review and fail closed on uncertain evidence."""

    updates: dict[str, object] = {"semantic_review": review}
    if review.outcome == "needs_review":
        updates.update(
            structural_status="needs_review",
            decision_status="human_review_required",
            materials_allow_draft_entry=False,
            issues=(
                *structural_result.issues,
                MaterialCheckIssue(
                    code="semantic_review_needs_review",
                    severity="human_review",
                    rule_id=next(
                        (
                            item.rule_id
                            for item in review.findings
                            if item.status != "supported"
                        ),
                        None,
                    ),
                    material_ids=tuple(
                        dict.fromkeys(
                            item.material_id
                            for item in review.findings
                            if item.material_id is not None
                        )
                    ),
                ),
            ),
        )
    payload = structural_result.model_dump(mode="json", exclude={"check_id"})
    payload.update(
        {
            key: (
                value.model_dump(mode="json")
                if isinstance(value, SourceBackedMaterialReviewResult)
                else [
                    item.model_dump(mode="json")
                    if isinstance(item, MaterialCheckIssue)
                    else item
                    for item in value
                ]
                if isinstance(value, tuple)
                else value
            )
            for key, value in updates.items()
        }
    )
    digest = sha256(
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    updates["check_id"] = f"source-material-check-{digest[:20]}"
    return SourceBackedMaterialCheckResult.model_validate(
        {
            **structural_result.model_dump(mode="python"),
            **updates,
        }
    )


def _validate_proposal(
    request: SourceBackedMaterialReviewRequest,
    proposal: MaterialReviewProposal,
) -> tuple[MaterialReviewFinding, ...]:
    expected = {item.condition_id: item for item in request.conditions}
    actual_ids = [item.condition_id for item in proposal.findings]
    if len(actual_ids) != len(set(actual_ids)) or set(actual_ids) != set(expected):
        raise MaterialReviewProviderError("材料审查没有逐条覆盖全部制度条件")
    materials = {item.material_id: item for item in request.materials}
    ordered: list[MaterialReviewFinding] = []
    by_condition = {item.condition_id: item for item in proposal.findings}
    for condition in request.conditions:
        finding = by_condition[condition.condition_id]
        if finding.rule_id != condition.rule_id:
            raise MaterialReviewProviderError("材料审查引用了条件之外的规则")
        if finding.material_id is not None:
            material = materials.get(finding.material_id)
            if material is None:
                raise MaterialReviewProviderError("材料审查引用了当前工作项之外的材料")
            if (
                condition.allowed_material_types
                and material.material_type not in condition.allowed_material_types
            ):
                raise MaterialReviewProviderError("材料审查引用了不匹配的材料类型")
            assert finding.evidence_quote is not None
            if finding.evidence_quote not in material.evidence_text:
                raise MaterialReviewProviderError("材料审查引文不是材料原文的连续片段")
        ordered.append(finding)
    return tuple(ordered)


def _select_structured_evidence(
    condition: MaterialReviewCondition,
    candidates: tuple[MaterialReviewEvidence, ...],
) -> tuple[MaterialReviewEvidence, str] | None:
    if not candidates:
        return None
    if condition.kind in {"required_material", "required_any_material"}:
        selected = candidates[0]
        return selected, f"material_type={selected.material_type}"
    if condition.kind == "required_key_field":
        marker = f"{condition.expected_value}="
        for material in candidates:
            start = material.evidence_text.find(marker)
            if start >= 0:
                end = material.evidence_text.find("；", start)
                if end < 0:
                    end = min(len(material.evidence_text), start + 320)
                return material, material.evidence_text[start:end]
        return None
    if condition.kind == "user_explanation":
        marker = "user_note="
        for material in candidates or ():
            start = material.evidence_text.find(marker)
            if start >= 0 and material.evidence_text[start + len(marker):].strip():
                end = material.evidence_text.find("；", start)
                if end < 0:
                    end = min(len(material.evidence_text), start + 320)
                return material, material.evidence_text[start:end]
    return None


def _material_evidence_text(material: TravelMaterialInput) -> str:
    parts = [f"material_type={material.material_type}"]
    if material.declaration_source == "document_ingestion":
        parts.extend(
            (
                "original_filename=[已脱敏文件名]",
                f"extraction_method={material.extraction_method}",
                f"ocr_confidence={material.ocr_confidence}",
                "invoice_verification_status="
                f"{material.invoice_verification_status}",
            )
        )
        if material.invoice_verification_provider:
            parts.append(
                "invoice_verification_provider="
                f"{material.invoice_verification_provider}"
            )
        if material.invoice_verification_reference:
            parts.append(
                "invoice_verification_reference="
                f"{material.invoice_verification_reference}"
            )
    parts.extend(
        f"{field.name}={field.value}"
        for field in material.key_fields
        if field.name not in SENSITIVE_KEY_FIELDS
    )
    if material.user_note and material.user_note.strip():
        parts.append(
            f"user_note={redact_material_text(material.user_note.strip())}"
        )
    if material.extracted_text and material.extracted_text.strip():
        parts.append(
            "extracted_text="
            f"{redact_material_text(material.extracted_text.strip())}"
        )
    return "；".join(parts)


def _result(
    request: SourceBackedMaterialReviewRequest,
    *,
    mode: MaterialReviewMode,
    findings: tuple[MaterialReviewFinding, ...],
    outcome: str,
) -> SourceBackedMaterialReviewResult:
    payload = {
        "task_id": request.task_id,
        "work_item_id": request.work_item_id,
        "mode": mode,
        "outcome": outcome,
        "findings": [item.model_dump(mode="json") for item in findings],
    }
    digest = sha256(
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return SourceBackedMaterialReviewResult(
        review_id=f"source-material-review-{digest[:20]}",
        task_id=request.task_id,
        work_item_id=request.work_item_id,
        category=request.category,
        mode=mode,
        outcome=outcome,
        findings=findings,
    )

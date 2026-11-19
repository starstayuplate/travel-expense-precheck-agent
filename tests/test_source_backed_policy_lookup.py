import asyncio
import json

import httpx

from app.clients.source_policy_rag_client import SourcePolicyRagClient
from app.models.source_backed_policy_lookup import (
    SourceBackedPolicyLookupRequest,
)
from app.models.source_backed_rule_catalog import SourceBackedRuleCatalog
from app.services.source_backed_policy_lookup import (
    run_source_backed_policy_lookup,
)
from app.services.source_backed_rule_catalog import (
    load_source_backed_rule_catalog,
)


TARGET_RULE_ID = "RULE-LODGING-OTHER-FUNDS-OTHER-CITIES"
SNAPSHOT = "2026-10-15T10:58:15.908510+00:00"
SOURCE_HASH = "87435115528c4cf4e6f670a9cced0e03f83d60471c7417914c4869636c976ba0"
SOURCE_TITLE = "住宿费标准表"
SOURCE_URL = "https://iaccounting.sysu.edu.cn/bxbd/9. 国内差旅费/3.2【标准】住宿费标准表.html?v=527"


def _request() -> SourceBackedPolicyLookupRequest:
    return SourceBackedPolicyLookupRequest(
        task_id="PRECHECK-source-policy",
        session_id="precheck-source-policy",
        question="武汉市使用其他经费出差，其他人员住宿费标准是多少？",
        requested_rule_ids=(TARGET_RULE_ID,),
    )


def _metadata(
    *,
    status: str = "validity_unknown",
    content_hash: str = SOURCE_HASH,
    effective_date: str | None = None,
) -> dict[str, object]:
    return {
        "document_id": "SYSU-006",
        "source_filename": "SYSU-006.md",
        "stored_filename": "SYSU-006.md",
        "content_hash": content_hash,
        "size_bytes": 4788,
        "policy_id": None,
        "version": "travel-policy-corpus",
        "status": status,
        "effective_date": effective_date,
        "metadata_source": "corpus_manifest",
        "source_title": SOURCE_TITLE,
        "source_url": SOURCE_URL,
        "snapshot_at_utc": SNAPSHOT,
    }


def _retrieval(
    *,
    allowed_document_ids: list[str],
    document_id: str = "SYSU-006",
    policy_status: str = "validity_unknown",
    anchor_chunk_ids: list[str] | None = None,
    source_block_ids: list[str] | None = None,
) -> dict[str, object]:
    return {
        "status": "evidence_retrieved",
        "question": _request().question,
        "generation_performed": False,
        "retrieval_mode": "controlled_hybrid",
        "evidence": [
            {
                "rank": 1,
                "score": 0.03,
                "document_id": document_id,
                "source_filename": f"{document_id}.md",
                "source_title": SOURCE_TITLE,
                "source_url": SOURCE_URL,
                "policy_status": policy_status,
                "snapshot_at_utc": SNAPSHOT,
                "page_number": None,
                "chunk_id": f"{document_id}-context-002-018",
                "source_block_ids": source_block_ids or ["B003", "B015"],
                "heading_path": [SOURCE_TITLE],
                "snippet": "分类：使用其他经费出差 | 城市：其他 | 其他人员：400 元/人·天",
            }
        ],
        "trace": {
            "allowed_document_ids": allowed_document_ids,
            "subqueries": [
                {
                    "query": _request().question,
                    "dense_chunk_ids": ["SYSU-006-B015-part-00"],
                    "bm25_chunk_ids": ["SYSU-006-B015-part-00"],
                    "fused_chunk_ids": ["SYSU-006-B015-part-00"],
                }
            ],
            "anchor_chunk_ids": (
                ["SYSU-006-B015-part-00"]
                if anchor_chunk_ids is None
                else anchor_chunk_ids
            ),
            "table_companion_chunk_ids": [],
            "enumerated_companion_chunk_ids": [],
            "context_pack_chunk_ids": [f"{document_id}-context-002-018"],
        },
    }


def _run_with_handler(
    handler: httpx.MockTransport,
    *,
    catalog: SourceBackedRuleCatalog | None = None,
    execution_profile: str = "strict_governed",
):
    async def exercise():
        async with httpx.AsyncClient(
            transport=handler,
            base_url="http://rag.test",
        ) as http_client:
            return await run_source_backed_policy_lookup(
                client=SourcePolicyRagClient(http_client),
                request=_request(),
                catalog=catalog or load_source_backed_rule_catalog(),
                execution_profile=execution_profile,
            )

    return asyncio.run(exercise())


def _normal_handler(
    *,
    retrieval_overrides: dict[str, object] | None = None,
    metadata_overrides: dict[str, object] | None = None,
) -> httpx.MockTransport:
    catalog = load_source_backed_rule_catalog()
    allowed = list(catalog.source_ids_for_rules((TARGET_RULE_ID,)))
    retrieval = _retrieval(allowed_document_ids=allowed)
    if retrieval_overrides:
        retrieval.update(retrieval_overrides)
    metadata = _metadata()
    if metadata_overrides:
        metadata.update(metadata_overrides)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/chat":
            body = json.loads(request.content)
            assert set(body["allowed_document_ids"]) == set(allowed)
            assert body["question"] == _request().question
            return httpx.Response(200, json=retrieval)
        if request.url.path == "/documents/metadata":
            return httpx.Response(200, json=[metadata])
        raise AssertionError(f"unexpected path: {request.url.path}")

    return httpx.MockTransport(handler)


def test_real_snapshot_evidence_matches_rule_but_requires_human_review() -> None:
    result = _run_with_handler(_normal_handler())

    assert result.status == "human_review_required"
    assert result.retrieval_status == "evidence_retrieved"
    assert result.retrieval_scope_document_ids == ("SYSU-006",)
    assert result.matched_evidence_ids == ("SYSU-006:B015",)
    assert result.matched_rule_ids == (TARGET_RULE_ID,)
    assert result.executable_rule_ids == ()
    assert result.review_required_rule_ids == (TARGET_RULE_ID,)
    assert "source_validity_unknown" in result.reason_codes
    assert "rule_not_execution_approved" in result.reason_codes
    assert result.generation_performed is False


def test_context_block_without_exact_anchor_does_not_unlock_rule() -> None:
    catalog = load_source_backed_rule_catalog()
    retrieval = _retrieval(
        allowed_document_ids=list(
            catalog.source_ids_for_rules((TARGET_RULE_ID,))
        ),
        anchor_chunk_ids=["SYSU-006-B009-part-00"],
    )
    handler = _normal_handler(retrieval_overrides={
        "trace": retrieval["trace"],
    })

    result = _run_with_handler(handler)

    assert result.matched_evidence_ids == ()
    assert result.matched_rule_ids == ()
    assert "evidence_identity_not_catalogued" in result.reason_codes
    assert "rule_evidence_not_retrieved" in result.reason_codes


def test_source_outside_allowlist_cannot_unlock_rule() -> None:
    catalog = load_source_backed_rule_catalog()
    retrieval = _retrieval(
        allowed_document_ids=list(
            catalog.source_ids_for_rules((TARGET_RULE_ID,))
        ),
        document_id="SYSU-999",
    )
    handler = _normal_handler(retrieval_overrides={
        "evidence": retrieval["evidence"],
        "trace": retrieval["trace"],
    })

    result = _run_with_handler(handler)

    assert result.status == "human_review_required"
    assert result.executable_rule_ids == ()
    assert "source_outside_allowlist" in result.reason_codes


def test_metadata_hash_mismatch_blocks_rule() -> None:
    result = _run_with_handler(
        _normal_handler(metadata_overrides={"content_hash": "f" * 64})
    )

    assert result.status == "human_review_required"
    assert result.executable_rule_ids == ()
    assert "source_metadata_mismatch" in result.reason_codes


def test_no_evidence_is_not_mistaken_for_an_answer() -> None:
    catalog = load_source_backed_rule_catalog()
    allowed = list(catalog.source_ids_for_rules((TARGET_RULE_ID,)))
    empty = {
        "status": "no_evidence",
        "question": _request().question,
        "generation_performed": False,
        "retrieval_mode": "controlled_hybrid",
        "evidence": [],
        "trace": {
            "allowed_document_ids": allowed,
            "subqueries": [],
            "anchor_chunk_ids": [],
            "table_companion_chunk_ids": [],
            "enumerated_companion_chunk_ids": [],
            "context_pack_chunk_ids": [],
        },
    }

    result = _run_with_handler(
        _normal_handler(retrieval_overrides=empty)
    )

    assert result.status == "no_evidence"
    assert result.reason_codes == ("rag_no_evidence",)
    assert result.executable_rule_ids == ()


def test_http_failure_becomes_structured_tool_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/chat":
            return httpx.Response(503, json={"detail": "unavailable"})
        return httpx.Response(200, json=[_metadata()])

    result = _run_with_handler(httpx.MockTransport(handler))

    assert result.status == "tool_error"
    assert result.reason_codes == ("rag_http_error",)
    assert result.tool_error == "http_status_503"


def test_declared_active_source_and_reviewed_rule_can_become_ready() -> None:
    catalog = load_source_backed_rule_catalog()
    raw = catalog.model_dump(mode="json")
    source = next(item for item in raw["sources"] if item["source_id"] == "SYSU-006")
    source["policy_status"] = "declared_active"
    source["effective_date"] = "2024-01-01"
    rule = next(
        item
        for item in raw["lodging_limit_rules"]
        if item["rule_id"] == TARGET_RULE_ID
    )
    rule["review"]["current_applicability_status"] = "verified_active"
    active_catalog = SourceBackedRuleCatalog.model_validate(raw)

    allowed = list(active_catalog.source_ids_for_rules((TARGET_RULE_ID,)))
    active_retrieval = _retrieval(
        allowed_document_ids=allowed,
        policy_status="active",
    )
    handler = _normal_handler(
        retrieval_overrides={"evidence": active_retrieval["evidence"]},
        metadata_overrides={
            "status": "active",
            "effective_date": "2024-01-01",
        },
    )

    result = _run_with_handler(handler, catalog=active_catalog)

    assert result.status == "rules_ready"
    assert result.matched_rule_ids == (TARGET_RULE_ID,)
    assert result.executable_rule_ids == (TARGET_RULE_ID,)
    assert result.review_required_rule_ids == ()
    assert result.reason_codes == ()


def test_reviewed_demo_profile_executes_exact_unknown_validity_snapshot() -> None:
    catalog = load_source_backed_rule_catalog()
    raw = catalog.model_dump(mode="json")
    source = next(item for item in raw["sources"] if item["source_id"] == "SYSU-006")
    source["policy_status"] = "declared_active"
    rule = next(
        item
        for item in raw["lodging_limit_rules"]
        if item["rule_id"] == TARGET_RULE_ID
    )
    rule["review"]["current_applicability_status"] = "verified_active"
    reviewed_demo_catalog = SourceBackedRuleCatalog.model_validate(raw)

    result = _run_with_handler(
        _normal_handler(),
        catalog=reviewed_demo_catalog,
        execution_profile="reviewed_demo",
    )

    assert result.status == "rules_ready"
    assert result.executable_rule_ids == (TARGET_RULE_ID,)
    assert result.reason_codes == ()

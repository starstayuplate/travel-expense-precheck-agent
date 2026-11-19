"""Load and verify the PRECHECK source-backed rule catalog without network access."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from app.models.source_backed_rule_catalog import SourceBackedRuleCatalog


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CATALOG_PATH = (
    PROJECT_ROOT / "data" / "precheck" / "source-backed-rule-catalog-v1.json"
)


class CatalogIntegrityError(ValueError):
    """Raised when catalog provenance no longer matches the frozen corpus."""


class CatalogVerificationReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    catalog_version: str
    corpus_version: str
    source_count: int
    evidence_fragment_count: int
    rule_count: int
    automatically_executable_rule_count: int
    verified: bool


def load_source_backed_rule_catalog(
    path: Path | str = DEFAULT_CATALOG_PATH,
) -> SourceBackedRuleCatalog:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return SourceBackedRuleCatalog.model_validate(raw)


def verify_catalog_against_frozen_corpus(
    catalog: SourceBackedRuleCatalog,
    *,
    corpus_directory: Path | str,
    index_metadata_path: Path | str,
) -> CatalogVerificationReport:
    corpus_directory = Path(corpus_directory)
    manifest = _read_json(corpus_directory / "manifest.json")
    source_blocks = _read_json(corpus_directory / "source-blocks.json")
    index_metadata = _read_json(Path(index_metadata_path))

    errors: list[str] = []
    if manifest.get("corpus_version") != catalog.corpus_version:
        errors.append("语料版本与规则目录不一致")

    manifest_collected_at = _parse_datetime(manifest.get("collected_at_utc"))
    if manifest_collected_at != catalog.collected_at_utc:
        errors.append("语料采集时间与规则目录不一致")

    manifest_sources = {
        item["source_id"]: item
        for item in manifest.get("source_documents", [])
        if isinstance(item, dict) and "source_id" in item
    }
    for source in catalog.sources:
        actual = manifest_sources.get(source.source_id)
        if actual is None:
            errors.append(f"来源不存在：{source.source_id}")
            continue
        expected_fields = {
            "title": source.title,
            "url": source.url,
            "kind": source.kind,
            "policy_status": source.policy_status,
            "input_sha256": source.input_sha256,
            "published_date": _date_text(source.published_date),
            "effective_date": _date_text(source.effective_date),
        }
        for field_name, expected in expected_fields.items():
            if actual.get(field_name) != expected:
                errors.append(
                    f"来源元数据不一致：{source.source_id}.{field_name}"
                )

    chunks = {
        item["chunk_id"]: item
        for item in index_metadata.get("chunks", [])
        if isinstance(item, dict) and "chunk_id" in item
    }
    for fragment in catalog.evidence_fragments:
        document_blocks = source_blocks.get(fragment.source_id)
        if not isinstance(document_blocks, list):
            errors.append(f"来源块集合不存在：{fragment.source_id}")
            continue
        block = next(
            (
                item
                for item in document_blocks
                if item.get("block_id") == fragment.block_id
            ),
            None,
        )
        if block is None:
            errors.append(f"来源块不存在：{fragment.evidence_id}")
        elif block.get("text") != fragment.source_text:
            errors.append(f"来源块文本不一致：{fragment.evidence_id}")

        chunk = chunks.get(fragment.chunk_id)
        if chunk is None:
            errors.append(f"索引chunk不存在：{fragment.chunk_id}")
            continue
        if chunk.get("document_id") != fragment.source_id:
            errors.append(f"chunk来源不一致：{fragment.chunk_id}")
        if fragment.block_id not in chunk.get("source_block_ids", []):
            errors.append(f"chunk未绑定来源块：{fragment.chunk_id}")
        if chunk.get("corpus_version") != catalog.corpus_version:
            errors.append(f"chunk语料版本不一致：{fragment.chunk_id}")

    if index_metadata.get("build", {}).get("corpus_version") not in {
        None,
        catalog.corpus_version,
    }:
        errors.append("索引构建语料版本与规则目录不一致")

    if errors:
        raise CatalogIntegrityError("；".join(errors))

    auto_count = sum(
        catalog.automatic_execution_allowed(rule.rule_id)
        for rule in catalog.rules
    )
    return CatalogVerificationReport(
        catalog_version=catalog.catalog_version,
        corpus_version=catalog.corpus_version,
        source_count=len(catalog.sources),
        evidence_fragment_count=len(catalog.evidence_fragments),
        rule_count=len(catalog.rules),
        automatically_executable_rule_count=auto_count,
        verified=True,
    )


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CatalogIntegrityError(f"无法读取目录依赖：{path}") from exc
    if not isinstance(value, dict):
        raise CatalogIntegrityError(f"目录依赖必须是JSON对象：{path}")
    return value


def _parse_datetime(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _date_text(value: object) -> str | None:
    return value.isoformat() if hasattr(value, "isoformat") else None

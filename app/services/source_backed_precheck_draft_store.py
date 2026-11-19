"""Idempotent local draft creation for the source-backed precheck."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from threading import RLock
from typing import Literal

from app.models.source_backed_operation_status import (
    SourceBackedDraftStatusReceipt,
    SourceBackedOperationStatusRequest,
    SourceBackedOperationStatusResult,
)
from app.models.source_backed_precheck_draft import (
    DraftRuleTrace,
    SourceBackedDraftCreateRequest,
    SourceBackedDraftLine,
    SourceBackedPrecheckDraft,
)
from app.models.source_backed_rule_catalog import SourceBackedRuleCatalog


UtcClock = Callable[[], datetime]


class SourceBackedDraftOperationConflict(RuntimeError):
    """The same operation ID was reused with different draft content."""


class SourceBackedDraftPrerequisiteError(ValueError):
    """An upstream result cannot be safely represented in a draft."""


class SourceBackedDraftResponseTimeout(TimeoutError):
    """The local draft was committed but the response was not delivered."""

    def __init__(self, operation_id: str) -> None:
        self.operation_id = operation_id
        super().__init__(f"草稿创建响应超时，应先回查操作状态：{operation_id}")


@dataclass
class _OperationRecord:
    payload_hash: str
    status: Literal["not_started", "in_progress", "completed", "failed"]
    draft: SourceBackedPrecheckDraft | None = None
    failure_code: Literal["prerequisite_error"] | None = None


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class InMemorySourceBackedDraftStore:
    """Local development store; it has no submission or payment capability."""

    def __init__(self, *, clock: UtcClock = utc_now) -> None:
        self._clock = clock
        self._operations: dict[str, _OperationRecord] = {}
        self._lock = RLock()

    @property
    def draft_count(self) -> int:
        with self._lock:
            return sum(record.draft is not None for record in self._operations.values())

    def prepare_operation(
        self,
        request: SourceBackedDraftCreateRequest,
    ) -> SourceBackedOperationStatusResult:
        """Register the idempotency key without performing the write."""

        payload_hash = _payload_hash(request)
        with self._lock:
            record = self._operations.get(request.operation_id)
            if record is None:
                record = _OperationRecord(
                    payload_hash=payload_hash,
                    status="not_started",
                )
                self._operations[request.operation_id] = record
            else:
                self._ensure_same_payload(record, payload_hash)
            return self._status_result(request.operation_id, record)

    def mark_operation_in_progress(
        self,
        operation_id: str,
    ) -> SourceBackedOperationStatusResult:
        """Expose the transient state used by the recovery tests and adapter."""

        request = SourceBackedOperationStatusRequest(operation_id=operation_id)
        with self._lock:
            record = self._operations.get(request.operation_id)
            if record is None:
                raise LookupError(f"操作尚未登记：{request.operation_id}")
            if record.status in {"not_started", "failed"}:
                record.status = "in_progress"
                record.failure_code = None
            return self._status_result(request.operation_id, record)

    def get_operation_status(
        self,
        request: SourceBackedOperationStatusRequest,
    ) -> SourceBackedOperationStatusResult:
        """Read operation state without retrying or creating a draft."""

        with self._lock:
            record = self._operations.get(request.operation_id)
            if record is None:
                return SourceBackedOperationStatusResult(
                    operation_id=request.operation_id,
                    status="unknown",
                    safe_to_retry_same_operation_id=True,
                    next_action="retry_same_operation_id",
                    checked_at=self._clock(),
                )
            return self._status_result(request.operation_id, record)

    def create_draft(
        self,
        request: SourceBackedDraftCreateRequest,
        *,
        catalog: SourceBackedRuleCatalog,
        simulate_response_timeout: bool = False,
    ) -> SourceBackedPrecheckDraft:
        payload_hash = _payload_hash(request)
        with self._lock:
            record = self._operations.get(request.operation_id)
            if record is not None:
                if record.payload_hash != payload_hash:
                    raise SourceBackedDraftOperationConflict(
                        "相同operation_id不能用于不同草稿内容"
                    )
                if record.draft is not None:
                    return record.draft
            else:
                record = _OperationRecord(
                    payload_hash=payload_hash,
                    status="not_started",
                )
                self._operations[request.operation_id] = record

            record.status = "in_progress"
            record.failure_code = None
            try:
                draft = _build_draft(
                    request=request,
                    catalog=catalog,
                    payload_hash=payload_hash,
                    created_at=self._clock(),
                )
            except SourceBackedDraftPrerequisiteError:
                record.status = "failed"
                record.failure_code = "prerequisite_error"
                raise
            record.draft = draft
            record.status = "completed"

        if simulate_response_timeout:
            raise SourceBackedDraftResponseTimeout(request.operation_id)
        return draft

    @staticmethod
    def _ensure_same_payload(
        record: _OperationRecord,
        payload_hash: str,
    ) -> None:
        if record.payload_hash != payload_hash:
            raise SourceBackedDraftOperationConflict(
                "相同operation_id不能用于不同草稿内容"
            )

    def _status_result(
        self,
        operation_id: str,
        record: _OperationRecord,
    ) -> SourceBackedOperationStatusResult:
        receipt = None
        if record.draft is not None:
            draft = record.draft
            receipt = SourceBackedDraftStatusReceipt(
                draft_id=draft.draft_id,
                task_id=draft.task_id,
                state_version=draft.state_version,
                catalog_version=draft.catalog_version,
                total_claimed_amount_fen=draft.total_claimed_amount_fen,
                total_confirmable_amount_fen=(
                    draft.total_confirmable_amount_fen
                ),
                total_adjustment_amount_fen=draft.total_adjustment_amount_fen,
                payload_hash=draft.payload_hash,
                created_at=draft.created_at,
            )
        state_values = {
            "not_started": (True, "retry_same_operation_id"),
            "in_progress": (False, "wait_and_recheck"),
            "completed": (False, "use_existing_draft"),
            "failed": (True, "fix_prerequisite_then_retry"),
        }
        safe_to_retry, next_action = state_values[record.status]
        return SourceBackedOperationStatusResult(
            operation_id=operation_id,
            status=record.status,
            safe_to_retry_same_operation_id=safe_to_retry,
            next_action=next_action,
            payload_hash=record.payload_hash,
            receipt=receipt,
            failure_code=record.failure_code,
            checked_at=self._clock(),
        )


def _build_draft(
    *,
    request: SourceBackedDraftCreateRequest,
    catalog: SourceBackedRuleCatalog,
    payload_hash: str,
    created_at: datetime,
) -> SourceBackedPrecheckDraft:
    materials = {item.work_item_id: item for item in request.material_results}
    calculations = {
        item.work_item_id: item for item in request.calculation_results
    }
    confirmations = {
        item.calculation_id for item in request.adjustment_confirmations
    }
    ordered_work_items = request.application.effective_submitted_work_item_ids

    lines: list[SourceBackedDraftLine] = []
    applied_rule_ids: set[str] = set()
    for work_item_id in ordered_work_items:
        material = materials[work_item_id]
        calculation = calculations[work_item_id]
        triggered_evaluations = tuple(
            item for item in material.evaluations if item.triggered
        )
        if any(
            item.status != "satisfied" or not item.source_execution_allowed
            for item in triggered_evaluations
        ):
            raise SourceBackedDraftPrerequisiteError(
                "材料检查包含未满足或不可执行的触发规则"
            )
        material_rule_ids = tuple(
            item.rule_id for item in triggered_evaluations
        )
        line_rule_ids = tuple(
            dict.fromkeys((*material_rule_ids, *calculation.executed_rule_ids))
        )
        applied_rule_ids.update(line_rule_ids)
        confirmable = calculation.proposed_confirmable_amount_fen
        adjustment = calculation.proposed_adjustment_fen
        if confirmable is None or adjustment is None:
            raise SourceBackedDraftPrerequisiteError(
                "金额计算没有形成可写入草稿的结果"
            )
        lines.append(
            SourceBackedDraftLine(
                work_item_id=work_item_id,
                category=calculation.category,
                material_check_id=material.check_id,
                calculation_id=calculation.calculation_id,
                claimed_amount_fen=calculation.claimed_amount_fen,
                confirmable_amount_fen=confirmable,
                adjustment_amount_fen=adjustment,
                adjustment_confirmed_by_user=(
                    calculation.calculation_id in confirmations
                ),
                applied_rule_ids=line_rule_ids,
                checked_material_ids=material.checked_material_ids,
            )
        )

    evidence_by_id = {
        item.evidence_id: item for item in catalog.evidence_fragments
    }
    rule_trace: list[DraftRuleTrace] = []
    for rule_id in sorted(applied_rule_ids):
        try:
            rule = catalog.rule_by_id(rule_id)
        except KeyError as exc:
            raise SourceBackedDraftPrerequisiteError(
                f"草稿引用了目录中不存在的规则：{rule_id}"
            ) from exc
        if not catalog.automatic_execution_allowed(rule_id):
            raise SourceBackedDraftPrerequisiteError(
                f"草稿不能执行当前有效性未确认的规则：{rule_id}"
            )
        source_ids = tuple(
            dict.fromkeys(
                evidence_by_id[evidence_id].source_id
                for evidence_id in rule.evidence_ids
            )
        )
        rule_trace.append(
            DraftRuleTrace(
                rule_id=rule.rule_id,
                rule_version=rule.rule_version,
                evidence_ids=rule.evidence_ids,
                source_ids=source_ids,
            )
        )

    if not rule_trace:
        raise SourceBackedDraftPrerequisiteError(
            "草稿没有任何可追踪的已执行规则"
        )
    draft_lines = tuple(lines)
    return SourceBackedPrecheckDraft(
        draft_id=_draft_id(request.operation_id, payload_hash),
        task_id=request.task_id,
        operation_id=request.operation_id,
        state_version=request.state_version,
        catalog_version=catalog.catalog_version,
        application_snapshot=request.application,
        lines=draft_lines,
        rule_trace=tuple(rule_trace),
        total_claimed_amount_fen=sum(
            item.claimed_amount_fen for item in draft_lines
        ),
        total_confirmable_amount_fen=sum(
            item.confirmable_amount_fen for item in draft_lines
        ),
        total_adjustment_amount_fen=sum(
            item.adjustment_amount_fen for item in draft_lines
        ),
        confirmed_adjustment_calculation_ids=tuple(sorted(confirmations)),
        payload_hash=payload_hash,
        created_at=created_at,
    )


def _payload_hash(request: SourceBackedDraftCreateRequest) -> str:
    payload = request.model_dump(mode="json", exclude={"operation_id"})
    return sha256(
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _draft_id(operation_id: str, payload_hash: str) -> str:
    digest = sha256(f"{operation_id}:{payload_hash}".encode()).hexdigest()
    return f"source-draft-{digest[:20]}"

"""Precheck in-memory draft store with operation-level idempotency."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from threading import RLock
from typing import Literal

from app.models.operation_status import (
    OperationStatusRequest,
    OperationStatusResult,
)
from app.models.precheck_draft import DraftCreateRequest, DraftReceipt


UtcClock = Callable[[], datetime]


class DraftOperationConflict(RuntimeError):
    """The same operation ID was reused for a different payload."""


class DraftOperationNotFound(LookupError):
    """A state transition was requested for an unknown operation."""


class DraftResponseTimeout(TimeoutError):
    """The draft was committed, but its response was not delivered."""

    def __init__(self, operation_id: str) -> None:
        self.operation_id = operation_id
        super().__init__(
            f"草稿操作响应超时，请先查询状态: {operation_id}"
        )


TrackedState = Literal["not_started", "in_progress", "completed"]


@dataclass
class _OperationRecord:
    payload_hash: str
    status: TrackedState
    receipt: DraftReceipt | None = None


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _payload_hash(request: DraftCreateRequest) -> str:
    payload = request.model_dump(
        mode="json",
        exclude={"operation_id"},
    )
    return sha256(
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _draft_id(operation_id: str) -> str:
    digest = sha256(operation_id.encode("utf-8")).hexdigest()
    return f"draft-{digest[:20]}"


class InMemoryPrecheckDraftStore:
    """A teaching store only; it is not a real finance-system adapter."""

    def __init__(self, *, clock: UtcClock = utc_now) -> None:
        self._clock = clock
        self._operations: dict[str, _OperationRecord] = {}
        self._lock = RLock()

    @property
    def draft_count(self) -> int:
        with self._lock:
            return sum(
                record.receipt is not None
                for record in self._operations.values()
            )

    def prepare_operation(
        self,
        request: DraftCreateRequest,
    ) -> OperationStatusResult:
        """Register an idempotent operation without creating its draft."""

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
    ) -> OperationStatusResult:
        """Expose an in-progress state for the teaching simulation."""

        request = OperationStatusRequest(operation_id=operation_id)
        with self._lock:
            record = self._operations.get(request.operation_id)
            if record is None:
                raise DraftOperationNotFound(
                    f"操作尚未登记: {request.operation_id}"
                )
            if record.status == "not_started":
                record.status = "in_progress"
            return self._status_result(request.operation_id, record)

    def get_operation_status(
        self,
        request: OperationStatusRequest,
    ) -> OperationStatusResult:
        with self._lock:
            record = self._operations.get(request.operation_id)
            if record is None:
                return OperationStatusResult(
                    operation_id=request.operation_id,
                    status="unknown",
                    checked_at=self._clock(),
                )
            return self._status_result(request.operation_id, record)

    def create_draft(
        self,
        request: DraftCreateRequest,
        *,
        simulate_response_timeout: bool = False,
    ) -> DraftReceipt:
        payload_hash = _payload_hash(request)
        with self._lock:
            record = self._operations.get(request.operation_id)
            if record is not None:
                self._ensure_same_payload(record, payload_hash)
                if record.receipt is not None:
                    return record.receipt
            else:
                record = _OperationRecord(
                    payload_hash=payload_hash,
                    status="not_started",
                )
                self._operations[request.operation_id] = record

            record.status = "in_progress"

            receipt = DraftReceipt(
                draft_id=_draft_id(request.operation_id),
                task_id=request.task_id,
                operation_id=request.operation_id,
                state_version=request.state_version,
                material_check_id=request.material_result.check_id,
                calculation_id=(
                    request.calculation_result.calculation_id
                ),
                total_confirmable_amount_fen=(
                    request.calculation_result
                    .total_confirmable_amount_fen
                ),
                total_adjustment_amount_fen=(
                    request.calculation_result
                    .total_adjustment_amount_fen
                ),
                payload_hash=payload_hash,
                created_at=self._clock(),
            )
            record.receipt = receipt
            record.status = "completed"

        if simulate_response_timeout:
            raise DraftResponseTimeout(request.operation_id)
        return receipt

    @staticmethod
    def _ensure_same_payload(
        record: _OperationRecord,
        payload_hash: str,
    ) -> None:
        if record.payload_hash != payload_hash:
            raise DraftOperationConflict(
                "相同operation ID不能用于不同草稿内容"
            )

    def _status_result(
        self,
        operation_id: str,
        record: _OperationRecord,
    ) -> OperationStatusResult:
        return OperationStatusResult(
            operation_id=operation_id,
            status=record.status,
            receipt=record.receipt,
            checked_at=self._clock(),
        )


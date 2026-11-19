"""In-memory idempotent store for simulated package drafts."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from threading import RLock

from app.models.agentic_precheck_draft import (
    AgenticDraftCreateRequest,
    AgenticDraftReceipt,
)
from app.models.agentic_precheck_operation import (
    AgenticDraftOperationStatusRequest,
    AgenticDraftOperationStatusResult,
)


UtcClock = Callable[[], datetime]


class AgenticDraftOperationConflict(RuntimeError):
    """The same operation ID was reused for a different package payload."""


class AgenticDraftResponseTimeout(TimeoutError):
    """The draft was committed, but its response was not delivered."""

    def __init__(self, operation_id: str) -> None:
        self.operation_id = operation_id
        super().__init__(
            f"包级草稿响应超时，请先查询operation状态: {operation_id}"
        )


@dataclass(frozen=True)
class _StoredDraft:
    payload_hash: str
    receipt: AgenticDraftReceipt


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _payload_hash(request: AgenticDraftCreateRequest) -> str:
    payload = request.model_dump(mode="json", exclude={"operation_id"})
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
    return f"agentic-draft-{digest[:20]}"


class InMemoryAgenticPrecheckDraftStore:
    """A local teaching store; it cannot submit, approve, or pay."""

    def __init__(self, *, clock: UtcClock = _utc_now) -> None:
        self._clock = clock
        self._drafts: dict[str, _StoredDraft] = {}
        self._lock = RLock()

    @property
    def draft_count(self) -> int:
        with self._lock:
            return len(self._drafts)

    def create_draft(
        self,
        request: AgenticDraftCreateRequest,
        *,
        simulate_response_timeout: bool = False,
    ) -> AgenticDraftReceipt:
        payload_hash = _payload_hash(request)
        with self._lock:
            existing = self._drafts.get(request.operation_id)
            if existing is not None:
                if existing.payload_hash != payload_hash:
                    raise AgenticDraftOperationConflict(
                        "相同operation ID不能用于不同包级草稿内容"
                    )
                return existing.receipt

            receipt = AgenticDraftReceipt(
                draft_id=_draft_id(request.operation_id),
                task_id=request.task_id,
                operation_id=request.operation_id,
                state_version=request.state_version,
                included_work_item_ids=tuple(
                    item.work_item_id for item in request.included_items
                ),
                deferred_work_item_ids=tuple(
                    item.work_item_id for item in request.deferred_items
                ),
                total_confirmable_amount_fen=(
                    request.total_confirmable_amount_fen
                ),
                total_adjustment_amount_fen=(
                    request.total_adjustment_amount_fen
                ),
                payload_hash=payload_hash,
                created_at=self._clock(),
            )
            self._drafts[request.operation_id] = _StoredDraft(
                payload_hash=payload_hash,
                receipt=receipt,
            )

        if simulate_response_timeout:
            raise AgenticDraftResponseTimeout(request.operation_id)
        return receipt

    def get_operation_status(
        self,
        request: AgenticDraftOperationStatusRequest,
    ) -> AgenticDraftOperationStatusResult:
        with self._lock:
            stored = self._drafts.get(request.operation_id)
            if stored is None:
                return AgenticDraftOperationStatusResult(
                    operation_id=request.operation_id,
                    status="unknown",
                    checked_at=self._clock(),
                )
            return AgenticDraftOperationStatusResult(
                operation_id=request.operation_id,
                status="completed",
                receipt=stored.receipt,
                checked_at=self._clock(),
            )

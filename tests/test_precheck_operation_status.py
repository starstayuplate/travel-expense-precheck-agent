from pydantic import ValidationError
import pytest

from app.models.operation_status import OperationStatusRequest
from app.services.precheck_draft_store import (
    DraftOperationConflict,
    DraftOperationNotFound,
    DraftResponseTimeout,
    InMemoryPrecheckDraftStore,
)
from tests.test_precheck_precheck_draft_store import FIXED_NOW, _draft_request


def _status(store: InMemoryPrecheckDraftStore, operation_id: str):
    return store.get_operation_status(
        OperationStatusRequest(operation_id=operation_id)
    )


def test_unknown_operation_is_distinct_from_not_started() -> None:
    store = InMemoryPrecheckDraftStore(clock=lambda: FIXED_NOW)

    result = _status(store, "operation-unknown")

    assert result.status == "unknown"
    assert result.receipt is None
    assert result.checked_at == FIXED_NOW


def test_prepared_operation_is_not_started() -> None:
    store = InMemoryPrecheckDraftStore(clock=lambda: FIXED_NOW)
    request = _draft_request()

    prepared = store.prepare_operation(request)
    queried = _status(store, request.operation_id)

    assert prepared.status == "not_started"
    assert queried.status == "not_started"
    assert queried.receipt is None
    assert store.draft_count == 0


def test_registered_operation_can_be_marked_in_progress() -> None:
    store = InMemoryPrecheckDraftStore(clock=lambda: FIXED_NOW)
    request = _draft_request()
    store.prepare_operation(request)

    changed = store.mark_operation_in_progress(request.operation_id)

    assert changed.status == "in_progress"
    assert _status(store, request.operation_id).status == "in_progress"
    assert store.draft_count == 0


def test_unknown_operation_cannot_be_marked_in_progress() -> None:
    store = InMemoryPrecheckDraftStore(clock=lambda: FIXED_NOW)

    with pytest.raises(DraftOperationNotFound, match="尚未登记"):
        store.mark_operation_in_progress("operation-missing")


def test_completed_operation_returns_original_receipt() -> None:
    store = InMemoryPrecheckDraftStore(clock=lambda: FIXED_NOW)
    request = _draft_request()
    receipt = store.create_draft(request)

    result = _status(store, request.operation_id)

    assert result.status == "completed"
    assert result.receipt == receipt


def test_precheck_10_commit_then_timeout_is_recovered_by_status_lookup() -> None:
    store = InMemoryPrecheckDraftStore(clock=lambda: FIXED_NOW)
    request = _draft_request(
        task_id="PRECHECK-10",
        operation_id="operation-precheck-10",
    )

    with pytest.raises(DraftResponseTimeout) as caught:
        store.create_draft(request, simulate_response_timeout=True)

    assert caught.value.operation_id == request.operation_id
    result = _status(store, request.operation_id)
    assert result.status == "completed"
    assert result.receipt is not None
    assert result.receipt.operation_id == request.operation_id
    assert store.draft_count == 1


def test_precheck_11_not_started_reuses_same_operation_id() -> None:
    store = InMemoryPrecheckDraftStore(clock=lambda: FIXED_NOW)
    request = _draft_request(
        task_id="PRECHECK-11",
        operation_id="operation-precheck-11",
    )
    store.prepare_operation(request)
    assert _status(store, request.operation_id).status == "not_started"

    receipt = store.create_draft(request)

    assert receipt.operation_id == request.operation_id
    assert _status(store, request.operation_id).status == "completed"
    assert store.draft_count == 1


def test_prepared_operation_still_rejects_changed_payload() -> None:
    store = InMemoryPrecheckDraftStore(clock=lambda: FIXED_NOW)
    store.prepare_operation(_draft_request(state_version=1))

    with pytest.raises(DraftOperationConflict, match="不同草稿内容"):
        store.create_draft(_draft_request(state_version=2))

    assert store.draft_count == 0


def test_status_request_rejects_invalid_operation_id() -> None:
    with pytest.raises(ValidationError):
        OperationStatusRequest(operation_id="bad id")

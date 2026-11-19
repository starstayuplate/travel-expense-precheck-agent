from app.services.retry_policy import should_retry


def test_retry_for_invalid_arguments() -> None:
    assert should_retry(
        error="invalid_arguments",
        attempts=0,
        max_attempts=2,
        remaining_tool_attempts=2,
        ) == False


def test_retry_for_timeout_but_have_attempts() -> None:
    assert should_retry(
        error="timeout",
        attempts=1,
        max_attempts=2,
        remaining_tool_attempts=2,
        ) == True


def test_not_retry_for_timeout_but_have_no_attempts() -> None:
    assert should_retry(
        error="timeout",
        attempts=2,
        max_attempts=2,
        remaining_tool_attempts=2,
        ) == False


def test_not_retry_for_rate_limited() -> None:
    assert should_retry(
        error="rate_limited",
        attempts=1,
        max_attempts=2,
        remaining_tool_attempts=2,
        ) == False


def test_not_retry_for_response_contract_error() -> None:
    assert should_retry(
        error="response_contract_error",
        attempts=1,
        max_attempts=2,
        remaining_tool_attempts=2,
        ) == False


def test_not_retry_for_service_unavailable() -> None:
    assert should_retry(
        error="service_unavailable",
        attempts=1,
        max_attempts=2,
        remaining_tool_attempts=2,
        ) == False


def test_not_retry_for_timeout_when_global_budget_is_empty() -> None:
    assert should_retry(
        error="timeout",
        attempts=1,
        max_attempts=2,
        remaining_tool_attempts=0,
        ) == False

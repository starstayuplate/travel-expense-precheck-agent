def should_retry(
    error: str | None,
    attempts: int,
    max_attempts: int,
    remaining_tool_attempts: int,
) -> bool:
    if error == "timeout" and attempts < max_attempts and remaining_tool_attempts >0:
        return True

    return False
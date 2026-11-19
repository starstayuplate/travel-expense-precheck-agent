from collections.abc import Awaitable
from typing import Literal
import asyncio


async def run_with_total_timeout(
    operation: Awaitable[object],
    timeout_seconds: float,
) -> tuple[object | None, Literal["completed", "timeout"]]:
    try:
        result = await asyncio.wait_for(
            operation,
            timeout=timeout_seconds,
        )
    except TimeoutError:
        return None, "timeout"

    return result, "completed"
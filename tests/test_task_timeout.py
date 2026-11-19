import asyncio

from app.services.task_timeout import run_with_total_timeout


def test_total_timeout_preserves_finished_progress() -> None:
    evidence: list[str] = []

    async def slow_task() -> str:
        evidence.append("已核实证据1")
        evidence.append("已核实证据2")
        await asyncio.sleep(0.05)
        return "全部完成"

    result, stop_reason = asyncio.run(
        run_with_total_timeout(
            slow_task(),
            timeout_seconds=0.001,
        )
    )

    assert result is None
    assert stop_reason == "timeout"
    assert evidence == [
        "已核实证据1",
        "已核实证据2",
    ]


def test_task_completes_before_total_timeout() -> None:
    async def fast_task() -> str:
        return "全部完成"

    result, stop_reason = asyncio.run(
        run_with_total_timeout(
            fast_task(),
            timeout_seconds=1.0,
        )
    )

    assert result == "全部完成"
    assert stop_reason == "completed"

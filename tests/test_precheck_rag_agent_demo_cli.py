import json

import pytest

from app.models.precheck_rag_agent_demo import PrecheckRagAgentDemoReport
from scripts.precheck_rag_agent_demo import main


def test_cli_json_output_is_a_valid_demo_report(capsys) -> None:
    exit_code = main(["--format", "json"])

    captured = capsys.readouterr()
    report = PrecheckRagAgentDemoReport.model_validate(
        json.loads(captured.out)
    )
    assert exit_code == 0
    assert report.rag.draft_created is False
    assert report.agent.completed is True
    assert report.agent.total_confirmable_amount_fen == 171_000


def test_cli_text_output_is_readable_and_explicit_about_safety(capsys) -> None:
    exit_code = main(["--format", "text"])

    output = capsys.readouterr().out
    assert exit_code == 0
    assert "RAG 单问" in output
    assert "Agent 整体任务" in output
    assert "多个合法候选" in output
    assert "正式提交：未执行；付款：未执行" in output


def test_cli_rejects_a_fixture_outside_the_project() -> None:
    with pytest.raises(ValueError, match="项目目录内"):
        main(["--fixture", "../outside.json"])

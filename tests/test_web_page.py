from fastapi.testclient import TestClient

from app.main import app


def test_root_serves_demo_page() -> None:
    with TestClient(app) as client:
        response = client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "企业制度问答" in response.text
    assert "查询制度" in response.text
    assert 'id="task-form"' in response.text
    assert "受控 Mock 演示" in response.text
    assert "不代表真实 RAG 查询" in response.text
    assert "Live（真实 Agent + 真实 RAG）" in response.text
    assert 'id="mode-notice"' in response.text
    assert 'id="control-hint"' in response.text
    assert 'id="business-finding"' in response.text
    assert 'id="stop-reason"' in response.text
    assert 'id="decision-rounds"' in response.text
    assert 'id="tool-attempts"' in response.text
    assert "受控循环状态" in response.text
    assert "先读取制度元数据，再调用 RAG 问答" in response.text
    assert "请求成功：HTTP" not in response.text
    assert response.text.index("回答</h3>") < response.text.index("提示</h3>")
    assert response.text.index("提示</h3>") < response.text.index("引用</h3>")


def test_demo_page_uses_safe_task_submission_script() -> None:
    with TestClient(app) as client:
        response = client.get("/")

    html = response.text
    assert "event.preventDefault()" in html
    assert 'fetch("/api/tasks"' in html
    assert "response.ok" in html
    assert ".textContent" in html
    assert 'modeSelect.addEventListener("change", updateModeNotice)' in html
    assert "真实模型负责提出只读动作" in html
    assert "决策、权限、预算和停止仍由程序控制" in html
    assert "markdownSections(rawSnippet)" in html
    assert "queryTerms(question)" in html
    assert "focusedPolicyText(" in html
    assert "shortenText(" in html
    assert "renderWarnings(data.warnings)" in html
    assert "renderCitations(data.citations, question)" in html
    assert "data.clarification_question" in html
    assert "等待补充信息。" in html
    assert 'setText("business-finding", data.business_finding)' in html
    assert 'setText("stop-reason", data.stop_reason)' in html
    assert 'setText("decision-rounds", data.decision_rounds)' in html
    assert 'setText("tool-attempts", data.tool_attempts)' in html
    assert ".replaceAll(" in html
    assert ".replaceChildren()" in html
    assert "finally" in html
    assert ".innerHTML" not in html
    assert html.index('id="task-form"') < html.index("<script>")

    fetch_position = html.index('fetch("/api/tasks"')
    answer_clear_call = 'setText("answer", "—")'
    assert answer_clear_call in html
    assert html.index(answer_clear_call) < fetch_position
    assert html.index('setText("decision-rounds", "—")') < fetch_position
    assert html.index('setText("tool-attempts", "—")') < fetch_position
    assert html.index("renderWarnings([])") < fetch_position
    assert html.index('renderCitations([], "")') < fetch_position

from fastapi.testclient import TestClient

from app.main import app


def test_precheck_route_serves_the_agent_workbench() -> None:
    with TestClient(app) as client:
        response = client.get("/precheck")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    html = response.text
    assert "差旅报销预审" in html
    assert 'href="http://127.0.0.1:8020/"' in html
    assert 'href="http://127.0.0.1:8501/"' in html
    assert 'class="knowledge-nav"' in html
    assert '<span class="nav-mark">旅</span>' in html
    assert '<span class="nav-mark">知</span>' in html
    assert '<span class="nav-mark">CY</span>' not in html
    assert 'class="intro-metrics"' not in html
    assert "材料<strong>PDF / 图片</strong>" not in html
    assert "取证<strong>定向 RAG</strong>" not in html
    assert "决策<strong>人工复核</strong>" not in html
    assert "TRAVEL EXPENSE PRECHECK" not in html
    assert 'id="rag-panel"' not in html
    assert 'id="agent-panel"' not in html
    assert 'id="agent-trace"' in html
    assert 'id="user-interactions"' in html
    assert html.index('id="user-interactions"') < html.index('id="agent-trace"')
    assert "预审处理状态" not in html
    assert 'id="submitted-materials"' in html
    assert "待预审的差旅报销申请" in html
    assert "制度费用分类" not in html
    assert 'class="packet-metrics"' not in html
    assert 'id="amount-summary" class="review-metrics"' in html
    assert 'id="attachment-count">0 份' in html
    assert 'id="packet-total">待识别' in html
    assert 'id="packet-precheck-total"' in html
    assert "整套确认合计" in html
    assert 'id="rail-amount"' in html
    assert 'id="hotel-amount"' in html
    assert 'id="meal-amount"' in html
    assert 'id="local-amount"' in html
    assert 'id="rail-amount" type="number" min="0" step="0.01" placeholder="待识别" readonly' in html
    assert 'id="hotel-amount" type="number" min="0" step="0.01" placeholder="待识别" readonly' in html
    assert 'id="meal-amount" type="number" min="0" step="0.01" placeholder="待识别" readonly' in html
    assert 'id="local-amount" type="number" min="0" step="0.01" placeholder="待识别" readonly' in html
    assert "function syncDetectedAmounts()" in html
    assert "grid-template-columns: max-content minmax(92px, 132px)" in html
    assert "submitted_work_item_ids: submittedWorkItemIds" in html
    assert "function showManualUploadCategory(expenseCategory)" in html
    assert "showManualUploadCategory(payload.classification.expense_category)" not in html
    assert "function renderClassificationConfirmation(container, payload)" in html
    assert '"/api/precheck/materials/confirm-classification"' in html
    assert "跨城租车/包车（城市间交通）" in html
    assert "同城租车/包车（市内交通）" in html
    assert "票据已解析为租车费${parsedAmount" in html
    assert "制度没有统一的租车金额封顶" in html
    assert "重复附件已忽略" in html
    assert "文件SHA-256与已上传附件一致" in html
    assert "function removeInspection(" in html
    assert 'className = "material-remove-button"' in html
    assert "金额和材料绑定已重新计算" in html
    assert "pendingClassifications.size > 0" in html
    assert 'check_in: hotelAmount > 0 ? lodgingFacts.checkIn : "2026-10-24"' in html
    assert 'check_out: hotelAmount > 0 ? lodgingFacts.checkOut : "2026-10-26"' in html
    assert 'group.hidden = !manualCategoryFilters.has(group.dataset.expenseCategory)' in html
    assert "住宿发票解析完成" in html
    assert 'id="recognized-empty-row"' in html
    assert 'data-work-item-row="ITEM-HOTEL-01" hidden' in html
    assert "rowVisibility = new Map" in html
    assert "关键字段完整，无需另传清单" in html
    assert "关键字段不足，需清单/订单补充" in html
    assert 'id="lodging-supplement-row"' in html
    assert 'id="upload-hotel-detail-button"' in html
    assert 'id="lodging-check-in"' in html
    assert 'id="lodging-check-out"' in html
    assert 'id="lodging-occupants"' in html
    assert 'id="lodging-rooms"' in html
    assert 'id="lodging-unit-price"' not in html
    assert 'id="lodging-nightly-total"' in html
    assert 'id="lodging-per-person-night"' in html
    assert 'id="meal-supplement-row"' in html
    assert 'id="meal-destination-province"' in html
    assert 'id="meal-trip-start"' in html
    assert 'id="meal-trip-end"' in html
    assert 'id="meal-traveler-count"' in html
    assert 'id="meal-covered-meal-count"' in html
    assert "function mealFactsComplete()" in html
    assert "餐费发票只能证明票面金额" not in html
    assert "发票只能证明票面金额" in html
    assert "function updateLodgingDerivedAmounts()" in html
    assert "hotelAmount / lodgingFacts.nights / lodgingFacts.occupants" in html
    assert "function syncLodgingFacts(" in html
    assert 'material_id: "MANUAL-HOTEL-DETAIL"' in html
    assert 'preprocessing_risk_flags: ["user_declared_fact"]' in html
    assert 'id="work-item-count"' not in html
    assert "文本/OCR受控分类" in html
    assert "inspectionAmountFen" in html
    assert "票面金额未识别，需人工核对" in html
    assert "由 ${amounts.length} 份票据识别并汇总" in html
    assert "上传报销附件" in html
    assert 'id="auto-document-input"' in html
    assert "multiple" in html
    assert 'data-material-type="transport_ticket"' in html
    assert 'data-material-type="lodging_invoice"' in html
    assert 'data-material-type="local_transport_ticket"' in html
    assert 'data-upload-card="local-itinerary"' in html
    assert 'data-material-type="meal_receipt"' in html
    assert html.count('class="expense-upload-group"') == 3
    assert 'data-expense-category="transport"' in html
    assert 'data-expense-category="lodging"' in html
    assert 'data-expense-category="meals"' in html
    assert '"/api/precheck/materials/inspect"' in html
    assert '"/api/precheck/materials/auto-inspect"' in html
    assert "模型语义分类" in html
    assert "三类费用归集" not in html
    assert "不进入差旅预审" in html
    assert "需要时手动指定或纠正材料类型" in html
    assert 'material_gap_strategy: "route_to_review"' in html
    assert "执行OCR" in html
    assert "处理边界：PDF文本层和图片会在服务端真实解析" not in html
    assert "差旅制度域定向 RAG" not in html
    assert "不连接财务支付" not in html


def test_root_redirects_to_the_travel_precheck_platform() -> None:
    with TestClient(app) as client:
        response = client.get("/", follow_redirects=False)

    assert response.status_code == 307
    assert response.headers["location"] == "/precheck"


def test_precheck_page_drives_the_interactive_session_safely() -> None:
    with TestClient(app) as client:
        html = client.get("/precheck").text

    assert 'id="start-demo-button"' in html
    assert html.index('id="start-demo-button"') > html.index(
        'id="submitted-materials"'
    )
    assert "材料解析完成后启动预审" not in html
    assert "请先核对上方自动分类、票面金额和需要补充的字段" not in html
    assert 'id="run-profile"' in html
    assert 'value="live_agent"' in html
    assert "智能预审" in html
    assert "本地规则预审" in html
    assert 'catalogMode: "governed_source"' in html
    assert 'decisionMode: "model"' in html
    assert 'materialReviewMode: "model"' in html
    assert 'catalogMode: "development_demo"' in html
    assert 'decisionMode: "deterministic_local"' in html
    assert 'materialReviewMode: "deterministic_structured"' in html
    assert 'formId: "v2-adjustment-form"' in html
    assert 'id="interaction-content"' in html
    assert 'id="work-items"' in html
    assert 'id="total-confirmable-amount"' not in html
    assert 'fetch(path, options)' in html
    assert '"/api/precheck/source-backed-agent/sessions"' in html
    assert "/responses`" not in html
    assert 'apiRequest("/api/precheck/rag-agent-demo")' not in html
    assert "function buildApplication()" in html
    assert "function itemEvidence(item, application)" in html
    assert "evidence.document_id" in html
    assert "evidence.source_title" in html
    assert "formula_expression" not in html
    assert "制度标准" in html
    assert "预审建议" in html
    assert "function agentSummarySuggestion(item)" in html
    assert "检索范围" in html
    assert "function retrievalRoutingDescription(item, purpose = null)" in html
    assert "未检索其他类别制度" in html
    assert "本次选择" in html
    assert "匹配标准" in html
    assert "预审可确认" in html
    assert "function renderPacketPrecheckTotal(state)" in html
    assert 'approveButton.id = "demo-approve-button"' in html
    assert "确认当前预审结果" in html
    assert "未调用审批接口" not in html
    assert "submitAdjustmentResponse" not in html
    assert "event.preventDefault()" in html
    assert ".textContent" in html
    assert ".replaceChildren(" in html
    assert ".innerHTML" not in html
    assert "未正式提交，未付款" not in html
    assert "function renderTrace(snapshot" in html
    assert "HTTP RAG检索" in html
    assert 'const decisionLabel = snapshot.decision_mode === "model"' in html
    assert '? "模型决策"' in html
    assert "材料语义审查" in html
    assert "模型决策 · ${snapshot.decision_model" not in html
    assert "材料模型 · ${snapshot.material_review_model" not in html
    assert "规则校验全部通过" in html
    assert "Guard 全部通过" not in html
    assert "`状态 v${event.state_version_before}" not in html
    assert "规则程序计算" in html
    assert "人工复核决定" in html
    assert "event.candidates.length" in html
    assert "event.selected_candidate_id" in html
    assert "selected_reason_code" in html
    assert "event.guard_outcome" in html
    assert "state_version_before" not in html
    assert "多个合法候选" in html
    assert "development_demo" in html
    assert "governed_source" in html
    assert "本地制度证据 · 规则预审" in html
    assert "HTTP RAG · 已审核规则绑定" in html
    assert html.index('value="development_demo"') < html.index(
        'value="governed_source"'
    )
    assert 'id="policy-backend-status"' not in html
    assert 'id="catalog-mode-status"' not in html
    assert 'snapshot.policy_backend === "http_rag"' in html
    assert "你当前以人工审批人身份一次性处理整套申请" not in html
    assert "Agent遇到不能安全猜测的信息时暂停并询问" not in html
    assert "Agent原建议确认${money" not in html
    assert "任务目标" not in html
    assert "检查整套差旅申请，形成可审阅的预审草稿" not in html
    assert '[hidden] { display: none !important; }' in html
    assert 'workItems.hidden = state.status !== "active"' in html
    assert "受控状态机 · 可复现" in html
    assert "受约束模型编排 · 真实调用" in html
    assert 'id="material-review-mode"' in html
    assert "结构化受控审查 · 可复现" in html
    assert "受约束模型审查 · 真实调用" in html
    assert 'id="material-review-status"' not in html
    assert 'id="decision-model-status"' not in html
    assert 'id="runtime-call-status"' not in html
    assert "material_review_mode:" in html
    assert "snapshot.material_review_model ??" not in html
    assert "snapshot.decision_model ??" not in html
    assert "snapshot.rag_retrieval_calls" in html
    assert "snapshot.decision_model_calls" in html
    assert "snapshot.material_review_model_calls" in html
    assert "function runtimeCallSummary(snapshot)" not in html
    assert "semantic_review" in html
    assert "uploadedDocuments" in html
    assert "content_sha256" in html
    assert 'value="model" disabled' not in html
    assert "材料判断与金额计算分离" not in html
    assert "定向取回适用标准" in html
    assert 'options.formId ?? "human-review-form"' in html
    assert "申请材料" in html
    assert "应核制度" not in html
    assert "材料检查" in html
    assert "制度判断" in html
    assert "金额判断" in html
    assert "查看原始制度证据" not in html
    assert "无法自动判断" in html
    assert "未自动计算" in html
    assert "function appendUnifiedReviewContext(block, item, application)" in html
    assert "请一次性复核整套申请" in html
    assert "材料齐全且无需核减的项目已默认" in html
    assert "缺少或错放材料的项目" in html
    assert "package-review-" not in html
    assert "提交后直接形成整套复核回执" in html
    assert "提交${snapshot.state.work_items.length}项复核决定" in html
    assert "不核减，按申报金额通过" in html
    assert "接受预审建议" in html
    assert "人工核定其他金额" in html
    assert "退回补充有效制度依据" in html
    assert "不予通过" in html
    assert "人工确认金额（元）" in html
    assert 'amount.min = "0.01"' in html
    assert 'amount.max = (claimedAmount / 100).toFixed(2)' in html
    assert "explicitAdjustmentItemIds" in html
    assert "改用开发演示规则重新预审" not in html
    assert "function submitHumanReviewDecision(event, snapshot)" in html
    assert "整套确认合计" in html
    assert "本次一次性复核" not in html
    assert 'className = "review-receipt-summary"' not in html
    assert "已复核 ${decisions.length} 项：通过 ${approved.length} 项，退回 ${returned.length} 项，不予通过 ${rejected.length} 项。" in html
    assert "申报${money(decision.claimedAmountFen)}" not in html
    assert "automaticTotal" not in html
    assert "沿用Agent已完成的预审结果" not in html
    assert "该回执只保存在当前页面内存中" not in html
    assert "未调用Agent审批接口" not in html
    assert 'data-action="start"' in html
    assert "function resetPrecheckTask()" in html
    assert "uploadedDocuments.clear()" in html
    assert 'startButton.dataset.action = "reset"' in html
    assert "重新开始并清空材料" in html
    assert 'startButton.addEventListener("click", handlePrecheckButtonClick)' in html

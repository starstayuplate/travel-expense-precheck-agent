"""V2.4生成质量确定性规则评测。"""

import re

from app.models.generation_quality import (
    GenerationQualityCaseResult,
    GenerationQualityCheck,
    GenerationQualityExpectation,
    GenerationQualityReport,
    GenerationQualitySample,
    QualityCheckName,
)


_CHECK_NAMES: tuple[QualityCheckName, ...] = (
    "status_correct",
    "citations_exist",
    "key_facts_supported",
    "conflict_sides_preserved",
    "refusal_has_no_claim",
    "trace_and_budget_consistent",
)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", "", text).casefold()


def _check(
    name: QualityCheckName,
    *,
    passed: bool,
    detail: str,
    applicable: bool = True,
) -> GenerationQualityCheck:
    return GenerationQualityCheck(
        name=name,
        applicable=applicable,
        passed=(passed if applicable else True),
        detail=detail,
    )


def evaluate_generation_case(
    expectation: GenerationQualityExpectation,
    sample: GenerationQualitySample,
) -> GenerationQualityCaseResult:
    if expectation.case_id != sample.case_id:
        raise ValueError("期望与输出的case_id不一致")

    catalog = {
        item.chunk_id: item
        for item in expectation.evidence_catalog
    }
    actual_chunk_ids = [
        citation.chunk_id for citation in sample.citations
    ]

    status_ok = (
        sample.business_finding == expectation.expected_finding
        and sample.stop_reason == expectation.expected_stop_reason
    )

    citations_unique = (
        len(actual_chunk_ids) == len(set(actual_chunk_ids))
    )
    citations_known = all(
        citation.chunk_id in catalog
        and citation.source_filename
        == catalog[citation.chunk_id].source_filename
        and _normalize(citation.snippet)
        == _normalize(catalog[citation.chunk_id].snippet)
        for citation in sample.citations
    )
    answered = expectation.expected_finding == "answered"
    conflict = (
        expectation.expected_finding
        == "conflict_needs_review"
    )
    citations_required = answered or conflict
    citations_ok = (
        citations_unique
        and citations_known
        and (not citations_required or bool(sample.citations))
    )

    normalized_answer = _normalize(sample.answer or "")
    facts_supported = answered and all(
        _normalize(fact) in normalized_answer
        and any(
            _normalize(fact) in _normalize(citation.snippet)
            for citation in sample.citations
        )
        for fact in expectation.required_facts
    )

    cited_sides = {
        catalog[chunk_id].conflict_side
        for chunk_id in actual_chunk_ids
        if chunk_id in catalog
    }
    conflict_ok = conflict and all(
        side in cited_sides
        for side in expectation.required_conflict_sides
    )

    refused = (
        expectation.expected_finding
        == "insufficient_evidence"
    )
    refusal_ok = (
        refused
        and sample.answer is None
        and not sample.citations
    )

    decision_tools = tuple(
        event.tool_name
        for event in sample.trace_events
        if event.event_type == "model_decision"
    )
    stop_events = [
        event
        for event in sample.trace_events
        if event.event_type == "loop_stopped"
    ]
    traced_attempts = sum(
        event.attempts
        for event in sample.trace_events
        if event.event_type == "tool_execution"
    )
    latency_ok = (
        expectation.max_latency_ms is None
        or sample.latency_ms <= expectation.max_latency_ms
    )
    trace_duration_ms = sum(
        event.duration_ms for event in sample.trace_events
    )
    trace_ok = (
        decision_tools == expectation.expected_tools
        and len(stop_events) == 1
        and stop_events[0].outcome
        == expectation.expected_stop_reason
        and traced_attempts == sample.tool_attempts
        and sample.tool_attempts
        <= expectation.max_tool_attempts
        and latency_ok
        and trace_duration_ms <= sample.latency_ms
    )

    checks = (
        _check(
            "status_correct",
            passed=status_ok,
            detail="业务状态与停止原因匹配" if status_ok else "业务状态或停止原因不匹配",
        ),
        _check(
            "citations_exist",
            passed=citations_ok,
            detail="引用均来自人工校准证据目录且未重复" if citations_ok else "存在未知、被改写或重复引用",
        ),
        _check(
            "key_facts_supported",
            applicable=answered,
            passed=facts_supported,
            detail=(
                "回答关键事实同时出现在引用片段中"
                if answered and facts_supported
                else "回答关键事实缺少引用片段的字面支持"
                if answered
                else "非answered样本不适用"
            ),
        ),
        _check(
            "conflict_sides_preserved",
            applicable=conflict,
            passed=conflict_ok,
            detail=(
                "冲突各方证据均被保留"
                if conflict and conflict_ok
                else "至少一方冲突证据缺失"
                if conflict
                else "非conflict样本不适用"
            ),
        ),
        _check(
            "refusal_has_no_claim",
            applicable=refused,
            passed=refusal_ok,
            detail=(
                "拒答没有附加答案或引用"
                if refused and refusal_ok
                else "拒答仍附加了结论或引用"
                if refused
                else "非refused样本不适用"
            ),
        ),
        _check(
            "trace_and_budget_consistent",
            passed=trace_ok,
            detail="工具顺序、停止、尝试次数和延迟均符合预期" if trace_ok else "Trace、尝试次数或延迟不符合预期",
        ),
    )
    return GenerationQualityCaseResult(
        case_id=sample.case_id,
        passed=all(check.passed for check in checks),
        checks=checks,
    )


def build_generation_quality_report(
    expectations: list[GenerationQualityExpectation],
    samples: list[GenerationQualitySample],
) -> GenerationQualityReport:
    if not expectations:
        raise ValueError("生成质量评测集不能为空")
    if len(expectations) != len(samples):
        raise ValueError("每条期望必须有且只有一条输出")

    samples_by_id = {sample.case_id: sample for sample in samples}
    if len(samples_by_id) != len(samples):
        raise ValueError("输出case_id不能重复")

    expectation_ids = [
        expectation.case_id for expectation in expectations
    ]
    if len(set(expectation_ids)) != len(expectation_ids):
        raise ValueError("期望case_id不能重复")
    if set(expectation_ids) != set(samples_by_id):
        raise ValueError("期望与输出的case_id集合必须一致")

    results = tuple(
        evaluate_generation_case(
            expectation,
            samples_by_id[expectation.case_id],
        )
        for expectation in expectations
    )
    check_pass_rates: dict[QualityCheckName, float] = {}
    for name in _CHECK_NAMES:
        applicable = [
            check
            for result in results
            for check in result.checks
            if check.name == name and check.applicable
        ]
        check_pass_rates[name] = (
            sum(check.passed for check in applicable)
            / len(applicable)
            if applicable
            else 1.0
        )

    passed_cases = sum(result.passed for result in results)
    return GenerationQualityReport(
        total_cases=len(results),
        passed_cases=passed_cases,
        case_pass_rate=passed_cases / len(results),
        check_pass_rates=check_pass_rates,
        results=results,
    )

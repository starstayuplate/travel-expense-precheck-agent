from app.services.clarification import (
    clarification_question_for_fields,
    missing_travel_fields,
)


def test_lodging_question_reports_each_missing_business_field() -> None:
    assert missing_travel_fields(
        "四级以上专业技术岗位人员出差，住宿费标准是多少？"
    ) == ("城市", "经费类别")


def test_confirmed_city_leaves_only_funding_type() -> None:
    assert missing_travel_fields(
        "原始问题：四级以上专业技术岗位人员出差，住宿费标准是多少？\n"
        "用户已确认条件：去武汉。"
    ) == ("经费类别",)


def test_complete_lodging_question_needs_no_clarification() -> None:
    assert missing_travel_fields(
        "四级以上专业技术岗位人员使用其他经费去武汉，住宿费标准是多少？"
    ) == ()


def test_transport_level_requires_funding_but_not_city() -> None:
    assert missing_travel_fields(
        "其他人员乘高铁G车出差，能坐什么席别？"
    ) == ("经费类别",)


def test_unrelated_question_is_not_over_intercepted() -> None:
    assert missing_travel_fields(
        "参加会议需要提供哪些报销材料？"
    ) == ()


def test_lodging_exception_is_not_mistaken_for_rate_lookup() -> None:
    assert missing_travel_fields(
        "参加会议时由举办单位统一安排住宿、费用自理，"
        "房价超出通常标准可以报吗？"
    ) == ()


def test_clarification_message_lists_only_missing_fields() -> None:
    assert clarification_question_for_fields(
        ("城市", "经费类别")
    ) == "为保证检索条件完整，请补充：城市、经费类别。"


def test_meal_allowance_asks_for_hosted_meals_first() -> None:
    question = "去深圳参加3个公务自然天的会议，伙食补助能发多少？"

    assert missing_travel_fields(question) == ("主办方承担的餐食",)


def test_meal_allowance_then_asks_for_reception_exception() -> None:
    question = (
        "原始问题：去深圳参加3个公务自然天的会议，伙食补助能发多少？\n"
        "用户已确认条件：主办方承担2顿午餐和1顿晚餐，其他餐食不承担。"
    )

    assert missing_travel_fields(question) == (
        "是否适用公务接待工作餐免核减例外",
    )


def test_meal_allowance_is_complete_after_exception_is_confirmed() -> None:
    question = (
        "原始问题：去深圳参加3个公务自然天的会议，伙食补助能发多少？\n"
        "用户已确认条件：主办方承担2顿午餐和1顿晚餐，其他餐食不承担；"
        "这三顿都不属于公务接待安排的一次工作餐例外。"
    )

    assert missing_travel_fields(question) == ()

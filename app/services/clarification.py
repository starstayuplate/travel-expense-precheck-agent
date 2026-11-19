"""在调用模型和RAG前识别少量明确的待补充业务条件。"""

from collections import OrderedDict
import re
from threading import Lock


AMBIGUOUS_REFERENCE_PATTERN = re.compile(
    r"^\s*(?:"
    r"那|这个|这件事|这种情况|它|"
    r"该制度|该规定|上述情况|上述制度|上述规定|"
    r"前面提到的"
    r")[，,\s]*"
    r"(?:需要|要|应该|可以|能否|是否|怎么|如何|"
    r"向谁|由谁|找谁|怎么办|还|又|呢|吗)"
)

CLARIFICATION_QUESTION = (
    "当前问题中的指代对象不明确。请把问题补充完整，"
    "例如：“年假需要向谁申请？”"
)

TRAVEL_CITIES = (
    "北京",
    "上海",
    "广州",
    "深圳",
    "三亚",
    "珠海",
    "武汉",
    "中山",
)

PERSONNEL_MARKERS = (
    "院士",
    "校领导",
    "管理岗位",
    "专业技术岗位",
    "正高级",
    "副高级",
    "正高",
    "副高",
    "教授",
    "其他人员",
    "学生",
)

FUNDING_MARKERS = (
    "竞争性科研经费",
    "其他经费",
    "非竞争性科研经费",
    "行政预算经费",
    "非行政预算经费",
    "附属医院经费",
)

TRANSPORT_MARKERS = (
    "高铁",
    "城际",
    "动车",
    "飞机",
    "轮船",
    "直达",
    "特快",
    "快速",
)


def clarification_question_for(
    question: str,
    *,
    has_prior_turn: bool,
) -> str | None:
    """只拦截没有历史可以消解的明显指代型追问。"""

    if has_prior_turn:
        return None

    if AMBIGUOUS_REFERENCE_PATTERN.match(question):
        return CLARIFICATION_QUESTION

    return None


def missing_travel_fields(question: str) -> tuple[str, ...]:
    """识别差旅标准题中无法由检索安全猜测的显式条件。

    这里只处理稳定、可解释的业务字段，不调用模型，也不根据Gold答案
    推断。其他问题继续交给正常RAG链路。
    """

    clean = question.strip()
    missing: list[str] = []
    asks_lodging_standard = (
        any(
            marker in clean
            for marker in (
                "住宿费标准",
                "住宿标准",
                "住宿费限额",
                "住宿限额",
            )
        )
        or ("住宿费" in clean and "多少" in clean)
    )
    asks_transport_level = (
        any(marker in clean for marker in TRANSPORT_MARKERS)
        and any(
            marker in clean
            for marker in ("席别", "等级", "能坐", "可坐", "可乘坐")
        )
    )
    asks_meal_allowance_amount = (
        "伙食补助" in clean
        and any(marker in clean for marker in ("多少", "能发", "金额"))
    )

    if asks_lodging_standard:
        if not any(marker in clean for marker in PERSONNEL_MARKERS):
            missing.append("人员岗位职级")
        if not any(city in clean for city in TRAVEL_CITIES):
            missing.append("城市")
        if not any(marker in clean for marker in FUNDING_MARKERS):
            missing.append("经费类别")

    if asks_transport_level:
        if not any(marker in clean for marker in PERSONNEL_MARKERS):
            missing.append("人员岗位职级")
        if not any(marker in clean for marker in FUNDING_MARKERS):
            missing.append("经费类别")

    if asks_meal_allowance_amount:
        meal_arrangement_known = (
            "主办方" in clean
            and any(
                marker in clean
                for marker in ("承担", "提供", "不承担")
            )
        )
        exception_known = (
            "公务接待" in clean
            and "工作餐" in clean
        )
        # 先问实际承担的餐食，再判断是否需要追问例外，避免一次
        # 把用户尚无法判断的两个问题同时抛出。
        if not meal_arrangement_known:
            missing.append("主办方承担的餐食")
        elif not exception_known:
            missing.append("是否适用公务接待工作餐免核减例外")

    return tuple(dict.fromkeys(missing))


def clarification_question_for_fields(
    fields: tuple[str, ...],
) -> str:
    if not fields:
        raise ValueError("待补充字段不能为空")
    if fields == ("指代对象",):
        return CLARIFICATION_QUESTION
    return (
        "为保证检索条件完整，请补充："
        + "、".join(fields)
        + "。"
    )


class InMemoryAgentSessionRegistry:
    """有界记录哪些会话已产生过可供追问的RAG结果。"""

    def __init__(self, max_sessions: int = 1000) -> None:
        if max_sessions <= 0:
            raise ValueError("max_sessions必须大于0")

        self._max_sessions = max_sessions
        self._sessions: OrderedDict[
            tuple[str, str],
            None,
        ] = OrderedDict()
        self._lock = Lock()

    def has_prior_turn(
        self,
        *,
        mode: str,
        session_id: str,
    ) -> bool:
        key = (mode, session_id)
        with self._lock:
            return key in self._sessions

    def mark_prior_turn(
        self,
        *,
        mode: str,
        session_id: str,
    ) -> None:
        key = (mode, session_id)
        with self._lock:
            self._sessions[key] = None
            self._sessions.move_to_end(key)
            while len(self._sessions) > self._max_sessions:
                self._sessions.popitem(last=False)

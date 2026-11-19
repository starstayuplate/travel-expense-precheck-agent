"""Local PII redaction before reimbursement text crosses the model boundary."""

from __future__ import annotations

import re


REDACTED = "[已脱敏]"
SENSITIVE_KEY_FIELDS = frozenset(
    {
        "invoice_number",
        "invoice_code",
        "taxpayer_id",
        "buyer_taxpayer_id",
        "seller_taxpayer_id",
        "identity_number",
        "passenger_name",
        "phone_number",
    }
)

_IDENTIFIER_LABELS = (
    "发票号码",
    "发票代码",
    "纳税人识别号",
    "统一社会信用代码",
    "身份证号码",
    "身份证号",
    "证件号码",
    "手机号码",
    "联系电话",
)
_PERSON_LABELS = (
    "旅客姓名",
    "出行人",
    "乘车人",
    "收款人",
    "复核人",
    "开票人",
)
_ORGANIZATION_LABELS = (
    "购买方名称",
    "销售方名称",
    "购买方信息",
    "销售方信息",
)


def redact_material_text(text: str) -> str:
    """Remove common invoice identifiers while retaining audit semantics.

    Amounts, dates, material keywords and calculation facts are intentionally
    preserved.  The function is deterministic and runs locally before model
    requests are assembled.
    """

    value = text
    identifier_labels = "|".join(map(re.escape, _IDENTIFIER_LABELS))
    value = re.sub(
        rf"((?:{identifier_labels})\s*[:：]?\s*)[0-9A-Za-z-]{{6,}}",
        rf"\1{REDACTED}",
        value,
        flags=re.IGNORECASE,
    )

    person_labels = "|".join(map(re.escape, _PERSON_LABELS))
    value = re.sub(
        rf"((?:{person_labels})\s*[:：]?\s*)[^\s,，;；|]{{2,24}}",
        rf"\1{REDACTED}",
        value,
    )

    organization_labels = "|".join(map(re.escape, _ORGANIZATION_LABELS))
    value = re.sub(
        rf"((?:{organization_labels})\s*[:：]?\s*)[^\n;；]{{2,80}}",
        rf"\1{REDACTED}",
        value,
    )

    value = re.sub(r"(?<!\d)1[3-9]\d{9}(?!\d)", REDACTED, value)
    value = re.sub(
        r"(?<![0-9A-Za-z])[0-9A-Za-z]{18}(?![0-9A-Za-z])",
        REDACTED,
        value,
    )
    value = re.sub(r"(?<!\d)\d{15,24}(?!\d)", REDACTED, value)
    return value


from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

from app.services.openai_material_classifier import OpenAIMaterialClassifier


def test_classifier_receives_locally_redacted_ocr_text() -> None:
    captured = {}

    class Responses:
        async def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                output=[
                    SimpleNamespace(
                        type="function_call",
                        name="submit_material_classification",
                        arguments=json.dumps(
                            {
                                "material_type": "meal_receipt",
                                "confidence": 0.9,
                                "rationale": "餐饮服务字段明确。",
                            },
                            ensure_ascii=False,
                        ),
                    )
                ]
            )

    classifier = OpenAIMaterialClassifier(
        client=SimpleNamespace(responses=Responses()),
        model="test-model",
    )
    result = asyncio.run(
        classifier(
            "发票号码：26442000001586153086 出行人：张三 "
            "餐饮服务 价税合计51.00元"
        )
    )

    assert result.material_type == "meal_receipt"
    assert "26442000001586153086" not in captured["input"]
    assert "张三" not in captured["input"]
    assert "餐饮服务" in captured["input"]
    assert "51.00元" in captured["input"]

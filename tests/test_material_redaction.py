from app.models.source_backed_precheck_input import TravelMaterialInput
from app.services.material_redaction import redact_material_text
from app.services.source_backed_material_reviewer import _material_evidence_text


def test_redaction_removes_invoice_and_identity_fields_but_keeps_amount() -> None:
    text = (
        "发票号码：26442000001586153086 开票日期：2026年02月09日 "
        "购买方名称：测试科技有限公司；纳税人识别号：91440112MACF566L60 "
        "出行人：张三 身份证号：440101199001011234 "
        "价税合计（小写）51.00元"
    )

    redacted = redact_material_text(text)

    assert "26442000001586153086" not in redacted
    assert "91440112MACF566L60" not in redacted
    assert "张三" not in redacted
    assert "440101199001011234" not in redacted
    assert "2026年02月09日" in redacted
    assert "51.00元" in redacted


def test_model_evidence_omits_sensitive_structured_fields_and_filename() -> None:
    material = TravelMaterialInput(
        material_id="DOC-REDACTION-01",
        work_item_id="ITEM-MEAL-01",
        material_type="meal_receipt",
        present=True,
        key_fields=(
            {"name": "invoice_number", "value": "12345678901234567890"},
            {"name": "invoice_amount_fen", "value": 5100},
        ),
        extracted_text="开票人：张三 价税合计51.00元",
        declaration_source="document_ingestion",
        ingestion_id="material-ingestion-000000000000000000000001",
        original_filename="张三餐费发票.pdf",
        media_type="application/pdf",
        content_sha256="a" * 64,
        extraction_method="pdf_text",
        invoice_verification_status="not_configured",
    )

    evidence = _material_evidence_text(material)

    assert "张三" not in evidence
    assert "12345678901234567890" not in evidence
    assert "张三餐费发票.pdf" not in evidence
    assert "invoice_amount_fen=5100" in evidence
    assert "价税合计51.00元" in evidence

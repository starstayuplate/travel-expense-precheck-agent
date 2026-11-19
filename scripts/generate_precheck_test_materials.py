"""Generate clearly fictional reimbursement materials for local precheck testing.

The output deliberately avoids official invoice/ticket layouts and carries a large
"test only" watermark.  It is intended for the /precheck material upload workflow.
"""

from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path
from textwrap import wrap

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output" / "pdf" / "precheck-test-materials"
OUTPUT_DIR = DEFAULT_OUTPUT_DIR
FONT_PATH = Path("C:/Windows/Fonts/simhei.ttf")
PDF_FONT_PATH = Path("C:/Windows/Fonts/Deng.ttf")
FONT_NAME = "PrecheckDeng"
WATERMARK = "仅供测试 · 非真实凭证"


def image_font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT_PATH), size)


def draw_watermark(draw: ImageDraw.ImageDraw, size: tuple[int, int]) -> None:
    width, height = size
    font = image_font(54)
    layer = Image.new("RGBA", size, (255, 255, 255, 0))
    layer_draw = ImageDraw.Draw(layer)
    text_box = layer_draw.textbbox((0, 0), WATERMARK, font=font)
    text_width = text_box[2] - text_box[0]
    for y in range(-100, height + 200, 280):
        for x in range(-250, width + 300, 700):
            layer_draw.text((x, y), WATERMARK, font=font, fill=(220, 38, 38, 22))
    rotated = layer.rotate(18, resample=Image.Resampling.BICUBIC)
    draw._image.alpha_composite(rotated)  # type: ignore[attr-defined]


def save_test_card(
    filename: str,
    title: str,
    subtitle: str,
    rows: list[tuple[str, str]],
    amount: str,
) -> Path:
    width, height = 1600, 1040
    image = Image.new("RGBA", (width, height), "white")
    draw = ImageDraw.Draw(image)

    navy = "#0F2442"
    blue = "#1769E0"
    muted = "#58708F"
    light = "#EAF2FB"
    red = "#B42318"

    draw.rounded_rectangle((45, 45, width - 45, height - 45), radius=28, fill="#F8FBFF", outline="#A9BED7", width=3)
    draw.rectangle((45, 45, width - 45, 190), fill=navy)
    draw.text((85, 75), title, font=image_font(52), fill="white")
    draw.text((85, 140), subtitle, font=image_font(26), fill="#DCE9F8")
    draw.rounded_rectangle((width - 500, 78, width - 95, 162), radius=18, fill="#FFF3F1")
    draw.text((width - 465, 100), WATERMARK, font=image_font(28), fill=red)

    y = 245
    label_font = image_font(28)
    value_font = image_font(34)
    for label, value in rows:
        draw.text((95, y), label, font=label_font, fill=muted)
        draw.text((390, y - 5), value, font=value_font, fill=navy)
        draw.line((95, y + 62, width - 95, y + 62), fill="#D7E1EC", width=2)
        y += 105

    draw.rounded_rectangle((95, height - 225, width - 95, height - 110), radius=20, fill=light)
    draw.text((130, height - 202), "申报金额", font=label_font, fill=muted)
    draw.text((390, height - 212), amount, font=image_font(48), fill=blue)
    draw.text((95, height - 82), "合成测试数据，不具有报销、税务或乘车凭证效力", font=image_font(24), fill=red)

    draw_watermark(draw, image.size)
    output = OUTPUT_DIR / filename
    image.convert("RGB").save(output, quality=94)
    return output


def save_scanned_test_pdf(
    filename: str,
    title: str,
    subtitle: str,
    rows: list[tuple[str, str]],
    amount: str,
) -> Path:
    """Create a scan-style PDF so the ingestion path exercises real OCR."""
    pixel_width, pixel_height = 1240, 1754
    image = Image.new("RGBA", (pixel_width, pixel_height), "white")
    draw = ImageDraw.Draw(image)
    navy = "#0F2442"
    muted = "#58708F"
    blue = "#1769E0"
    red = "#B42318"

    draw.rectangle((0, 0, pixel_width, 205), fill=navy)
    draw.text((75, 62), title, font=image_font(48), fill="white")
    draw.text((75, 136), subtitle, font=image_font(24), fill="#DCE9F8")
    draw.rounded_rectangle((790, 70, 1165, 148), radius=16, fill="#FFF1F0")
    draw.text((825, 93), WATERMARK, font=image_font(25), fill=red)

    y = 275
    for label, value in rows:
        draw.text((82, y), label, font=image_font(27), fill=muted)
        lines = wrap(value, width=33) or [value]
        for index, line in enumerate(lines):
            draw.text((305, y - 4 + index * 42), line, font=image_font(31), fill=navy)
        row_height = max(96, 50 + 42 * len(lines))
        draw.line((82, y + row_height - 24, 1158, y + row_height - 24), fill="#D7E1EC", width=2)
        y += row_height

    panel_y = min(max(y + 20, 1310), 1450)
    draw.rounded_rectangle((82, panel_y, 1158, panel_y + 110), radius=18, fill="#EAF2FB")
    draw.text((118, panel_y + 30), "申报金额", font=image_font(27), fill=muted)
    draw.text((315, panel_y + 20), amount, font=image_font(42), fill=blue)
    draw.text((82, 1640), "合成测试数据，不具有报销、税务或乘车凭证效力", font=image_font(23), fill=red)
    draw_watermark(draw, image.size)

    buffer = BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    buffer.seek(0)
    output = OUTPUT_DIR / filename
    pdf = canvas.Canvas(str(output), pagesize=A4, invariant=1)
    pdf.setTitle(f"Precheck synthetic test material - {filename}")
    pdf.setAuthor("Precheck test material generator")
    pdf.drawImage(ImageReader(buffer), 0, 0, width=A4[0], height=A4[1])
    pdf.showPage()
    pdf.save()
    return output


def setup_pdf(filename: str, title: str, material_id: str) -> tuple[canvas.Canvas, Path, float, float]:
    output = OUTPUT_DIR / filename
    width, height = A4
    pdf = canvas.Canvas(str(output), pagesize=A4, invariant=1)
    pdf.setTitle(title)
    pdf.setAuthor("Precheck test material generator")
    pdf.setSubject("Synthetic reimbursement test material - not a real credential")

    pdf.setFillColor(HexColor("#0F2442"))
    pdf.rect(0, height - 92, width, 92, stroke=0, fill=1)
    pdf.setFillColorRGB(1, 1, 1)
    pdf.setFont(FONT_NAME, 22)
    pdf.drawString(42, height - 52, title)
    pdf.setFont(FONT_NAME, 10)
    pdf.drawString(42, height - 75, f"材料编号：{material_id}  |  合成测试材料")

    pdf.saveState()
    pdf.setFillColor(HexColor("#FECACA"))
    pdf.translate(width / 2, height / 2)
    pdf.rotate(28)
    pdf.setFont(FONT_NAME, 28)
    pdf.drawCentredString(0, 0, WATERMARK)
    pdf.restoreState()
    return pdf, output, width, height


def draw_pdf_rows(pdf: canvas.Canvas, rows: list[tuple[str, str]], start_y: float) -> float:
    navy = HexColor("#0F2442")
    muted = HexColor("#58708F")
    rule = HexColor("#D7E1EC")
    y = start_y
    for label, value in rows:
        pdf.setFont(FONT_NAME, 10)
        pdf.setFillColor(muted)
        pdf.drawString(52, y, label)
        pdf.setFont(FONT_NAME, 12)
        pdf.setFillColor(navy)
        lines = wrap(value, width=42) or [value]
        for index, line in enumerate(lines):
            pdf.drawString(145, y - index * 18, line)
        y -= max(54, 30 + 18 * len(lines))
        pdf.setStrokeColor(rule)
        pdf.line(52, y + 18, A4[0] - 52, y + 18)
    return y


def finish_pdf(pdf: canvas.Canvas, width: float) -> None:
    pdf.setFillColor(HexColor("#FFF1F0"))
    pdf.roundRect(42, 44, width - 84, 48, 8, stroke=0, fill=1)
    pdf.setFillColor(HexColor("#B42318"))
    pdf.setFont(FONT_NAME, 10)
    pdf.drawCentredString(width / 2, 63, "本页为软件功能测试材料，不是真实发票、车票或报销凭证")
    pdf.showPage()
    pdf.save()


def create_hotel_invoice_pdf() -> Path:
    return save_scanned_test_pdf(
        "02-hotel-invoice-test.pdf",
        "住宿费用合成测试单据",
        "TEST-HOTEL-INVOICE-01 / 扫描件式PDF",
        [
            ("开具方", "武汉测试酒店（非真实主体）"),
            ("购买方", "测试单位（非真实主体）"),
            ("发票号码", "TESTHT20261024001"),
            ("开票日期", "2026-11-12"),
            ("项目名称", "住宿服务"),
            ("住宿城市", "武汉市"),
            ("入住日期", "2026-11-10"),
            ("离店日期", "2026-11-12"),
            ("房间及人数", "1间 · 1人 · 共2晚"),
        ],
        "价税合计：1180.00元（人民币）",
    )


def create_meal_itinerary_pdf() -> Path:
    return save_scanned_test_pdf(
        "04-meal-itinerary-test.pdf",
        "差旅行程与供餐情况说明",
        "TEST-MEAL-ITINERARY-01 / 合成测试扫描件式PDF",
        [
            ("出差人员", "测试旅客"),
            ("目的地", "湖北省武汉市"),
            ("出差日期", "2026-11-10 至 2026-11-12，共3个自然日"),
            ("行程目的", "软件演示与材料审查流程测试"),
            ("供餐情况", "2026-11-11 由主办方提供午餐1餐；其余餐次未提供"),
            ("计算线索", "100元/人/天 × 3天 - 提供午餐1餐扣减40元"),
            ("备注", "本说明只用于验证OCR、材料审查和限额计算。"),
        ],
        "餐费补助申报金额：300.00元（人民币）",
    )


def write_readme() -> Path:
    output = OUTPUT_DIR / "README.md"
    output.write_text(
        """# 合成预审测试材料

这组文件专门用于 `/precheck` 页面材料上传测试，全部为合成数据，并带有“仅供测试 · 非真实凭证”标记。

| 页面材料槽位 | 上传文件 | 关联工作项 | 预期重点 |
| --- | --- | --- | --- |
| 铁路电子客票 | `01-rail-ticket-test.png` | ITEM-RAIL-01 | 广州南到武汉、高铁/城际、二等座、¥463.50 |
| 住宿发票 | `02-hotel-invoice-test.pdf` | ITEM-HOTEL-01 | 发票字段与¥1,180.00；外部验真未配置时应提示人工核验 |
| 住宿明细清单 | `03-hotel-itemized-bill-test.png` | ITEM-HOTEL-01 | 武汉、2晚、1人、1间、¥590/晚、合计¥1,180.00 |
| 行程与供餐说明 | `04-meal-itinerary-test.pdf` | ITEM-MEAL-01 | 3个自然日、主办方提供午餐1餐、申报¥300.00 |
| 市内交通票据 | `05-local-transport-ticket-test.png` | ITEM-TAXI-01 | 武汉站到测试酒店、申报¥86.00 |

建议按编号依次上传。住宿申报会测试限额核减（¥1,180.00 → ¥800.00），餐费会测试供餐扣减（¥300.00 → ¥260.00）。铁路与市内交通用于测试全额确认路径。

这些文件不是现实票据，不得用于报销、乘车、税务或任何真实业务。
""",
        encoding="utf-8",
    )
    return output


def generate_materials(output_dir: Path = DEFAULT_OUTPUT_DIR) -> tuple[Path, ...]:
    """Generate the synthetic material set into an explicit directory."""

    global OUTPUT_DIR
    OUTPUT_DIR = output_dir.resolve()
    if not FONT_PATH.exists():
        raise FileNotFoundError(f"Chinese font not found: {FONT_PATH}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pdfmetrics.registerFont(TTFont(FONT_NAME, str(PDF_FONT_PATH)))

    outputs = (
        save_test_card(
            "01-rail-ticket-test.png",
            "铁路电子客票 · 合成测试样本",
            "TEST-RAIL-01 / 非真实乘车凭证",
            [
                ("旅客", "测试旅客"),
                ("行程", "广州南 → 武汉"),
                ("乘车日期", "2026-11-10"),
                ("列车类型", "高铁/城际"),
                ("席别", "二等座"),
                ("票据数量", "1张"),
            ],
            "票价：463.50元（人民币）",
        ),
        create_hotel_invoice_pdf(),
        save_test_card(
            "03-hotel-itemized-bill-test.png",
            "住宿明细清单 · 合成测试样本",
            "TEST-HOTEL-BILL-01 / 非真实酒店账单",
            [
                ("住宿城市", "武汉市"),
                ("入住日期", "2026-11-10"),
                ("离店日期", "2026-11-12"),
                ("住宿人", "测试旅客 · 1人"),
                ("房间", "1间 · 共2晚"),
                ("房价", "人民币590.00元/间/晚 × 2晚"),
            ],
            "合计金额：1180.00元（人民币）",
        ),
        create_meal_itinerary_pdf(),
        save_test_card(
            "05-local-transport-ticket-test.png",
            "市内交通电子行程单 · 合成测试样本",
            "TEST-LOCAL-TRANSIT-01 / 非真实交通票据",
            [
                ("乘客", "测试旅客"),
                ("日期", "2026-11-10"),
                ("起点", "武汉站"),
                ("终点", "武汉测试酒店"),
                ("方式", "网约车 · 票据1张"),
                ("支付状态", "已支付（测试）"),
            ],
            "实付金额：86.00元（人民币）",
        ),
        write_readme(),
    )
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate fictional reimbursement materials for precheck testing.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Target directory. Defaults to the local ignored test output.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = generate_materials(args.output_dir)
    print("\n".join(str(path) for path in outputs))


if __name__ == "__main__":
    main()

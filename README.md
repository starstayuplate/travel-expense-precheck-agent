# Travel Expense Pre-Review Agent

一个把票据解析、制度检索、规则计算和人工复核串联起来的差旅报销预审工作台。系统形成的是可追溯的业务建议，不自动执行正式审批、付款或报销。

## 核心能力

- 材料解析：识别 PDF / 图片票据的材料类型、金额与关键字段。
- 制度检索：通过独立 HTTP RAG 服务检索适用制度及来源证据。
- 确定性计算：金额上限、缺失材料与规则冲突由程序规则计算，不交给模型猜测。
- 受控 Agent：工具选择、候选制度、材料审查和状态迁移均保留审计轨迹。
- 人工边界：证据不足、字段不完整、规则冲突或高风险结果转交人工确认。

## 工作流

```text
报销材料
  -> OCR / 文本解析与材料分类
  -> 用户补充缺失事实
  -> HTTP RAG 检索制度证据
  -> 材料完整性检查
  -> 确定性额度计算与规则校验
  -> 形成预审建议与审计轨迹
  -> 人工复核
```

主要技术：FastAPI、RapidOCR、Pydantic、HTTP RAG、状态机、确定性规则引擎。

## 评估摘要

- 3 份经过脱敏处理的真实发票样例用于验证材料分类与金额提取。
- 合成材料用于固定业务场景的端到端回归，保证结果可重复。
- 3 轮回归共执行 378 次材料检查、711 次决策；每轮覆盖 60 个费用项 / 24 个申请。
- 受控测试中未出现越过人工边界的自动批准。

指标来自仓库内固定演示数据与回归脚本，不代表任何真实组织的正式审批结果。

## 示例材料

- [`demo/redacted-real-materials/`](demo/redacted-real-materials/)：经过脱敏处理的真实大巴、酒店和餐费发票，用于展示真实票面解析能力。
- [`demo/portfolio-v1/materials/`](demo/portfolio-v1/materials/)：明确标注为测试用途的合成材料，用于完整预审流程和确定性回归。

真实样例与合成材料分开保存，避免把合成回归数据表述为真实业务票据。

## 本地运行

要求：Python 3.11；制度检索模式需要同时运行 [Enterprise Knowledge Base RAG](https://github.com/starstayuplate/enterprise-knowledge-base-rag)。

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env
uvicorn app.main:app --reload --port 8001
```

- API: `http://127.0.0.1:8001`
- 预审演示页: `http://127.0.0.1:8001/precheck`

默认示例使用仓库中的合成 / 脱敏材料。若启用模型审查或第三方验真，请在本地 `.env` 中配置自己的服务与密钥。

## Docker

```bash
docker build -t travel-expense-precheck-agent .
docker run --rm -p 127.0.0.1:8001:8001 --env-file .env travel-expense-precheck-agent
```

## 数据边界

仓库仅包含 3 份经过脱敏处理的真实发票样例，不包含未脱敏原件、个人身份信息、报销人信息、生产审批记录或模型密钥。票面中的企业名称、税号、发票号码、日期和开票人均已遮盖；其余演示材料为合成数据。运行时输入、输出、检查点和日志均被 `.gitignore` 排除。


# 差旅预审演示模式案例包

本目录是后续本地演示与容器部署的唯一材料白名单。所有票据均由脚本生成，带有“仅供测试 · 非真实凭证”水印，不对应真实个人、企业、交易或税务记录。

## 五类固定案例

1. `DEMO-01-NORMAL`：上传铁路票和市内交通票，演示材料识别、制度取证和据实确认。
2. `DEMO-02-REDUCTION`：上传住宿发票及明细，演示申报1180元、按限额核减至800元并等待人工确认。
3. `DEMO-03-MISSING`：只上传住宿明细，演示缺少住宿发票时要求补充材料且不计算金额。
4. `DEMO-04-DUPLICATE`：将同一铁路票上传两次，演示SHA-256重复检测和金额不重复累计。
5. `DEMO-05-CONFLICT`：询问“加班晚餐可以报销多少，需要什么材料？”，演示冲突来源展示和转人工复核。

## 文件说明

- `cases.json`：案例输入、预期行为及安全边界。
- `materials/`：可上传的合成PDF和图片。
- `manifest.json`：构建脚本生成的文件大小、媒体类型及SHA-256。
- `runtime/`：Agent运行所需、经复核并纳入哈希清单的规则目录；不包含封存评测答案。

## 重新生成与校验

在 `travel-expense-precheck-agent` 目录执行：

```powershell
.\.venv\Scripts\python.exe .\scripts\build_portfolio_demo_package.py
.\.venv\Scripts\python.exe .\scripts\verify_portfolio_demo_package.py
```

校验通过后，后续发布流程只能从本目录复制演示材料；不得改为复制仓库中的 `input/`、`output/`、`.tmp/` 或封存评测集。

## 安全边界

- 页面必须标注“演示模式”。
- 系统只输出预审建议，不执行正式审批、提交、付款或报销。
- 正常案例同样保留人工最终确认，不把模型输出视为业务决定。
- 缺材料、重复票据和制度冲突场景不得自动放行。

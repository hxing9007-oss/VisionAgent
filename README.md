# VisionAgent

VisionAgent 是一个面向 Windows 的多模态文档助手。它把「读文件、找技能、调用工具、核对产物」串成一条本地工作流。你可以用自然语言描述要处理的资料和交付格式，程序负责解析文档、执行工具并记录结果。

## 能做什么

- **读取文档与图片**：解析 PDF、DOCX、PPTX 和表格；对扫描页、图片和部分嵌入图像使用 RapidOCR。
- **检索技能和规划任务**：通过 `SKILL.md` 管理技能，结合关键词、BM25 和可选的 Embedding 检索，使用 RRF 合并候选。
- **执行与验证**：Agent Loop 选择工具并校验参数；按任务生成 Word、Excel 等产物，并对支持的产物进行回读核验。
- **跟踪进度**：SQLite 保存会话和任务事件；FastAPI 通过 SSE 推送进度。
- **限制访问范围**：工作区限定文件范围，部分操作需要确认；支持用 Windows DPAPI 保存模型连接凭据。

## 快速开始

推荐使用 Windows 11 与 Python 3.12。在仓库根目录运行：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\Check-Environment.cmd
.\Start-VisionAgent.cmd
```

也可通过 `.\.venv\Scripts\python.exe main.py desktop` 启动。涉及模型的任务需要配置可用的模型后端；默认指向本机 Ollama（`http://127.0.0.1:11434`），可在应用中选择文本和视觉模型。图片理解需选支持图像输入的模型；OCR 提取文字不等同于视觉理解。如果配置外部模型，请先确认哪些内容可以发送给该服务。

### 用示例文件试一次

```powershell
.\.venv\Scripts\python.exe main.py demo .\demo-workspace
```

在应用中把生成的目录设为工作区，然后尝试：「读取 `intake.csv`，整理出姓名和部门，导出一个 Word 报告。」打开生成的文件，对照原始表格核对字段。

## 后端结构

```text
main.py                    桌面、独立 API、示例与评估入口
src/vision/
  documents.py, media.py    文档解析、图片与 OCR
  skills/, retrieval.py    技能定义与混合检索
  planning.py, agent_loop.py
                           规划、工具调用与执行循环
  tools.py, verification.py 工具注册和结果验证
  workspace.py, model_access.py
                           工作区访问与模型凭据
  api.py, memory.py        FastAPI、SSE 与会话事件
tests/                     回归与验收测试
```

测试入口：`.\.venv\Scripts\python.exe -m unittest discover -s tests`。完整桌面或模型验收还取决于 Windows 桌面环境及已配置的模型，不以回归结果代替。

仓库不包含虚拟环境、模型权重、个人工作区、会话数据库、凭据或本地运行输出。


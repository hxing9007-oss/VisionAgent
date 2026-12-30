# VisionAgent

VisionAgent 是面向 Windows 的多模态 AI Agent 桌面应用。它将文档和图片感知、知识检索、任务规划、工具执行、审批与结果回读结合在同一应用中，适合探索本地大模型应用和智能办公工作流。

## 核心功能

- **多模态感知与模型路由**：解析 PDF、DOCX、PPTX、表格和图片；支持 RapidOCR、模型能力检查、文本和视觉模型选择及推理进度记录。
- **本地知识库（RAG）**：文档分块、FAISS 向量检索、关键词与 BM25、RRF 融合及可选重排。支持定位文件、页码、工作表行号或原文证据，并在导出报告前核对引用。
- **智能任务规划与工具执行**：通过 SKILL.md 定义技能，结合混合检索选择候选；Agent Loop 使用结构化参数、工具校验、步骤状态、审批和产物回读。
- **Word 创建与交付**：支持按主题起草、直接正文、同一会话完整回答和显式空白文档；预览后批准新建 DOCX，对标题、正文和段落样式进行回读检查，失败请求在适用条件下可重试。
- **动态技能和 MCP**：支持受限数据表达式技能的草稿、固定测试、隔离执行和审批注册；可接入内置 stdio MCP 与符合约束的 Streamable HTTP 服务。发现工具后还需逐项授权，实际调用需核对本次参数。
- **长期记忆与安全控制**：支持用户确认的偏好、任务经验、记忆管理、数据来源区分、可疑指令隔离、工作区限制、外部模型数据授权与审计。Windows DPAPI 用于保护模型密钥。
- **评测与可观测性**：提供自动化测试、合成任务和安全策略对照、检索及模型相关评测、SSE 进度以及模型调用统计。策略测试用于检查特定合成用例，不代表对所有安全风险的保证。

## 快速开始

推荐 Windows 11、Python 3.12 及 Edge WebView2。在仓库根目录运行：

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\Check-Environment.cmd
.\Start-VisionAgent.cmd
~~~

也可通过 `.\.venv\Scripts\python.exe main.py desktop` 启动。涉及本地模型的功能需要预先安装 Ollama 与对应模型；默认文本、视觉及向量配置分别为 `qwen3:1.7b`、`qwen3-vl:2b`、`bge-m3:latest`。在设置中可以修改。如果模型或 OCR 权重未安装，请按需准备，注意本机内存与显存限制。配置外部模型前先确认授权范围。

### 用合成资料试一次

~~~powershell
.\.venv\Scripts\python.exe main.py demo "$env:TEMP\VisionAgent-Sample"
~~~

在应用中授权生成的样例目录：

1. 读取样例文件并生成 Word 报告，核对预览、执行结果和最终文件。
2. 在知识库导入样例文档，询问具体内容并展开来源。
3. 对同一会话中的检索结果追问，尝试将其导出；确认后再执行。也可以输入“生成一份介绍人工智能的 Word 文档”，核对预览后批准。
4. 在技能与工具中检视 MCP 功能、工具许可或数据技能测试；在自动化评测与安全中心查看运行记录。

## 后端结构

~~~text
main.py                           桌面、API、示例和评测入口
src/vision/
  documents.py, processing.py    文档解析与证据处理
  media.py, model.py              图像、模型调用与路由
  knowledge.py, retrieval.py      知识库和混合检索
  skills/, planning.py
  agent_loop.py, engine.py        技能、任务规划与执行
  skill_studio.py, isolation.py   技能草稿及受限运行
  connectors.py, mcp_client.py
  mcp_server.py                   MCP 服务和工具授权
  memory.py, recall.py            会话和长期记忆
  policy.py, workspace.py
  model_access.py                 来源控制、权限与凭据
  tools.py, verification.py       工具注册与回读验证
  writing.py                     Word 请求来源及正文路由
  benchmarks.py, safety_lab.py    合成用例与策略评测
  api.py, extension_api.py        FastAPI 与 SSE
tests/                            回归与验收测试
~~~

## 测试与限制

常规回归：

~~~powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
~~~

评测入口：`.\.venv\Scripts\python.exe main.py evaluate --help`。完整模型与桌面验收取决于实际模型、OCR 权重、Windows 交互环境和硬件，代码中存在测试并不代表每个环境都已通过全量验证。策略对照仅使用合成用例，不能替代生产环境安全评估。

外部 MCP 服务及软件操作可能存在不可撤销副作用，请核对服务、授权范围与具体参数。数据库并非整体加密，请按本机账户权限保管。

本公开仓库仅发布筛选后的源码、依赖、说明及两份内置合成测试定义，不包含虚拟环境、模型权重、个人工作区、业务知识库、会话数据库、凭据或运行输出。

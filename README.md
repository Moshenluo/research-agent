# 🔬 研知通 · Research KB RAG Agent

你的 Obsidian 科研知识库智能助手 — 搜索、检索、对话学习。

## 功能

- **💬 对话问答**：基于 RAG 的智能问答，自动识别意图、分层检索、带来源引用
- **🔍 语义搜索**：直接检索知识库内容，按类型过滤
- **📊 知识库浏览**：可视化查看知识库统计和内容

## 特色

- 📂 自动解析 Obsidian Markdown（YAML frontmatter + `[[]]` 双向链接）
- 🧠 意图识别：自动判断你的问题是学习/实验/决策/流程/探索，优化检索策略
- 🔗 链接扩展：检索时自动扩展 Obsidian 链接目标的上下文
- 🏷️ 元数据过滤：按笔记类型、标签过滤检索
- 📎 来源引用：每条回答都标注知识库来源文件
- 🧭 Agent 模式：Planner–Executor 内核，规划前检索（KGP），逐步 Evidence Trace

## Agent 模式（Planner–Executor）

- 引擎切换：侧边栏对话页选择 Classic RAG | Agent
- Knowledge-Grounded Planning：规划前先检索并注入意图先验
- Evidence Trace：逐步工具调用、来源与重规划门控；可下载 Trace JSON
- 插件：`research_kb`（默认）+ `demo_fs`（`demo_sandbox/` 沙箱，证明可插拔）
- 对比评测：`python eval/run_compare.py`（需已配置 LLM 与索引）

### 简历要点（可删减）

- 设计可插拔 Planner–Executor Agent 内核，科研知识库与沙箱文件系统以 Plugin 注册
- 实现 Knowledge-Grounded Planning：检索与意图先验约束计划，降低空想步骤
- 实现 Evidence Trace 与重规划预算，支持可解释演示，并与 Classic RAG 做引用覆盖对比

## 快速开始

### 1. 安装依赖

```bash
cd C:\Users\Administrator\Desktop\research-rag-agent
pip install -r requirements.txt
```

### 2. 配置 API Key

方式一：在 Streamlit 侧边栏的「⚙️ API 配置」中填写

方式二：设置环境变量

```bash
# OpenAI
set OPENAI_API_KEY=sk-xxx

# 或使用国产模型（以通义千问为例）
set OPENAI_API_KEY=sk-xxx
set OPENAI_API_BASE=https://dashscope.aliyuncs.com/compatible-mode/v1
set LLM_MODEL=qwen-plus
set EMBEDDING_MODEL=text-embedding-v3
```

### 3. 启动

```bash
streamlit run app.py --server.port 8503
```

首次启动会自动构建向量索引（约 1-2 分钟），后续启动直接加载缓存。

### 4. 使用

- 在对话框输入问题，如「Transformer 怎么学？」
- 侧边栏有快捷提问按钮
- 切换到「语义搜索」模式可直接检索
- 点击「🔄 重建索引」重新构建向量库

## 项目结构

```
research-rag-agent/
├── app.py              # Streamlit 主界面（Classic RAG | Agent）
├── agent/              # Planner–Executor 内核与插件
├── eval/               # 黄金集与 RAG vs Agent 对比
├── demo_sandbox/       # demo_fs 插件沙箱
├── build_index.py      # 索引/图谱构建 CLI
├── config.py           # 配置读取与默认值
├── ingest.py           # 兼容入口，委托给 knowledge 层
├── rag_engine.py       # Classic RAG 编排（兼容路径）
├── knowledge/          # 知识库领域边界
│   ├── parser.py       # Markdown/frontmatter/Obsidian 链接解析
│   ├── index.py        # Chroma 向量索引生命周期
│   ├── retriever.py    # 检索结果展示模型
│   ├── graph.py        # 知识图谱服务边界
│   └── pipeline.py     # 知识库生命周期门面
├── kb_scanner.py       # 文件扫描与 manifest 差异检测
├── retrieval_policy.py # 意图识别与检索策略
├── metadata_utils.py   # 元数据序列化与过滤
├── requirements.txt    # 依赖
├── tests/              # 架构边界与策略测试
├── chroma_db/          # 向量数据库缓存（自动生成）
└── README.md
```

## 支持的 LLM

| 提供商 | API Base | 模型示例 |
|--------|----------|---------|
| OpenAI | https://api.openai.com/v1 | gpt-4o-mini, gpt-4o |
| 通义千问 | https://dashscope.aliyuncs.com/compatible-mode/v1 | qwen-plus, qwen-max |
| DeepSeek | https://api.deepseek.com/v1 | deepseek-chat |
| 智谱 AI | https://open.bigmodel.cn/api/paas/v4 | glm-4-flash |
| 本地 Ollama | http://localhost:11434/v1 | qwen2.5:7b |

## 知识库路径

默认指向：`D:\Backup\Documents\11\Research\self-growing-research-kb`

如需修改，编辑 `config.py` 中的 `KB_ROOT`。

# SmartKB 2.0 — 企业级 RAG 知识库问答系统

**Enterprise-grade RAG Knowledge Base Q&A System · 本地大模型 · 数据不出域**

![Python](https://img.shields.io/badge/Python-3.10-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Developing-yellow)
![RAGAS](https://img.shields.io/badge/RAGAS-faithfulness-0.95-blueviolet)

> 基于本地大模型的自部署 RAG 问答系统：文档入库 → 混合检索 → 精排 → 生成 → 引用溯源，全程本地运行、数据不出域。
> A self-hosted RAG question-answering system built on local LLMs, featuring hybrid retrieval, multi-turn dialogue, citation tracing and evaluation loop.

## 📸 界面预览

![SmartKB 2.0 运行示例](assets/screenshot.png)

## ✨ 核心能力

- 🔍 **混合检索**：bge-m3 向量检索 + BM25 关键词双路召回 → RRF 融合 → bge-reranker 精排，四层检索链路
- 📈 **数据驱动优化**：语义分块（按句子/段落边界切分），RAGAS context_precision 提升 **13%**（0.68 → 0.81）
- 📊 **评测闭环**：自建 25 题分层评测集（基础 / 长尾 / 库外拒答），RAGAS 三指标量化
- 💬 **多轮对话**：会话记忆 + 上下文截断（保留最近 6 轮）
- 📎 **引用溯源**：回答标注来源文档（📄 来源文件），可追溯
- 🛡️ **防幻觉**：强制基于资料回答，知识库外问题诚实拒答（不编造）
- 🔐 **安全加固**：防 Prompt 注入（知识库内容视为不可信数据 + 输入/历史清洗）、接口限流
- 🖥️ **可视化**：Streamlit 前端 + 文件上传入库（.md / .txt），页面美观易用

## 🏗️ 系统架构

```mermaid
graph TD
    U[用户] --> F[Streamlit 前端]
    F --> A[FastAPI 网关]
    A --> R{混合检索}
    R --> V[bge-m3 向量检索]
    R --> K[BM25 关键词检索]
    V --> RRF[RRF 融合]
    K --> RRF
    RRF --> RR[bge-reranker 精排]
    RR --> O[Ollama Qwen2.5-7B 生成]
    O --> C[回答 + 引用溯源]
    D[文档] --> I[入库: 语义分块 + bge-m3 向量化]
    I --> M[(Milvus Lite)]
    M --> V
```

## 📊 评测数据（RAGAS，20 题分层评测）

| 指标 | 分数 | 说明 |
|---|---|---|
| faithfulness（忠实度） | **0.95** | 回答几乎完全忠于检索资料，防幻觉有效 |
| context_precision（上下文精确率） | **0.81** | 检索到的资料 81% 有用（语义分块优化 +13%） |
| context_recall（上下文召回率） | **0.82** | 相关资料的 82% 被召回 |
| answer_relevancy | N/A | 本地 Ollama 嵌入接口与 RAGAS 兼容限制（换云服务可补齐） |

## 🚀 快速开始

```bash
# 1. 准备：Ollama + 模型（RTX 4060 8GB 可跑 7B）
ollama pull qwen2.5:7b
ollama pull nomic-embed-text

# 2. 文档入库（data/docs 下放文档后执行）
python -m rag.ingest

# 3. 启动后端（FastAPI 网关，端口 8000）
python -m uvicorn api.main:app --port 8000
# 接口文档：http://localhost:8000/docs

# 4. 启动前端（Streamlit，端口 8501）
python -m streamlit run frontend/app.py
# 打开 http://localhost:8501
```

## 🛠️ 技术栈

Python · FastAPI · Streamlit · Ollama / Qwen2.5-7B · Milvus Lite · bge-m3 · bge-reranker · BM25 · jieba · RAGAS · LangChain（分块器） · slowapi · pytest

## 📁 目录结构

```
api/          FastAPI 网关（/health、/chat、/upload，多轮对话 + 限流 + 错误处理）
rag/          pipeline（混合检索 + 重排）、ingest（文档入库）
frontend/     Streamlit 前端（问答 + 文件上传）
eval/         RAGAS 评测脚本 + 评测报告
data/docs/    知识库文档（.md / .txt）
tests/        pytest 单元测试
assets/       项目截图等资源
```

## 🗺️ 路线图

- [x] 混合检索（向量 + BM25 + RRF + 重排）
- [x] 多轮对话 / 引用溯源 / 防幻觉
- [x] 防注入 / 限流 / 错误处理 / 日志
- [x] 文件上传入库 / 自动化测试
- [x] RAGAS 评测闭环
- [ ] QLoRA 微调（LLaMA-Factory / unsloth）
- [ ] SSE 流式输出
- [ ] Docker 化部署

## ⚠️ 已知限制

- `answer_relevancy` 指标因本地 Ollama 嵌入接口与 RAGAS 兼容问题暂缺（换云服务可补齐）
- Milvus Lite 数据库需放在纯英文路径（faiss 不支持中文路径写索引）
- 评测集当前为 20 题分层样本，后续可扩展

## 📄 License

[MIT](LICENSE) © 2026 Guiqing313

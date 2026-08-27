# SmartKB 2.0 — 企业级 RAG 知识库问答系统

> 基于本地大模型的自部署 RAG 问答系统：文档入库 → 混合检索 → 精排 → 生成 → 引用溯源，全程本地运行、数据不出域。

## ✨ 核心能力

- 🔍 **混合检索**：bge-m3 向量检索 + BM25 关键词检索 → RRF 融合 → bge-reranker 精排
- 💬 **多轮对话**：会话记忆 + 上下文截断（保留最近 6 轮）
- 📎 **引用溯源**：回答标注来源文档（📄 来源文件），可追溯
- 🛡️ **防幻觉**：强制基于资料回答，知识库外问题诚实拒答（不编造）
- ⏱️ **限流保护**：slowapi 接口限流（20 次/分钟），防滥用
- 📊 **评测闭环**：RAGAS 四指标量化评测（faithfulness / answer_relevancy / context_precision / context_recall）

## 📊 评测数据（RAGAS，5 个真实知识库问题）

| 指标 | 分数 | 说明 |
|---|---|---|
| faithfulness（忠实度） | **0.9867** | 回答几乎完全忠于检索资料，防幻觉有效 |
| context_precision（上下文精确率） | **0.8000** | 检索到的资料 80% 有用 |
| context_recall（上下文召回率） | **0.7000** | 相关资料的 70% 被召回 |

## 🛠️ 技术栈

Python · FastAPI · Streamlit · Ollama · Qwen2.5-7B · Milvus Lite · bge-m3 · bge-reranker · BM25 · jieba · LLaMA-Factory · RAGAS · slowapi

## 🚀 快速开始

```bash
# 1. 准备：Ollama + 模型（本地推理，RTX 4060 8GB 可跑 7B）
ollama pull qwen2.5:7b
ollama pull nomic-embed-text

# 2. 文档入库（data/docs 下放文档后执行）
python -m rag.ingest

# 3. 启动后端（FastAPI 网关，端口 8000）
python -m uvicorn api.main:app --port 8000
# 接口文档：http://localhost:8000/docs

# 4. 启动前端（Streamlit，端口 8501）
python -m streamlit run frontend/app.py
```

## 📁 目录结构

```
api/          FastAPI 网关（/health、/chat，支持多轮 history + 限流）
rag/          pipeline（混合检索+重排）、ingest（文档入库）
frontend/     Streamlit 前端（网页问答）
eval/         RAGAS 评测脚本
data/docs/    知识库文档（.md/.txt）
```

## 📌 项目状态

阶段 0-7 完成：环境、架构、FastAPI 骨架、检索子系统（Milvus/bge-m3/BM25/RRF/reranker/RAGAS）、全链路集成、多轮对话、安全限流、独立验证。

## ⚠️ 已知限制

- `answer_relevancy` 指标因本地 Ollama 嵌入接口与 RAGAS 的兼容问题暂为 NaN（换云服务可补齐）
- Milvus Lite 数据库需放在纯英文路径（faiss 不支持中文路径写索引）

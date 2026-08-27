# rag/config.py —— 统一配置（消除硬编码）
import os

# 模型路径
MODELS_DIR = "D:/codex使用文件夹/SmartKB2.0/models"
BGE_M3_PATH = os.path.join(MODELS_DIR, "bge-m3")
RERANKER_PATH = os.path.join(MODELS_DIR, "bge-reranker-large")

# 向量库
MILVUS_DB = "D:/milvus_lite/milvus_lite.db"
COLLECTION = "kb_bge"

# 检索参数
TOP_K = 3          # 返回给模型的文档数
RECALL_N = 6       # 初筛候选数
RRF_K = 60         # RRF 常数

# 文档入库
DOCS_DIR = "D:/codex使用文件夹/SmartKB2.0/data/docs"
CHUNK_SIZE = 500
OVERLAP = 50

# Ollama
OLLAMA_URL = "http://localhost:11434/v1/chat/completions"
MODEL = "qwen2.5:7b"
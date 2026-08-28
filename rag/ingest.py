# rag/ingest.py —— 真实文档入库：读取 → 分块 → bge-m3 → Milvus
import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from FlagEmbedding import BGEM3FlagModel
from pymilvus import MilvusClient

DOCS_DIR = "D:/codex使用文件夹/SmartKB2.0/data/docs"
MILVUS_DB = "D:/milvus_lite/milvus_lite.db"
COLLECTION = "kb_bge"
CHUNK_SIZE = 500      # 每块 500 字符
OVERLAP = 50          # 重叠 50 字符

def split_text(text, source):
    """语义分块：优先在段落/句子边界切，避免切断语义"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", "。", "！", "？", "，", " ", ""],  # 优先在边界切
    )
    chunks = []
    for piece in splitter.split_text(text):
        chunks.append({"text": piece, "source": source})
    return chunks

def load_all_docs():
    """读取 data/docs 下所有 .md/.txt 并分块"""
    all_chunks = []
    for fname in os.listdir(DOCS_DIR):
        fpath = os.path.join(DOCS_DIR, fname)
        if not os.path.isfile(fpath) or not fname.endswith(('.md', '.txt')):
            continue
        with open(fpath, encoding='utf-8') as f:
            text = f.read()
        chunks = split_text(text, fname)
        all_chunks.extend(chunks)
        print(f"  {fname}: {len(chunks)} 块")
    return all_chunks

def main():
    print("=== 1. 读取文档并分块 ===")
    chunks = load_all_docs()
    print(f"共 {len(chunks)} 个分块")

    print("=== 2. bge-m3 向量化 ===")
    model = BGEM3FlagModel("D:/codex使用文件夹/SmartKB2.0/models/bge-m3", use_fp16=True)
    texts = [c["text"] for c in chunks]
    vecs = model.encode(texts, return_dense=True)["dense_vecs"]
    print(f"向量维度: {vecs.shape}")

    print("=== 3. 入库 Milvus（重建集合，带 source 字段） ===")
    client = MilvusClient(MILVUS_DB)
    client.drop_collection(COLLECTION)   # 清掉旧的 4 条测试数据
    client.create_collection(COLLECTION, dimension=1024, metric_type="COSINE")
    rows = [
        {"id": i + 1, "vector": vecs[i].tolist(), "text": texts[i], "source": chunks[i]["source"]}
        for i in range(len(texts))
    ]
    client.insert(COLLECTION, rows)
    print(f"入库完成：{len(rows)} 条")

if __name__ == "__main__":
    main()
def ingest_file(file_path):
    """把单个文件追加入库（不重建集合），返回入库块数"""
    import os
    from rag.pipeline import get_client, get_model

    with open(file_path, encoding='utf-8') as f:
        text = f.read()
    chunks = split_text(text, os.path.basename(file_path))

    texts = [c["text"] for c in chunks]
    vecs = get_model().encode(texts, return_dense=True)["dense_vecs"]

    client = get_client()
    rows = client.query("kb_bge", filter="id >= 0", output_fields=["id"])
    start_id = max([r["id"] for r in rows], default=0)
    new_rows = [
        {"id": start_id + i + 1, "vector": vecs[i].tolist(), "text": texts[i], "source": chunks[i]["source"]}
        for i in range(len(texts))
    ]
    client.insert("kb_bge", new_rows)
    return len(new_rows)    
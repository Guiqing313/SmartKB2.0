# tests/test_split.py —— 分块逻辑测试
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rag.ingest import split_text

def test_split_coverage():
    text = "大模型是人工智能的核心技术。" * 60   # 超过 500 字符
    chunks = split_text(text, "test.md")
    assert len(chunks) >= 2                    # 被切成多块
    assert all(c["source"] == "test.md" for c in chunks)   # 来源标记正确
    assert all(c["text"] for c in chunks)      # 每块非空

def test_split_small_text():
    text = "你好"
    chunks = split_text(text, "a.md")
    assert len(chunks) == 1                    # 短文本只有一块
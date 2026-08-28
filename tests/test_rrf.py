# tests/test_rrf.py —— RRF 融合单元测试
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rag.pipeline import rrf_fusion

def test_rrf_both_agree():
    # A 两路都第 1 → 最高分
    vec_rank = {"A": 0, "B": 1}
    bm25_rank = {"A": 0, "B": 1}
    result = rrf_fusion(vec_rank, bm25_rank, k=60)
    assert result[0] == "A"

def test_rrf_disagreement():
    # 两路不一致，B 应胜出（B: 1/62+1/61 > A: 1/61+1/63）
    vec_rank = {"A": 0, "B": 1, "C": 2}
    bm25_rank = {"B": 0, "C": 1, "A": 2}
    result = rrf_fusion(vec_rank, bm25_rank, k=60)
    assert result[0] == "B"
    assert set(result) == {"A", "B", "C"}
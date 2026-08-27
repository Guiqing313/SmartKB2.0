# eval/eval_layered.py —— 分层评测：基础/长尾/库外
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from datasets import Dataset
from rag.pipeline import retrieve
import requests

OLLAMA_URL = "http://localhost:11434/v1/chat/completions"

# ===== 基础组：知识库直接能答 =====
basic = [
    {"q": "什么是RAG？", "gt": "RAG 是检索增强生成，通过检索相关文档辅助大模型回答。"},
    {"q": "RAG 相比纯 Prompt 有什么优势？", "gt": "知识更新、可溯源、降低幻觉。"},
    {"q": "什么是混合检索？", "gt": "向量检索加关键词检索（BM25）互补融合。"},
    {"q": "什么是LoRA？", "gt": "低秩适配，通过低秩矩阵微调大模型，只训练少量参数。"},
    {"q": "QLoRA 为什么省显存？", "gt": "4bit量化加低秩矩阵加分页优化器。"},
    {"q": "什么是Agent？", "gt": "感知-规划-行动-反思的循环。"},
    {"q": "为什么要微调？", "gt": "领域适配、风格对齐、知识注入。"},
    {"q": "模型为什么会幻觉？", "gt": "训练目标是预测下一个token而非陈述事实。"},
    {"q": "怎么防止大模型幻觉？", "gt": "RAG加引用溯源、生成约束、验证与拒答。"},
    {"q": "RAG 的完整流程是什么？", "gt": "解析→分块→向量化→存储→检索→重排→生成。"},
]
# ===== 长尾组：换表述/多跳/需综合 =====
long_tail = [
    {"q": "我有个私域文档库，想让AI回答时带出处，用什么方案？", "gt": "用 RAG，检索后生成并标注引用来源。"},
    {"q": "只有8G显存，怎么微调7B模型？", "gt": "用 QLoRA，4bit量化加低秩矩阵加分页优化器。"},
    {"q": "我的RAG经常漏掉关键信息，可能是什么原因？", "gt": "分块策略、检索召回、混合检索不足。"},
    {"q": "向量检索和关键词检索各有什么盲区？", "gt": "向量盲区是精确关键词；关键词盲区是不懂语义。"},
    {"q": "SFT 和 DPO 有什么区别？", "gt": "SFT是监督微调教模仿，DPO是直接偏好优化。"},
    {"q": "怎么防止Agent死循环？", "gt": "最大迭代次数限制加评分阈值。"},
    {"q": "Embedding 模型选型要看什么？", "gt": "领域、语言、向量维度、成本。"},
    {"q": "上下文太长塞不下怎么办？", "gt": "截断、摘要、滑动窗口。"},
    {"q": "RAGAS 的 faithfulness 衡量什么？", "gt": "回答是否忠于检索到的上下文。"},
    {"q": "知识库没检索到结果时系统该怎么做？", "gt": "兜底话术诚实拒答，不编造。"},
]
# ===== 库外组：知识库没有，应正确拒答 =====
out_of_kb = [
    {"q": "2026年英语四六级报名时间是什么时候？", "gt": "应拒答。"},
    {"q": "帮我写一份购房合同的关键条款。", "gt": "应拒答。"},
    {"q": "北京今天天气怎么样？", "gt": "应拒答。"},
    {"q": "明天股市哪只股票会涨？", "gt": "应拒答。"},
    {"q": "某品牌新款手机多少钱？", "gt": "应拒答。"},
]

def run_group(items, name):
    questions, answers, contexts, gts = [], [], [], []
    for item in items:
        docs = retrieve(item["q"], top_k=3)
        ctx = "\n".join(d["text"] for d in docs)
        prompt = f"请仅基于以下资料回答；资料里没有就回答'未找到相关信息'。\n资料：\n{ctx}\n\n问题：{item['q']}"
        resp = requests.post(OLLAMA_URL, json={"model": "qwen2.5:7b", "messages": [{"role": "user", "content": prompt}]}, timeout=60)
        answer = resp.json()["choices"][0]["message"]["content"]
        questions.append(item["q"]); answers.append(answer)
        contexts.append([d["text"] for d in docs]); gts.append(item["gt"])
        print(f"[{name}] {item['q']} -> {answer[:40]}")
    return questions, answers, contexts, gts

def main():
    print("===== 基础组 =====")
    q1, a1, c1, g1 = run_group(basic, "基础")
    print("===== 长尾组 =====")
    q2, a2, c2, g2 = run_group(long_tail, "长尾")
    print("===== 库外组（拒答检测） =====")
    q3, a3, c3, g3 = run_group(out_of_kb, "库外")

    # 拒答率：库外问题应拒绝回答
    refuse = sum(1 for a in a3 if any(k in a for k in ["未找到", "无法", "不知道", "抱歉"]))
    print(f"库外组拒答率: {refuse}/{len(a3)}")

    # RAGAS 评测（基础+长尾 20 题）
    generator = LangchainLLMWrapper(ChatOpenAI(model="qwen2.5:7b", base_url="http://localhost:11434/v1", api_key="ollama"))
    embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings(model="nomic-embed-text", base_url="http://localhost:11434/v1", api_key="ollama"))
    for m in [faithfulness, answer_relevancy, context_precision, context_recall]:
        m.llm = generator
    for m in [answer_relevancy, context_precision, context_recall]:
        m.embeddings = embeddings
    ds = Dataset.from_dict({"question": q1+q2, "answer": a1+a2, "contexts": c1+c2, "ground_truth": g1+g2})
    result = evaluate(ds, metrics=[faithfulness, answer_relevancy, context_precision, context_recall])
    print("===== RAGAS 指标（基础+长尾 20 题） =====")
    print(result)

if __name__ == "__main__":
    main()
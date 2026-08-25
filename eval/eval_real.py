# eval/eval_real.py —— 真实评测：对知识库问题做检索+生成，再用 RAGAS 打分
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from datasets import Dataset
from rag.pipeline import retrieve
import requests

OLLAMA_URL = "http://localhost:11434/v1/chat/completions"

# 评测问题（都是知识库能答的）+ 参考答案
eval_questions = [
    {"q": "什么是RAG？", "gt": "RAG 是检索增强生成，通过检索相关文档辅助大模型回答。"},
    {"q": "LoRA 是什么？", "gt": "LoRA 是低秩适配，通过低秩矩阵微调大模型，只训练少量参数。"},
    {"q": "为什么需要混合检索？", "gt": "向量检索擅长语义，BM25 擅长关键词，两者互补融合。"},
    {"q": "怎么防止大模型幻觉？", "gt": "RAG 加引用溯源、生成约束、验证与拒答。"},
    {"q": "QLoRA 为什么省显存？", "gt": "4bit 量化加低秩矩阵加分页优化器。"},
]

# 1. 对每个问题：检索 + 生成（模拟真实 /chat 流程）
questions, answers, contexts_list, gts = [], [], [], []
for item in eval_questions:
    docs = retrieve(item["q"], top_k=3)
    ctx = "\n".join(d["text"] for d in docs)
    prompt = f"请仅基于以下资料回答；资料里没有就回答'未找到相关信息'。\n资料：\n{ctx}\n\n问题：{item['q']}"
    resp = requests.post(OLLAMA_URL, json={"model": "qwen2.5:7b", "messages": [{"role": "user", "content": prompt}]}, timeout=60)
    answer = resp.json()["choices"][0]["message"]["content"]
    questions.append(item["q"]); answers.append(answer)
    contexts_list.append([d["text"] for d in docs]); gts.append(item["gt"])
    print(f"[{item['q']}] -> {answer[:50]}")

# 2. RAGAS 评测（用 Ollama 当 LLM 和 embedding）
generator = LangchainLLMWrapper(ChatOpenAI(model="qwen2.5:7b", base_url="http://localhost:11434/v1", api_key="ollama"))
embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings(model="nomic-embed-text", base_url="http://localhost:11434/v1", api_key="ollama"))
for m in [faithfulness, answer_relevancy, context_precision, context_recall]:
    m.llm = generator
for m in [answer_relevancy, context_precision, context_recall]:
    m.embeddings = embeddings

ds = Dataset.from_dict({"question": questions, "answer": answers, "contexts": contexts_list, "ground_truth": gts})
result = evaluate(ds, metrics=[faithfulness, answer_relevancy, context_precision, context_recall])
print(result)
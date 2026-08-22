# 1. 导入 FastAPI、Pydantic、requests
from fastapi import FastAPI          # FastAPI 主框架
from pydantic import BaseModel       # 用于定义请求体格式
import requests                      # 用来调用 Ollama 的 HTTP 接口
from rag.pipeline import retrieve   # 导入检索流水线
# 2. 创建 FastAPI 应用实例
app = FastAPI()

# 3. Ollama 服务地址（你在任务3验证过：http://localhost:11434）
OLLAMA_URL = "http://localhost:11434/v1/chat/completions"
MODEL = "qwen2.5:7b"

# 4. 定义 /health：GET，返回 {"status": "ok"}
@app.get("/health")
def health():
    return {"status": "ok"}


# 5. 定义 /chat 的请求体格式：{"question": "..."}
class ChatRequest(BaseModel):
    question: str
    history: list = []   
# 历史消息 [{"role":"user"/"assistant","content":...}]
# 6. 定义 /chat：POST，接收问题 → 调 Ollama → 返回回答
@app.post("/chat")
def chat(req: ChatRequest):
    docs = retrieve(req.question, top_k=3)
    context = "\n".join(d["text"] for d in docs)   # 只取文本拼上下文

    # 组装消息：系统指令 + 历史（最近 6 条防超限）+ 当前问题
    messages = [{"role": "system", "content": "你是知识库问答助手，请仅基于资料回答；资料里没有就回答'未找到相关信息'。"}]
    messages += req.history[-6:]                      # 只保留最近 6 条
    messages.append({"role": "user", "content": f"资料：\n{context}\n\n问题：{req.question}"})

    payload = {"model": MODEL, "messages": messages}
    resp = requests.post(OLLAMA_URL, json=payload, timeout=60)
    answer = resp.json()["choices"][0]["message"]["content"]
    return {"answer": answer, "citations": docs}   # citations 带 source
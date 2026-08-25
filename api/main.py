# 1. 导入 FastAPI、Pydantic、requests
from fastapi import FastAPI          # FastAPI 主框架
from pydantic import BaseModel       # 用于定义请求体格式
import requests                      # 用来调用 Ollama 的 HTTP 接口
from rag.pipeline import retrieve   # 导入检索流水线
from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from fastapi import Request
from fastapi.responses import JSONResponse
# 2. 创建 FastAPI 应用实例
app = FastAPI()
limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter

@app.exception_handler(RateLimitExceeded)
def rate_limit_handler(request: Request, exc: RateLimitExceeded):
    return JSONResponse(status_code=429, content={"error": "请求过于频繁，请稍后再试"})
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
@limiter.limit("20/minute")          # 每分钟最多 20 次
def chat(request: Request, req: ChatRequest):   # ← 注意多了 request 参数
    docs = retrieve(req.question, top_k=3)
    context = "\n".join(d["text"] for d in docs)   # 只取文本拼上下文

    # 组装消息：系统指令 + 历史（最近 6 条防超限）+ 当前问题
    messages = [{"role": "system", "content": "你是知识库问答助手。请基于资料理解后，用自己的话组织回答：先给出直接结论，再补充关键细节；不要逐字照抄资料，但回答必须忠于资料内容、不得编造。资料里没有相关信息时，回答'未找到相关信息'。"}]
    messages += req.history[-6:]                      # 只保留最近 6 条
    messages.append({"role": "user", "content": f"资料：\n{context}\n\n问题：{req.question}"})

    payload = {"model": MODEL, "messages": messages}
    resp = requests.post(OLLAMA_URL, json=payload, timeout=60)
    answer = resp.json()["choices"][0]["message"]["content"]
    return {"answer": answer, "citations": docs}   # citations 带 source
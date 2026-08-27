# 1. 导入 FastAPI、Pydantic、requests
import time, logging
logger = logging.getLogger("smartkb")
logging.basicConfig(level=logging.INFO)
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
@limiter.limit("20/minute")
def chat(request: Request, req: ChatRequest):
    try:
        # 1. 检索
        docs = retrieve(req.question, top_k=3)
        context = "\n".join(d["text"] for d in docs)

        # 2. 组装消息（含防工具幻觉提示词）
        messages = [{"role": "system", "content": "你是知识库问答助手。请基于资料理解后，用自己的话组织回答；不要逐字照抄，但必须忠于资料、不得编造。资料里没有相关信息时回答'未找到相关信息'。你没有工具调用能力，不要编造任何工具或接口。"}]
        messages += req.history[-6:]
        messages.append({"role": "user", "content": f"资料：\n{context}\n\n问题：{req.question}"})

        # 3. 调 Ollama（失败自动重试 1 次）
        payload = {"model": MODEL, "messages": messages}
        try:
            resp = requests.post(OLLAMA_URL, json=payload, timeout=60)
        except requests.ConnectionError:
            resp = requests.post(OLLAMA_URL, json=payload, timeout=60)  # 重试 1 次
        answer = resp.json()["choices"][0]["message"]["content"]
                logger.info(f"chat | 耗时{time.time()-start:.1f}s | 命中{len(docs)}文档 | q={req.question[:30]}")
        return {"answer": answer, "citations": docs}
    except Exception as e:
        # 4. 兜底：任何异常返回友好错误，不 500
        return JSONResponse(status_code=503, content={"error": f"服务暂时不可用：{type(e).__name__}"})
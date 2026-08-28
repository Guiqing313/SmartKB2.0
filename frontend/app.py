# frontend/app.py —— SmartKB 2.0 前端（美化版 + 文件上传 + 稳定渲染）
import streamlit as st
import requests

API_URL = "http://localhost:8000"

st.set_page_config(page_title="SmartKB 2.0 知识库问答", page_icon="📚", layout="wide")

# === 美化：整体样式 ===
st.markdown("""
<style>
    .main {background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);}
    .big-title {font-size: 2em; font-weight: 700; color: #1a1a2e;}
    [data-testid="stChatMessage"] {border-radius: 12px; padding: 8px 12px; margin: 6px 0;}
    .source {color: #555; font-size: 0.9em; background: #f0f2f5; border-radius: 6px; padding: 6px 10px; margin: 4px 0;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="big-title">📚 SmartKB 2.0</div>', unsafe_allow_html=True)
st.caption("企业级 RAG 知识库问答系统 · 本地大模型 · 数据不出域 · 混合检索 + 引用溯源")

# === 会话历史 ===
if "history" not in st.session_state:
    st.session_state.history = []

# === 侧边栏：知识库管理 ===
with st.sidebar:
    st.header("📤 知识库管理")
    uploaded = st.file_uploader("上传文档（.md/.txt）", type=["md", "txt"])
    if uploaded is not None:
        with st.spinner("正在入库..."):
            try:
                resp = requests.post(f"{API_URL}/upload",
                                     files={"file": (uploaded.name, uploaded.getvalue(), "text/markdown")},
                                     timeout=300)
                if resp.status_code == 200:
                    data = resp.json()
                    st.success(f"✅ {data['file']} 入库成功（{data['chunks']} 块）")
                else:
                    st.error(f"入库失败：{resp.text}")
            except Exception as e:
                st.error(f"上传失败：{e}")
    st.divider()
    st.caption("上传后即可检索新内容\n支持 .md / .txt 格式")
    st.divider()
    if st.button("🧹 清空对话"):
        st.session_state.history = []
        st.rerun()

# === 主区：问答 ===
question = st.text_input("💬 请输入你的问题：", placeholder="例如：什么是RAG？")

if st.button("提问", type="primary"):
    if not question.strip():
        st.warning("请输入问题后再提问")
    else:
        with st.spinner("正在检索知识库并生成回答..."):
            try:
                resp = requests.post(f"{API_URL}/chat",
                                     json={"question": question, "history": st.session_state.history},
                                     timeout=120)
                resp.raise_for_status()
                data = resp.json()
                st.session_state.history.append({"role": "user", "content": question})
                st.session_state.history.append({"role": "assistant", "content": data["answer"]})
                st.session_state.last_citations = data["citations"]
            except Exception as e:
                st.error(f"请求失败：{e}")

# === 显示对话（用原生 chat_message，稳定渲染） ===
for msg in st.session_state.history:
    with st.chat_message("user" if msg["role"] == "user" else "assistant"):
        st.markdown(msg["content"])

# === 显示最近一次回答的引用（普通 markdown，不用 unsafe_allow_html） ===
if "last_citations" in st.session_state and st.session_state.last_citations:
    st.markdown("**📎 引用来源**")
    for i, cite in enumerate(st.session_state.last_citations, 1):
        t = cite["text"] if len(cite["text"]) <= 80 else cite["text"][:80] + "..."
        st.markdown(f'<div class="source">{i}. 📄{cite.get("source","未知")} | {t}</div>', unsafe_allow_html=True)
else:
    st.markdown("> 本次未检索到足够相关的资料，未展示引用。")

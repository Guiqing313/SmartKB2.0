# frontend/app.py —— SmartKB 2.0 知识库问答前端
import streamlit as st
import requests

API_URL = "http://localhost:8000/chat"   # 后端地址

st.set_page_config(page_title="SmartKB 2.0", page_icon="📚")
st.title("📚 SmartKB 2.0 知识库问答系统")
st.caption("基于本地大模型（Ollama + Qwen2.5-7B）的 RAG 问答")

# 初始化对话历史（Streamlit 会话级变量）
if "history" not in st.session_state:
    st.session_state.history = []

# 输入框
question = st.text_input("请输入你的问题：", placeholder="例如：怎么微调大模型？")

# 提问按钮
if st.button("提问", type="primary"):
    if not question.strip():
        st.warning("请输入问题后再提问")
    else:
        with st.spinner("正在检索知识库并生成回答..."):
            try:
                resp = requests.post(API_URL, json={"question": question, "history": st.session_state.history}, timeout=120)
                resp.raise_for_status()
                data = resp.json()
                # 保存本轮到历史
                st.session_state.history.append({"role": "user", "content": question})
                st.session_state.history.append({"role": "assistant", "content": data["answer"]})
                st.subheader("💬 回答")
                st.write(data["answer"])
                st.subheader("📎 引用来源")
                for i, cite in enumerate(data["citations"], 1):
                    t = cite["text"] if len(cite["text"]) <= 80 else cite["text"][:80] + "..."
                    st.markdown(f"{i}. 📄{cite.get('source','未知')} | {t}")
            except Exception as e:
                st.error(f"请求失败：{e}")

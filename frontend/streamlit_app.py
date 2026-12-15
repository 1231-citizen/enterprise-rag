"""Streamlit 前端：上传、提问、看引用。

它只做三件事：调 API、展示、把状态放 session_state。
不做业务判断——阈值、模式这些都在后端，前端改参数只是传参，
这样"页面看到的"和"命令行看到的"永远一致。
"""

from __future__ import annotations

import os

import requests
import streamlit as st

API_BASE = os.environ.get("RAG_API_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT = 120

st.set_page_config(page_title="企业知识库 RAG", page_icon="📚", layout="wide")


def api_get(path: str, **params):
    return requests.get(f"{API_BASE}{path}", params=params, timeout=TIMEOUT)


def api_post(path: str, payload: dict | None = None, **kwargs):
    return requests.post(f"{API_BASE}{path}", json=payload, timeout=TIMEOUT, **kwargs)


# --------------------------------------------------------------------------- #
# 侧边栏：健康状态 + 参数 + 上传
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("系统状态")
    try:
        health = api_get("/health").json()
        st.write(
            {
                "索引版本": health.get("index_version"),
                "向量数": health.get("vectors"),
                "生成可用": health.get("generation_enabled"),
            }
        )
        if health.get("index_error"):
            st.error(health["index_error"])
        if health.get("generation_error"):
            st.warning(health["generation_error"])
    except requests.RequestException:
        st.error(f"无法连接后端：{API_BASE}")
        st.stop()

    st.divider()
    st.header("检索参数")
    mode = st.selectbox(
        "模式", ["hybrid", "dense", "sparse", "hybrid+rerank"], index=0
    )
    top_k = st.slider("top_k", 1, 10, 5)
    threshold = st.slider("阈值", 0.0, 1.0, 0.35, 0.05)

    st.divider()
    st.header("上传文档")
    uploaded = st.file_uploader("PDF / TXT / Markdown", type=["pdf", "txt", "md"])
    if uploaded is not None and st.button("上传并重建索引"):
        with st.spinner("正在解析并重建索引（可能需要十几秒）…"):
            response = requests.post(
                f"{API_BASE}/documents",
                files={"file": (uploaded.name, uploaded.getvalue())},
                timeout=600,
            )
        if response.ok:
            payload = response.json()
            st.success(
                f"已入库：{payload['chunk_count']} 个 chunk，"
                f"版本 {payload['index_version']}"
            )
        else:
            st.error(response.json().get("error", {}).get("message", response.text))

    if st.button("新建会话"):
        created = api_post("/sessions", {"title": "新会话"}).json()
        st.session_state["session_id"] = created["session_id"]
        st.session_state["messages"] = []

# --------------------------------------------------------------------------- #
# 主区域：对话
# --------------------------------------------------------------------------- #
st.title("📚 企业知识库问答")

if "session_id" not in st.session_state:
    created = api_post("/sessions", {"title": "默认会话"}).json()
    st.session_state["session_id"] = created["session_id"]
if "messages" not in st.session_state:
    st.session_state["messages"] = []

for message in st.session_state["messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        for citation in message.get("citations", []):
            st.caption(
                f"[{citation['marker']}] {citation['filename']} 第 {citation['page_no']} 页"
            )

question = st.chat_input("输入你的问题，例如：试用期最长多久？")

if question:
    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("检索并生成中…"):
            response = api_post(
                "/chat",
                {"session_id": st.session_state["session_id"], "question": question},
            )
        if not response.ok:
            detail = response.json().get("error", {}).get("message") or response.text
            st.error(f"失败：{detail}")
        else:
            payload = response.json()
            answer = payload["answer"]
            st.markdown(answer["text"])
            if answer.get("refused"):
                st.info("知识库中没有找到可靠依据，已拒答。")
            for citation in answer.get("citations", []):
                st.caption(
                    f"[{citation['marker']}] {citation['filename']} "
                    f"第 {citation['page_no']} 页"
                )
            if payload.get("rewritten"):
                st.caption(f"检索用改写问句：{payload['standalone_query']}")
            st.session_state["messages"].append(
                {
                    "role": "assistant",
                    "content": answer["text"],
                    "citations": answer.get("citations", []),
                }
            )

st.divider()
with st.expander("原始检索结果（排错用）"):
    if st.button("对当前问题重新检索") and st.session_state["messages"]:
        last = next(
            (
                item["content"]
                for item in reversed(st.session_state["messages"])
                if item["role"] == "user"
            ),
            "",
        )
        if last:
            result = api_post(
                "/retrieve",
                {"query": last, "top_k": top_k, "threshold": threshold, "mode": mode},
            )
            st.json(result.json())

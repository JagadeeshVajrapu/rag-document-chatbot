from __future__ import annotations

import os

import requests
import streamlit as st


st.set_page_config(page_title="RAG Chatbot", page_icon=":books:")

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
api_base_url = API_BASE_URL

st.title("RAG Chatbot")
st.caption("Upload documents, index them, then ask questions grounded in retrieved context.")

if "messages" not in st.session_state:
    st.session_state.messages = []


def index_document(file) -> dict:
    """Upload a file to the FastAPI backend for indexing."""
    url = f"{api_base_url}/upload"
    files = {"file": (file.name, file.getvalue(), file.type or "application/octet-stream")}
    resp = requests.post(url, files=files, timeout=120)
    if resp.status_code >= 400:
        raise RuntimeError(resp.text)
    return resp.json()


def chat_with_rag(question: str) -> str:
    """Send a question to the backend and return its answer."""
    url = f"{api_base_url}/chat"
    resp = requests.post(url, json={"question": question}, timeout=120)
    if resp.status_code >= 400:
        raise RuntimeError(resp.text)
    payload = resp.json()
    return payload.get("answer", "")


with st.sidebar:
    st.header("Document Upload")
    api_base_url = st.text_input("Backend URL", value=API_BASE_URL)
    uploaded_file = st.file_uploader("Upload PDF or TXT", type=["pdf", "txt"])
    index_button = st.button("Index Document", disabled=uploaded_file is None)

    if index_button and uploaded_file is not None:
        with st.spinner("Indexing document..."):
            try:
                result = index_document(uploaded_file)
                st.success(f"Indexed: {result.get('source_filename')} ({result.get('chunks_added')} chunks)")
            except Exception as e:
                st.error(f"Indexing failed: {e}")


# Chat UI
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.write(m["content"])

question = st.chat_input("Ask a question about your documents...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving context and generating answer..."):
            try:
                answer = chat_with_rag(question)
            except Exception as e:
                answer = f"Error: {e}"
            st.write(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})


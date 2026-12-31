"""NovaTech GenAI Assistant — Cloud-Ready Streamlit App (Assignment 39).

Designed to deploy identically with zero code changes on:
1. Streamlit Community Cloud (Task 1)
2. Hugging Face Spaces — Streamlit SDK (Task 2)
"""

import os
import time
import streamlit as st
from dotenv import load_dotenv

from rag_utils import (
    GROQ_MODELS,
    OPENAI_MODELS,
    LightweightDocumentRetriever,
    chunk_documents,
    extract_text_from_file,
    generate_llm_response,
    generate_offline_demo_response,
    load_sample_retriever,
)

load_dotenv()

st.set_page_config(
    page_title="NovaTech GenAI Assistant",
    page_icon="🚀",
    layout="centered",
)


def read_secret(key_name: str) -> str:
    """Read secret seamlessly from environment variables (HF Spaces / local) OR st.secrets (Streamlit Cloud)."""
    env_val = os.getenv(key_name, "").strip()
    if env_val:
        return env_val
    try:
        if key_name in st.secrets:
            return str(st.secrets[key_name]).strip()
    except Exception:
        pass
    return ""


st.title("🚀 NovaTech GenAI Assistant")
st.caption(
    "Production-ready GenAI Chat & Document Q&A app deployable on **Streamlit Cloud** "
    "and **Hugging Face Spaces**."
)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "retriever" not in st.session_state:
    retriever_obj, n_chunks = load_sample_retriever()
    st.session_state.retriever = retriever_obj
    st.session_state.kb_label = f"Built-in sample (`novatech_ai_guide.txt`, {n_chunks} chunks)"

# Sidebar: Provider, Secrets & Document Upload
with st.sidebar:
    st.header("1. Model & Mode")
    mode = st.radio(
        "Assistant Mode",
        options=["Document Q&A (RAG)", "General Chat"],
        index=0,
    )

    provider = st.selectbox("LLM Provider", options=["Groq", "OpenAI"], index=0)
    model_list = GROQ_MODELS if provider == "Groq" else OPENAI_MODELS
    selected_model = st.selectbox("Model", options=model_list, index=0)
    temperature = st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.2, step=0.1)

    secret_env_name = "GROQ_API_KEY" if provider == "Groq" else "OPENAI_API_KEY"
    detected_key = read_secret(secret_env_name)

    if detected_key:
        st.success(f"`{secret_env_name}` loaded from Secrets / Env")
        active_api_key = detected_key
    else:
        st.info(
            f"No `{secret_env_name}` found in Secrets. Enter one below for full LLM replies, "
            "or test immediately in Demo Preview Mode."
        )
        active_api_key = st.text_input(
            f"Optional {secret_env_name}",
            type="password",
            placeholder="Paste API key for this session...",
        ).strip()

    st.divider()
    st.header("2. Knowledge Base (PDF / TXT)")
    uploaded_files = st.file_uploader(
        "Upload PDF, TXT, or MD files",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )

    col_a, col_b = st.columns(2)
    with col_a:
        index_btn = st.button("Index Uploads", type="primary", use_container_width=True)
    with col_b:
        reset_kb_btn = st.button("Use Sample Doc", use_container_width=True)

    if index_btn:
        if not uploaded_files:
            st.warning("Upload at least one PDF or TXT file first.")
        else:
            with st.spinner("Extracting text & indexing chunks..."):
                try:
                    all_pages = []
                    names = []
                    for uf in uploaded_files:
                        all_pages.extend(extract_text_from_file(uf.name, uf.getvalue()))
                        names.append(uf.name)
                    all_chunks = chunk_documents(all_pages, chunk_size=500, chunk_overlap=100)
                    st.session_state.retriever = LightweightDocumentRetriever(all_chunks)
                    st.session_state.kb_label = (
                        f"Uploaded ({', '.join(names)} — {len(all_chunks)} chunks)"
                    )
                    st.success(f"Indexed {len(all_chunks)} chunks!")
                except Exception as err:
                    st.error(f"Upload indexing error: `{err}`")

    if reset_kb_btn:
        retriever_obj, n_chunks = load_sample_retriever()
        st.session_state.retriever = retriever_obj
        st.session_state.kb_label = f"Built-in sample (`novatech_ai_guide.txt`, {n_chunks} chunks)"
        st.success("Loaded built-in sample document.")

    st.caption(f"Active KB: {st.session_state.kb_label}")

    st.divider()
    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# Render chat transcript
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            if msg.get("meta"):
                st.caption(msg["meta"])
            if msg.get("sources"):
                with st.expander("View Retrieved Document Excerpts"):
                    for src in msg["sources"]:
                        st.markdown(f"**{src['source']}** *(score: `{src['score']}`)*")
                        st.caption(src["text"])

# Chat input
if user_prompt := st.chat_input("Ask a question about the document or chat directly..."):
    prior_history = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    with st.chat_message("assistant"):
        with st.spinner("Generating response..."):
            t0 = time.perf_counter()
            retrieved = None
            if mode == "Document Q&A (RAG)" and st.session_state.retriever is not None:
                retrieved = st.session_state.retriever.search(user_prompt, top_k=3)

            try:
                if active_api_key:
                    reply = generate_llm_response(
                        question=user_prompt,
                        provider=provider,
                        model_name=selected_model,
                        api_key=active_api_key,
                        chat_history=prior_history,
                        retrieved_chunks=retrieved,
                        temperature=temperature,
                    )
                    mode_tag = f"{provider} ({selected_model})"
                else:
                    reply = generate_offline_demo_response(
                        question=user_prompt,
                        retrieved_chunks=retrieved,
                    )
                    mode_tag = "Demo Preview Mode"

                elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
                meta_text = f"Engine: {mode_tag} | Mode: {mode} | Latency: {elapsed_ms} ms"

                st.markdown(reply)
                st.caption(meta_text)

                if retrieved:
                    with st.expander("View Retrieved Document Excerpts"):
                        for src in retrieved:
                            st.markdown(f"**{src['source']}** *(score: `{src['score']}`)*")
                            st.caption(src["text"])

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": reply,
                    "meta": meta_text,
                    "sources": retrieved or [],
                })
            except Exception as err:
                err_msg = f"API Error ({provider}): `{err}`"
                st.error(err_msg)
                st.session_state.messages.append({"role": "assistant", "content": err_msg})

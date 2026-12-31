"""Streamlit Chat Interface for ChatGroq RAG Application (Assignment 30 — Tasks 7, 8 & 10).

Run locally:
    streamlit run app.py
"""

import os
import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage

from rag_engine import (
    ChatGroqRAGEngine,
    DEFAULT_GROQ_MODEL,
    RECOMMENDED_GROQ_MODELS,
)

load_dotenv()

st.set_page_config(
    page_title="ChatGroq Document RAG Assistant",
    page_icon="⚡",
    layout="centered",
)

st.title("⚡ ChatGroq Document Q&A RAG Assistant")
st.caption(
    "Ultra-fast grounded Q&A powered by **Groq (`ChatGroq`)**, **LangChain**, **FAISS**, and **Streamlit**."
)

# Initialize Streamlit session state
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []
if "rag_engine" not in st.session_state:
    st.session_state.rag_engine = None
if "index_status" not in st.session_state:
    st.session_state.index_status = None

# Sidebar: Configuration & Dynamic Document Uploader (Task 7 & 10)
with st.sidebar:
    st.header("1. Groq & RAG Settings")

    groq_key_present = bool(os.getenv("GROQ_API_KEY", "").strip())
    if groq_key_present:
        st.success("GROQ_API_KEY detected")
    else:
        api_key_input = st.text_input(
            "Enter GROQ_API_KEY",
            type="password",
            help="Get a free API key at https://console.groq.com or set GROQ_API_KEY in .env",
        )
        if api_key_input.strip():
            os.environ["GROQ_API_KEY"] = api_key_input.strip()
            groq_key_present = True
            st.success("GROQ_API_KEY set for this session")

    model_options = list(RECOMMENDED_GROQ_MODELS)
    if DEFAULT_GROQ_MODEL not in model_options:
        model_options.insert(0, DEFAULT_GROQ_MODEL)

    selected_model = st.selectbox(
        "Groq Model",
        options=model_options,
        index=model_options.index(DEFAULT_GROQ_MODEL),
    )
    embedding_backend = st.selectbox(
        "Embedding Backend",
        options=["huggingface", "openai", "ollama"],
        index=0,
        help="HuggingFace runs locally for free (all-MiniLM-L6-v2) so only GROQ_API_KEY is needed.",
    )

    with st.expander("Chunking & Retrieval Tuning"):
        chunk_size = st.slider("chunk_size", min_value=200, max_value=1200, value=450, step=50)
        chunk_overlap = st.slider("chunk_overlap", min_value=0, max_value=250, value=90, step=10)
        top_k = st.slider("Top-K retrieved chunks", min_value=1, max_value=8, value=4)

    st.divider()
    st.header("2. Upload Documents (PDF / TXT)")
    uploaded_files = st.file_uploader(
        "Upload one or more PDF or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True,
    )

    col_a, col_b = st.columns(2)
    with col_a:
        process_btn = st.button("Index Uploads", use_container_width=True, type="primary")
    with col_b:
        sample_btn = st.button("Load Sample Docs", use_container_width=True)

    if process_btn:
        if not groq_key_present:
            st.error("Please configure GROQ_API_KEY first.")
        elif not uploaded_files:
            st.warning("Please upload at least one PDF or TXT file before clicking Index Uploads.")
        else:
            with st.spinner("Loading, chunking, and indexing uploaded documents into FAISS..."):
                try:
                    engine = ChatGroqRAGEngine(
                        model_name=selected_model,
                        embedding_backend=embedding_backend,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                        top_k=top_k,
                    )
                    n_chunks = engine.index_from_uploaded_files(uploaded_files)
                    st.session_state.rag_engine = engine
                    st.session_state.index_status = (
                        f"Indexed {len(engine.indexed_files)} uploaded file(s) -> {n_chunks} chunks "
                        f"({', '.join(engine.indexed_files)})"
                    )
                    st.session_state.chat_messages = []
                    st.success(st.session_state.index_status)
                except Exception as err:
                    st.error(f"Failed to process uploaded files: `{err}`")

    if sample_btn:
        if not groq_key_present:
            st.error("Please configure GROQ_API_KEY first.")
        else:
            with st.spinner("Loading sample documents from data/ into FAISS..."):
                try:
                    engine = ChatGroqRAGEngine(
                        model_name=selected_model,
                        embedding_backend=embedding_backend,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                        top_k=top_k,
                    )
                    n_chunks = engine.index_from_directory("data")
                    st.session_state.rag_engine = engine
                    st.session_state.index_status = (
                        f"Indexed {len(engine.indexed_files)} sample file(s) -> {n_chunks} chunks "
                        f"({', '.join(engine.indexed_files)})"
                    )
                    st.session_state.chat_messages = []
                    st.success(st.session_state.index_status)
                except Exception as err:
                    st.error(f"Failed to load sample documents: `{err}`")

    st.divider()
    if st.session_state.index_status:
        st.info(st.session_state.index_status)
    else:
        st.warning("No documents indexed yet. Upload PDF/TXT files or click **Load Sample Docs**.")

    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.chat_messages = []
        st.rerun()

# Keep model / top_k synced if user tweaks sidebar after indexing
if st.session_state.rag_engine is not None:
    if st.session_state.rag_engine.model_name != selected_model:
        try:
            st.session_state.rag_engine.model_name = selected_model
            from rag_engine import get_chat_groq

            st.session_state.rag_engine.llm = get_chat_groq(model_name=selected_model, temperature=0.0)
            st.session_state.rag_engine.contextualize_chain = (
                st.session_state.rag_engine.contextualize_prompt
                | st.session_state.rag_engine.llm
                | st.session_state.rag_engine.contextualize_chain.last
            )
            st.session_state.rag_engine.answer_chain = (
                st.session_state.rag_engine.rag_prompt
                | st.session_state.rag_engine.llm
                | st.session_state.rag_engine.answer_chain.last
            )
        except Exception as err:
            st.sidebar.error(f"Model switch error: `{err}`")
    if st.session_state.rag_engine.retriever is not None:
        st.session_state.rag_engine.retriever.search_kwargs["k"] = top_k

# Render existing conversation messages (Task 7)
for msg in st.session_state.chat_messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            if msg.get("meta"):
                st.caption(msg["meta"])
            if msg.get("sources"):
                with st.expander("View Retrieved Grounding Sources"):
                    for s in msg["sources"]:
                        st.markdown(f"**{s['label']}**")
                        st.caption(s["snippet"])

# Chat Input Box (Task 7 & 8)
if user_query := st.chat_input("Ask a question or follow-up about your documents..."):
    if st.session_state.rag_engine is None:
        st.warning(
            "Please upload PDF/TXT documents and click **Index Uploads** (or click **Load Sample Docs**) "
            "in the sidebar before chatting."
        )
    else:
        # Build LangChain history from prior session_state messages BEFORE appending current prompt
        lc_history = [
            HumanMessage(content=m["content"]) if m["role"] == "user" else AIMessage(content=m["content"])
            for m in st.session_state.chat_messages
        ]

        st.session_state.chat_messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            with st.spinner(f"Retrieving context & generating answer with Groq ({selected_model})..."):
                try:
                    res = st.session_state.rag_engine.ask(user_query, chat_history=lc_history)
                    st.markdown(res["answer"])
                    meta = f"Model: {res['model']} | Latency: {res['latency_ms']} ms"
                    if res["standalone_query"] != user_query:
                        meta += f" | Rewritten query: \"{res['standalone_query']}\""
                    st.caption(meta)

                    if res["sources"]:
                        with st.expander("View Retrieved Grounding Sources"):
                            for s in res["sources"]:
                                st.markdown(f"**{s['label']}**")
                                st.caption(s["snippet"])

                    st.session_state.chat_messages.append({
                        "role": "assistant",
                        "content": res["answer"],
                        "meta": meta,
                        "sources": res["sources"],
                    })
                except Exception as err:
                    error_msg = (
                        f"I ran into an error while querying Groq: `{err}`\n\n"
                        "Please verify your `GROQ_API_KEY`, selected model availability, and internet connection."
                    )
                    st.error(error_msg)
                    st.session_state.chat_messages.append({
                        "role": "assistant",
                        "content": error_msg,
                    })

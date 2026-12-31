"""Streamlit Chat Interface for Conversational PDF Q&A Chatbot (Assignment 31 — Task 10).

Run locally:
    streamlit run app.py
"""

import os
import streamlit as st
from dotenv import load_dotenv

from pdf_rag_chatbot import ConversationalPDFChatbot

load_dotenv()

st.set_page_config(
    page_title="Conversational PDF Q&A Chatbot",
    page_icon="📄",
    layout="centered",
)

st.title("📄 Conversational PDF Q&A Chatbot")
st.caption(
    "Multi-turn PDF RAG Assistant with LangChain `MessagesPlaceholder`, History Trimming & Page Citations."
)

if "pdf_bot" not in st.session_state:
    st.session_state.pdf_bot = None
if "ui_messages" not in st.session_state:
    st.session_state.ui_messages = []
if "index_banner" not in st.session_state:
    st.session_state.index_banner = None

with st.sidebar:
    st.header("1. Model & Memory Settings")
    default_provider = os.getenv("LLM_PROVIDER", "openai").lower()
    providers = ["openai", "groq", "ollama"]
    if default_provider not in providers:
        default_provider = "openai"

    llm_provider = st.selectbox("LLM Provider", providers, index=providers.index(default_provider))
    embedding_backend = st.selectbox(
        "Embedding Backend",
        options=["huggingface", "openai", "ollama"],
        index=0,
        help="HuggingFace runs locally for free (all-MiniLM-L6-v2).",
    )

    trim_mode = st.radio(
        "History Trimming Strategy (Task 8)",
        options=["messages", "tokens"],
        format_func=lambda m: "Max Past Messages" if m == "messages" else "Max Token Length (approx.)",
    )
    if trim_mode == "messages":
        trim_limit = st.slider("Max messages retained", min_value=2, max_value=14, value=6, step=2)
    else:
        trim_limit = st.slider("Max history tokens retained", min_value=80, max_value=800, value=280, step=40)

    with st.expander("PDF Chunking Settings"):
        chunk_size = st.slider("chunk_size", min_value=250, max_value=1200, value=500, step=50)
        chunk_overlap = st.slider("chunk_overlap", min_value=0, max_value=250, value=100, step=10)
        top_k = st.slider("Top-K retrieved PDF chunks", min_value=1, max_value=8, value=4)

    st.divider()
    st.header("2. Upload PDF Documents")
    uploaded_pdfs = st.file_uploader(
        "Upload one or more PDF files",
        type=["pdf"],
        accept_multiple_files=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        index_uploads_btn = st.button("Index PDFs", type="primary", use_container_width=True)
    with col2:
        load_samples_btn = st.button("Load Sample PDFs", use_container_width=True)

    if index_uploads_btn:
        if not uploaded_pdfs:
            st.warning("Upload at least one PDF file first.")
        else:
            with st.spinner("Extracting PDF pages, chunking, and building FAISS index..."):
                try:
                    bot = ConversationalPDFChatbot(
                        llm_provider=llm_provider,
                        embedding_backend=embedding_backend,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                        top_k=top_k,
                        trim_mode=trim_mode,
                        trim_limit=trim_limit,
                    )
                    n_pages, n_chunks = bot.index_from_uploads(uploaded_pdfs)
                    st.session_state.pdf_bot = bot
                    st.session_state.ui_messages = []
                    st.session_state.index_banner = (
                        f"Indexed {n_pages} page(s) -> {n_chunks} chunks from: {', '.join(bot.indexed_files)}"
                    )
                    st.success(st.session_state.index_banner)
                except Exception as err:
                    st.error(f"PDF indexing error: `{err}`")

    if load_samples_btn:
        with st.spinner("Loading sample PDFs from data/ into FAISS..."):
            try:
                bot = ConversationalPDFChatbot(
                    llm_provider=llm_provider,
                    embedding_backend=embedding_backend,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    top_k=top_k,
                    trim_mode=trim_mode,
                    trim_limit=trim_limit,
                )
                n_pages, n_chunks = bot.index_from_directory("data")
                st.session_state.pdf_bot = bot
                st.session_state.ui_messages = []
                st.session_state.index_banner = (
                    f"Indexed {n_pages} sample PDF pages -> {n_chunks} chunks ({', '.join(bot.indexed_files)})"
                )
                st.success(st.session_state.index_banner)
            except Exception as err:
                st.error(f"Sample PDF loading error: `{err}`")

    st.divider()
    if st.session_state.index_banner:
        st.info(st.session_state.index_banner)
    else:
        st.warning("No PDFs indexed yet. Upload PDFs or click **Load Sample PDFs**.")

    if st.button("Reset Chat History", use_container_width=True):
        st.session_state.ui_messages = []
        if st.session_state.pdf_bot is not None:
            st.session_state.pdf_bot.reset_session("streamlit_pdf_user")
        st.rerun()

# Keep live trimming settings synchronized if changed mid-session
if st.session_state.pdf_bot is not None:
    st.session_state.pdf_bot.trim_mode = trim_mode
    st.session_state.pdf_bot.trim_limit = trim_limit
    if st.session_state.pdf_bot.retriever is not None:
        st.session_state.pdf_bot.retriever.search_kwargs["k"] = top_k

# Render chat transcript
for msg in st.session_state.ui_messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            if msg.get("meta"):
                st.caption(msg["meta"])
            if msg.get("sources"):
                with st.expander("View Retrieved PDF Page Excerpts"):
                    for s in msg["sources"]:
                        st.markdown(f"**{s['label']}**")
                        st.caption(s["snippet"])

if user_prompt := st.chat_input("Ask a question or follow-up about your PDF documents..."):
    if st.session_state.pdf_bot is None:
        st.warning("Please upload PDFs or click **Load Sample PDFs** in the sidebar first.")
    else:
        st.session_state.ui_messages.append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching PDF chunks & generating grounded answer..."):
                try:
                    res = st.session_state.pdf_bot.ask(user_prompt, session_id="streamlit_pdf_user")
                    st.markdown(res["answer"])
                    meta = (
                        f"History sent: {res['history_used']} msgs (~{res['approx_tokens_sent']} tokens) | "
                        f"Trimmed: {res['history_trimmed']}"
                    )
                    if res["standalone_query"] != user_prompt:
                        meta += f" | Rewritten query: \"{res['standalone_query']}\""
                    st.caption(meta)

                    if res["sources"]:
                        with st.expander("View Retrieved PDF Page Excerpts"):
                            for s in res["sources"]:
                                st.markdown(f"**{s['label']}**")
                                st.caption(s["snippet"])

                    st.session_state.ui_messages.append({
                        "role": "assistant",
                        "content": res["answer"],
                        "meta": meta,
                        "sources": res["sources"],
                    })
                except Exception as err:
                    st.error(f"Error generating PDF answer: `{err}`")

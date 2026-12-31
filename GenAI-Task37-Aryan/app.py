"""Streamlit PDF Query RAG Application backed by DataStax AstraDB (Assignment 37).

Uses `st.session_state` to persist conversation history, stored Q&A pairs, and active
AstraDB collection state across user interactions.

Run locally:
    streamlit run app.py
"""

import os
import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage

from astradb_rag import (
    AstraDBPDFRAG,
    DEFAULT_COLLECTION_NAME,
    DEFAULT_PDF_PATH,
    load_and_split_pdf,
    load_and_split_uploaded_pdf,
    verify_astradb_connection,
)

load_dotenv()

st.set_page_config(
    page_title="AstraDB PDF Query RAG",
    page_icon="☁️",
    layout="centered",
)

st.title("☁️ AstraDB PDF Query RAG Assistant")
st.caption(
    "Cloud Vector Database RAG powered by **DataStax AstraDB**, **LangChain**, "
    "and persistent **`st.session_state`** chat memory."
)

# Initialize Streamlit session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "qa_log" not in st.session_state:
    st.session_state.qa_log = []
if "astra_rag" not in st.session_state:
    st.session_state.astra_rag = None
if "collection_status" not in st.session_state:
    st.session_state.collection_status = None

with st.sidebar:
    st.header("1. AstraDB Connection")
    token_set = bool(os.getenv("ASTRA_DB_APPLICATION_TOKEN", "").strip())
    endpoint_set = bool(os.getenv("ASTRA_DB_API_ENDPOINT", "").strip())

    if token_set and endpoint_set:
        st.success("AstraDB credentials detected from `.env`")
    else:
        st.warning("Configure `ASTRA_DB_APPLICATION_TOKEN` & `ASTRA_DB_API_ENDPOINT` in `.env` or below:")
        tok_in = st.text_input("AstraDB Application Token", type="password")
        ep_in = st.text_input("AstraDB API Endpoint", placeholder="https://<db-id>-<region>.apps.astra.datastax.com")
        if tok_in.strip():
            os.environ["ASTRA_DB_APPLICATION_TOKEN"] = tok_in.strip()
        if ep_in.strip():
            os.environ["ASTRA_DB_API_ENDPOINT"] = ep_in.strip()

    collection_name = st.text_input(
        "AstraDB Collection Name",
        value=os.getenv("ASTRA_DB_COLLECTION", DEFAULT_COLLECTION_NAME),
    )

    llm_provider = st.selectbox(
        "LLM Provider",
        options=["openai", "groq", "ollama"],
        index=0,
    )
    embedding_backend = st.selectbox(
        "Embedding Model",
        options=["huggingface", "openai"],
        index=0,
        help="Note: Keep the same embedding model when reconnecting to an existing AstraDB collection (dimension must match).",
    )
    top_k = st.slider("Top-K retrieved PDF chunks", min_value=1, max_value=8, value=4)

    if st.button("Verify AstraDB Connection", use_container_width=True):
        try:
            conn_info = verify_astradb_connection()
            st.success(
                f"Connected to AstraDB (`{conn_info['keyspace']}`)!\n\n"
                f"Collections: {conn_info['existing_collections'] or 'None yet'}"
            )
        except Exception as err:
            st.error(f"Connection failed: `{err}`")

    st.divider()
    st.header("2. Index or Connect PDF")
    uploaded_pdf = st.file_uploader("Upload a PDF to index in AstraDB", type=["pdf"])
    clear_old = st.checkbox("Clear existing chunks in collection before indexing", value=True)

    c1, c2 = st.columns(2)
    with c1:
        index_upload_btn = st.button("Index Upload", type="primary", use_container_width=True)
    with c2:
        index_sample_btn = st.button("Index Sample PDF", use_container_width=True)

    reconnect_btn = st.button("Connect to Existing AstraDB Collection", use_container_width=True)

    if index_upload_btn:
        if uploaded_pdf is None:
            st.warning("Upload a PDF file first.")
        else:
            with st.spinner("Splitting PDF, generating embeddings & uploading to AstraDB..."):
                try:
                    pages, chunks = load_and_split_uploaded_pdf(uploaded_pdf)
                    rag = AstraDBPDFRAG(
                        collection_name=collection_name,
                        embedding_backend=embedding_backend,
                        llm_provider=llm_provider,
                        top_k=top_k,
                    )
                    n_stored = rag.index_chunks(chunks, clear_existing=clear_old)
                    st.session_state.astra_rag = rag
                    st.session_state.collection_status = (
                        f"Indexed `{uploaded_pdf.name}` ({len(pages)} pages -> {n_stored} chunks) "
                        f"into AstraDB collection `{collection_name}`"
                    )
                    st.success(st.session_state.collection_status)
                except Exception as err:
                    st.error(f"Indexing failed: `{err}`")

    if index_sample_btn:
        with st.spinner("Indexing sample 5-page PDF into AstraDB..."):
            try:
                pages, chunks = load_and_split_pdf(DEFAULT_PDF_PATH)
                rag = AstraDBPDFRAG(
                    collection_name=collection_name,
                    embedding_backend=embedding_backend,
                    llm_provider=llm_provider,
                    top_k=top_k,
                )
                n_stored = rag.index_chunks(chunks, clear_existing=clear_old)
                st.session_state.astra_rag = rag
                st.session_state.collection_status = (
                    f"Indexed `{DEFAULT_PDF_PATH.name}` ({len(pages)} pages -> {n_stored} chunks) "
                    f"into AstraDB collection `{collection_name}`"
                )
                st.success(st.session_state.collection_status)
            except Exception as err:
                st.error(f"Sample indexing failed: `{err}`")

    if reconnect_btn:
        with st.spinner(f"Connecting to persisted AstraDB collection '{collection_name}'..."):
            try:
                rag = AstraDBPDFRAG(
                    collection_name=collection_name,
                    embedding_backend=embedding_backend,
                    llm_provider=llm_provider,
                    top_k=top_k,
                )
                probe = rag.verify_persistence()
                st.session_state.astra_rag = rag
                st.session_state.collection_status = (
                    f"Connected to persisted AstraDB collection `{collection_name}` "
                    f"(verified {len(probe)} sample retrieval match(es))"
                )
                st.success(st.session_state.collection_status)
            except Exception as err:
                st.error(f"Reconnect failed: `{err}`")

    st.divider()
    if st.session_state.collection_status:
        st.info(st.session_state.collection_status)
    else:
        st.caption("Index a PDF or connect to an existing AstraDB collection to begin chatting.")

    if st.button("Clear Chat Session", use_container_width=True):
        st.session_state.messages = []
        st.session_state.qa_log = []
        st.rerun()

# Render existing conversation history stored in st.session_state
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("View Retrieved AstraDB PDF Sources"):
                for s in msg["sources"]:
                    st.markdown(f"**{s['label']}**")
                    st.caption(s["snippet"])

# Chat input
if user_q := st.chat_input("Ask a question about your PDF stored in AstraDB..."):
    if st.session_state.astra_rag is None:
        st.warning(
            "Please click **Index Sample PDF**, **Index Upload**, or **Connect to Existing AstraDB Collection** "
            "in the sidebar first."
        )
    else:
        lc_history = [
            HumanMessage(content=m["content"]) if m["role"] == "user" else AIMessage(content=m["content"])
            for m in st.session_state.messages
        ]

        st.session_state.messages.append({"role": "user", "content": user_q})
        with st.chat_message("user"):
            st.markdown(user_q)

        with st.chat_message("assistant"):
            with st.spinner("Querying DataStax AstraDB & generating grounded answer..."):
                try:
                    st.session_state.astra_rag.retriever.search_kwargs["k"] = top_k
                    res = st.session_state.astra_rag.ask(user_q, chat_history=lc_history)
                    st.markdown(res["answer"])
                    if res["sources"]:
                        with st.expander("View Retrieved AstraDB PDF Sources"):
                            for s in res["sources"]:
                                st.markdown(f"**{s['label']}**")
                                st.caption(s["snippet"])

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": res["answer"],
                        "sources": res["sources"],
                    })
                    st.session_state.qa_log.append({
                        "question": user_q,
                        "answer": res["answer"],
                        "sources": [s["label"] for s in res["sources"]],
                    })
                except Exception as err:
                    st.error(f"Error querying AstraDB RAG: `{err}`")

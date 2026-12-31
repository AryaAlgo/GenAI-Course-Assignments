"""Streamlit Chat Interface for Conversational Q&A RAG Assistant (Assignment 28 — Task 10)."""

import os
import streamlit as st
from dotenv import load_dotenv

from conversational_rag import ConversationalRAGAssistant

load_dotenv()

st.set_page_config(
    page_title="Conversational RAG Assistant",
    page_icon="💬",
    layout="centered",
)

st.title("💬 Conversational Q&A RAG Assistant")
st.caption(
    "LangChain Document Q&A with `MessagesPlaceholder` Memory, History Trimming & FAISS Grounding"
)


@st.cache_resource
def load_assistant(llm_provider: str, embedding_backend: str):
    bot = ConversationalRAGAssistant(
        data_dir="data",
        llm_provider=llm_provider,
        embedding_backend=embedding_backend,
        chunk_size=450,
        chunk_overlap=90,
        top_k=4,
    )
    n_docs, n_chunks = bot.build_index()
    return bot, n_docs, n_chunks


with st.sidebar:
    st.header("RAG & Memory Settings")
    default_provider = os.getenv("LLM_PROVIDER", "openai").lower()
    providers = ["openai", "groq", "ollama"]
    if default_provider not in providers:
        default_provider = "openai"

    llm_provider = st.selectbox(
        "LLM Provider",
        options=providers,
        index=providers.index(default_provider),
    )
    embedding_backend = st.selectbox(
        "Embedding Backend",
        options=["huggingface", "openai", "ollama"],
        index=0,
        help="HuggingFace runs locally for free (all-MiniLM-L6-v2).",
    )

    st.divider()
    st.subheader("History Trimming (Task 8)")
    trim_mode = st.radio(
        "Trimming Strategy",
        options=["messages", "tokens"],
        index=0,
        format_func=lambda m: "Max Messages" if m == "messages" else "Max Tokens (approx.)",
    )
    if trim_mode == "messages":
        trim_limit = st.slider("Max history messages kept", min_value=2, max_value=14, value=6, step=2)
    else:
        trim_limit = st.slider("Max history tokens kept", min_value=80, max_value=800, value=250, step=50)

    st.divider()
    if st.button("Reset Chat History", use_container_width=True):
        st.session_state.ui_messages = []
        if "assistant_ready" in st.session_state:
            st.session_state.assistant_obj.reset_session("streamlit_user")
        st.rerun()

try:
    assistant, doc_count, chunk_count = load_assistant(llm_provider, embedding_backend)
    assistant.trim_mode = trim_mode
    assistant.trim_limit = trim_limit
    st.session_state.assistant_ready = True
    st.session_state.assistant_obj = assistant
    st.sidebar.success(f"FAISS Ready: {doc_count} docs -> {chunk_count} chunks")
except Exception as err:
    st.error(
        f"Failed to initialize RAG Assistant ({llm_provider} / {embedding_backend}). "
        f"Check your API key in `.env` or Ollama daemon.\n\nError: `{err}`"
    )
    st.stop()

if "ui_messages" not in st.session_state:
    st.session_state.ui_messages = []

# Render conversation history
for msg in st.session_state.ui_messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("meta"):
            st.caption(msg["meta"])

# Handle user query
if user_prompt := st.chat_input("Ask a question or follow-up about NovaTech documents..."):
    st.session_state.ui_messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving grounded context and generating answer..."):
            try:
                res = assistant.ask(user_prompt, session_id="streamlit_user")
                st.markdown(res["answer"])
                meta_text = (
                    f"Sources: {', '.join(res['sources']) or 'None'} | "
                    f"History passed: {res['history_used_messages']} msgs "
                    f"(trimmed: {res['trimmed_count']})"
                )
                if res["standalone_query"] != user_prompt:
                    meta_text += f" | Rewritten query: \"{res['standalone_query']}\""
                st.caption(meta_text)
                st.session_state.ui_messages.append({
                    "role": "assistant",
                    "content": res["answer"],
                    "meta": meta_text,
                })
            except Exception as err:
                st.error(f"Error generating response: `{err}`")

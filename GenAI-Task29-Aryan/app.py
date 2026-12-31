"""Simple Streamlit Q&A Chatbot UI supporting OpenAI & Ollama (Assignment 29 — Task 8)."""

import os
import time
import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage

from qa_engine import get_answer, verify_ollama_running

load_dotenv()

st.set_page_config(page_title="Unified Q&A Chatbot", page_icon="🤖", layout="centered")

st.title("🤖 Unified Q&A Chatbot (OpenAI & Ollama)")
st.caption("Pure conversational Q&A — switch seamlessly between Cloud API (OpenAI) and Local Open-Source (Ollama).")

with st.sidebar:
    st.header("Model Selection")
    model_type = st.radio(
        "Choose Backend Model",
        options=["openai", "ollama"],
        format_func=lambda m: "OpenAI (Cloud API)" if m == "openai" else "Ollama (Local Open-Source)",
    )

    use_history = st.checkbox("Enable multi-turn memory", value=True)
    temperature = st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.2, step=0.1)

    st.divider()
    if model_type == "openai":
        has_key = bool(os.getenv("OPENAI_API_KEY", "").strip())
        if has_key:
            st.success(f"OpenAI Ready (`{os.getenv('OPENAI_MODEL', 'gpt-4o-mini')}`)")
        else:
            st.warning("Set `OPENAI_API_KEY` in `.env` to use OpenAI.")
    else:
        running, pulled = verify_ollama_running()
        target_model = os.getenv("OLLAMA_MODEL", "llama3")
        if running:
            st.success(f"Ollama Running (`{target_model}`)")
            if pulled:
                st.caption("Pulled models: " + ", ".join(pulled[:5]))
        else:
            st.warning("Ollama server not detected on `localhost:11434`. Run `ollama serve`.")

    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

# Render conversation messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("meta"):
            st.caption(msg["meta"])

# Chat input
if user_question := st.chat_input("Ask any question..."):
    st.session_state.messages.append({"role": "user", "content": user_question})
    with st.chat_message("user"):
        st.markdown(user_question)

    lc_history = None
    if use_history and len(st.session_state.messages) > 1:
        lc_history = [
            HumanMessage(content=m["content"]) if m["role"] == "user" else AIMessage(content=m["content"])
            for m in st.session_state.messages[:-1]
        ]

    with st.chat_message("assistant"):
        with st.spinner(f"Generating answer using {model_type.upper()}..."):
            try:
                t0 = time.perf_counter()
                answer = get_answer(
                    question=user_question,
                    model_type=model_type,
                    chat_history=lc_history,
                    temperature=temperature,
                )
                elapsed = time.perf_counter() - t0
                meta = f"Model: {model_type.upper()} | Latency: {elapsed:.2f}s | Memory: {'ON' if use_history else 'OFF'}"
                st.markdown(answer)
                st.caption(meta)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "meta": meta,
                })
            except Exception as err:
                st.error(f"Could not generate answer with `{model_type}`: `{err}`")

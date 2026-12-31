"""Optional Streamlit Chat Interface for Stateful Chatbot (Assignment 27 — Task 6)."""

import os
import streamlit as st
from dotenv import load_dotenv

from stateful_chatbot import DEFAULT_SYSTEM_PROMPT, StatefulChatbot

load_dotenv()

st.set_page_config(page_title="Stateful LangChain Chatbot", page_icon="💬", layout="centered")
st.title("💬 Stateful Chatbot with Conversation History")
st.caption("LangChain `MessagesPlaceholder` + Sliding History Trimming (Messages or Tokens)")

with st.sidebar:
    st.header("Conversation Settings")
    default_provider = os.getenv("LLM_PROVIDER", "openai").lower()
    providers = ["openai", "groq", "ollama", "huggingface"]
    if default_provider not in providers:
        default_provider = "openai"

    provider = st.selectbox("LLM Provider", providers, index=providers.index(default_provider))
    trim_mode = st.radio(
        "Trimming Mode",
        options=["messages", "tokens"],
        format_func=lambda m: "Max Past Messages" if m == "messages" else "Max Token Budget (approx.)",
    )
    if trim_mode == "messages":
        trim_limit = st.slider("Max past messages kept", min_value=2, max_value=14, value=6, step=2)
    else:
        trim_limit = st.slider("Max history tokens kept", min_value=60, max_value=600, value=200, step=40)

    if st.button("Clear Conversation History", use_container_width=True):
        st.session_state.pop("bot", None)
        st.session_state.ui_messages = []
        st.rerun()

# Initialize or re-sync StatefulChatbot instance in session state
if "bot" not in st.session_state or st.session_state.get("bot_provider") != provider:
    try:
        st.session_state.bot = StatefulChatbot(
            system_prompt=DEFAULT_SYSTEM_PROMPT,
            llm_provider=provider,
            trim_mode=trim_mode,
            trim_limit=trim_limit,
        )
        st.session_state.bot_provider = provider
        st.session_state.ui_messages = []
    except Exception as err:
        st.error(f"Could not initialize `{provider}` LLM. Check `.env`.\n\nError: `{err}`")
        st.stop()

bot: StatefulChatbot = st.session_state.bot
bot.trim_mode = trim_mode
bot.trim_limit = trim_limit

if "ui_messages" not in st.session_state:
    st.session_state.ui_messages = []

for msg in st.session_state.ui_messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("stats"):
            st.caption(msg["stats"])

if user_prompt := st.chat_input("Ask a question or follow-up (e.g., 'Explain Python lists')..."):
    st.session_state.ui_messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                res = bot.ask(user_prompt)
                st.markdown(res["response"])
                stats = (
                    f"History sent: {res['history_used']} msgs (~{res['approx_tokens_sent']} tokens) | "
                    f"Trimmed: {res['history_trimmed']} | Stored total: {res['history_total']}"
                )
                st.caption(stats)
                st.session_state.ui_messages.append({
                    "role": "assistant",
                    "content": res["response"],
                    "stats": stats,
                })
            except Exception as err:
                st.error(f"LLM Error: `{err}`")

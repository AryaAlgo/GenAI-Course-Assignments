"""Streamlit Chatbot App powered by Local Ollama & Tracked with LangSmith (Assignment 24)."""

import os
import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_ollama import ChatOllama

# Load LangSmith and Ollama configuration from .env
load_dotenv()

if os.getenv("LANGSMITH_API_KEY") and not os.getenv("LANGCHAIN_API_KEY"):
    os.environ["LANGCHAIN_API_KEY"] = os.environ["LANGSMITH_API_KEY"]
if os.getenv("LANGSMITH_TRACING", "").lower() == "true":
    os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
if os.getenv("LANGSMITH_PROJECT") and not os.getenv("LANGCHAIN_PROJECT"):
    os.environ["LANGCHAIN_PROJECT"] = os.environ["LANGSMITH_PROJECT"]

st.set_page_config(page_title="Ollama Local Chatbot", page_icon="🦙", layout="centered")

st.title("🦙 Local Ollama Chatbot")
st.caption("Powered by LangChain + Ollama (local LLM) with LangSmith Observability")

# Sidebar Configuration
with st.sidebar:
    st.header("Model Settings")
    default_model = os.getenv("OLLAMA_MODEL", "llama3")
    model_options = ["llama3", "llama3.2", "mistral", "gemma2"]
    if default_model not in model_options:
        model_options.insert(0, default_model)

    selected_model = st.selectbox(
        "Ollama Model",
        options=model_options,
        index=model_options.index(default_model),
        help="Make sure you pulled this model first with `ollama pull <model>`.",
    )
    temperature = st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.4, step=0.1)
    system_prompt = st.text_area(
        "System Prompt",
        value="You are a helpful, accurate, and concise AI assistant running locally via Ollama.",
        height=90,
    )

    st.divider()
    tracing_on = os.getenv("LANGSMITH_TRACING", "false").lower() == "true" and bool(os.getenv("LANGSMITH_API_KEY"))
    project_name = os.getenv("LANGSMITH_PROJECT", "GenAI-Task24-Ollama-Chatbot")
    if tracing_on:
        st.success(f"LangSmith Tracing: Active\n\nProject: `{project_name}`")
    else:
        st.warning("LangSmith Tracing: Not configured\n\nAdd `LANGSMITH_API_KEY` in `.env`.")

    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# Initialize multi-turn chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Render existing conversation messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Build LangChain prompt & chain
prompt_template = ChatPromptTemplate.from_messages([
    ("system", "{system_prompt}"),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{user_input}"),
])

llm = ChatOllama(model=selected_model, temperature=temperature)
chat_chain = prompt_template | llm | StrOutputParser()

# Handle new user input
if user_input := st.chat_input("Ask anything to your local Ollama model..."):
    with st.chat_message("user"):
        st.markdown(user_input)

    # Convert stored session messages to LangChain message objects
    lc_history = [
        HumanMessage(content=m["content"]) if m["role"] == "user" else AIMessage(content=m["content"])
        for m in st.session_state.messages
    ]

    with st.chat_message("assistant"):
        try:
            with st.spinner(f"Generating response with {selected_model}..."):
                reply = chat_chain.invoke(
                    {
                        "system_prompt": system_prompt,
                        "chat_history": lc_history,
                        "user_input": user_input,
                    },
                    config={
                        "run_name": "Ollama-Streamlit-Chat-Turn",
                        "tags": ["assignment-24", "streamlit-chatbot", selected_model],
                        "metadata": {
                            "model": selected_model,
                            "temperature": temperature,
                            "turn_number": len(st.session_state.messages) // 2 + 1,
                        },
                    },
                )
            st.markdown(reply)
            st.session_state.messages.append({"role": "user", "content": user_input})
            st.session_state.messages.append({"role": "assistant", "content": reply})
        except Exception as err:
            st.error(
                f"Could not reach local Ollama model `{selected_model}`.\n\n"
                f"Ensure Ollama is running (`ollama serve`) and the model is pulled (`ollama pull {selected_model}`).\n\n"
                f"Error details: `{err}`"
            )

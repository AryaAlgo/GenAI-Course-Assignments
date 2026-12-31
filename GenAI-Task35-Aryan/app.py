"""Streamlit Text-to-Math Problem Solver Agent with Session State (Assignment 35 — Task 3).

Run locally:
    streamlit run app.py
"""

import os
import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage

from math_agent import TextToMathAgent

load_dotenv()

st.set_page_config(
    page_title="Text-to-Math Problem Solver Agent",
    page_icon="🧮",
    layout="centered",
)

st.title("🧮 Text-to-Math Problem Solver Agent")
st.caption(
    "Step-by-step word problem, percentage, and algebra solver powered by **LangChain Agents** "
    "and persistent **`st.session_state`** math memory."
)

# Task 3: Initialize st.session_state for conversation history & Q&A log
if "messages" not in st.session_state:
    st.session_state.messages = []
if "qa_history" not in st.session_state:
    st.session_state.qa_history = []
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

with st.sidebar:
    st.header("Agent Settings")
    default_provider = os.getenv("LLM_PROVIDER", "openai").lower()
    providers = ["openai", "ollama", "huggingface"]
    if default_provider not in providers:
        default_provider = "openai"

    selected_provider = st.selectbox(
        "LLM Provider",
        options=providers,
        index=providers.index(default_provider),
        help="Configure API keys or Ollama model in .env",
    )

    st.divider()
    st.subheader("Quick Sample Problems")
    samples = [
        ("Arithmetic Word Problem", "A bookstore sold 14 notebooks at Rs. 85 each and 9 pens at Rs. 25 each. What was the total revenue?"),
        ("Percentage Problem", "A laptop originally costs Rs. 64,000. It is discounted by 15%, and then 18% GST is added. What is the final price?"),
        ("Simple Algebra", "Solve for x: 4x + 9 = 37, and then tell me what 3x + 5 equals."),
        ("Follow-Up (Uses Session Context)", "Now divide that final result equally among 4 people."),
    ]
    for btn_label, sample_q in samples:
        if st.button(btn_label, use_container_width=True):
            st.session_state.pending_question = sample_q

    st.divider()
    st.subheader(f"Stored Q&A History ({len(st.session_state.qa_history)})")
    if st.session_state.qa_history:
        for idx, item in enumerate(st.session_state.qa_history, start=1):
            with st.expander(f"Q{idx}: {item['question'][:38]}..."):
                st.markdown(f"**Question:** {item['question']}")
                st.markdown(f"**Answer:** {item['answer']}")
    else:
        st.caption("No math problems solved in this session yet.")

    st.divider()
    if st.button("Clear Session History", use_container_width=True):
        st.session_state.messages = []
        st.session_state.qa_history = []
        st.session_state.pending_question = None
        st.rerun()

# Initialize or reload TextToMathAgent when provider changes
if "math_agent" not in st.session_state or st.session_state.get("agent_provider") != selected_provider:
    try:
        st.session_state.math_agent = TextToMathAgent(llm_provider=selected_provider)
        st.session_state.agent_provider = selected_provider
    except Exception as err:
        st.error(
            f"Could not initialize `{selected_provider}` LLM. Check your `.env` configuration.\n\n"
            f"Error: `{err}`"
        )
        st.stop()

# Render full conversation history from st.session_state
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("steps"):
            with st.expander("View Step-by-Step Tool Calculations"):
                for step in msg["steps"]:
                    st.markdown(f"- **Step {step['step']} (`{step['tool']}`):** `{step['output']}`")

# Accept either typed chat input or a sidebar sample button click
typed_prompt = st.chat_input("Enter a math word problem, percentage, algebra equation, or follow-up...")
active_prompt = typed_prompt or st.session_state.pending_question
st.session_state.pending_question = None

if active_prompt:
    # Build LangChain chat history from prior st.session_state messages BEFORE appending current question
    lc_history = [
        HumanMessage(content=m["content"]) if m["role"] == "user" else AIMessage(content=m["content"])
        for m in st.session_state.messages
    ]

    st.session_state.messages.append({"role": "user", "content": active_prompt})
    with st.chat_message("user"):
        st.markdown(active_prompt)

    with st.chat_message("assistant"):
        with st.spinner("Breaking problem into steps & running math tools..."):
            try:
                result = st.session_state.math_agent.solve(active_prompt, chat_history=lc_history)
                st.markdown(result["answer"])

                if result["steps"]:
                    with st.expander("View Step-by-Step Tool Calculations"):
                        for step in result["steps"]:
                            st.markdown(f"- **Step {step['step']} (`{step['tool']}`):** `{step['output']}`")

                # Persist assistant turn and Q&A pair in st.session_state
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "steps": result["steps"],
                })
                st.session_state.qa_history.append({
                    "question": active_prompt,
                    "answer": result["answer"],
                    "steps": result["steps"],
                })
                st.rerun()
            except Exception as err:
                err_text = f"Error solving problem: `{err}`"
                st.error(err_text)
                st.session_state.messages.append({"role": "assistant", "content": err_text})

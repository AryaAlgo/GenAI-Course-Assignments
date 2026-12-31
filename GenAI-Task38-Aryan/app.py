"""Streamlit CodeLlama Coding Assistant Application (Assignment 38 — Part 2: Tasks 4 & 5).

Run locally:
    streamlit run app.py
"""

import os
import streamlit as st
from dotenv import load_dotenv

from codellama_assistant import (
    DEFAULT_MODEL,
    run_code_task,
    verify_ollama_codellama,
)
from prompts import TASK_TYPES

load_dotenv()

st.set_page_config(
    page_title="CodeLlama Local Coding Assistant",
    page_icon="💻",
    layout="wide",
)

st.title("💻 CodeLlama Local Coding Assistant")
st.caption(
    "Generate, explain, debug, and optimize Python code 100% locally using **Ollama (`codellama:7b`)**, "
    "**LangChain**, and **Streamlit**."
)

# Built-in sample inputs for quick one-click testing across all 4 modes
SAMPLE_INPUTS = {
    "Generate Code": (
        "Write a Python function `is_prime(n: int) -> bool` to check prime numbers efficiently, "
        "plus a helper `primes_up_to(limit: int) -> list[int]` using the Sieve of Eratosthenes."
    ),
    "Explain Code": (
        "def group_anagrams(words):\n"
        "    groups = {}\n"
        "    for word in words:\n"
        "        key = ''.join(sorted(word.lower()))\n"
        "        groups.setdefault(key, []).append(word)\n"
        "    return list(groups.values())"
    ),
    "Debug Code": (
        "def calculate_average(numbers):\n"
        "    total = 0\n"
        "    for i in range(len(numbers) + 1):\n"
        "        total += numbers[i]\n"
        "    return total / len(numbers)\n\n"
        "print(calculate_average([]))"
    ),
    "Optimize Code": (
        "def find_common_elements(list_a, list_b):\n"
        "    common = []\n"
        "    for x in list_a:\n"
        "        for y in list_b:\n"
        "            if x == y:\n"
        "                if x not in common:\n"
        "                    common.append(x)\n"
        "    return common"
    ),
}

# Initialize Streamlit session state
if "run_history" not in st.session_state:
    st.session_state.run_history = []
if "code_input" not in st.session_state:
    st.session_state.code_input = SAMPLE_INPUTS["Generate Code"]
if "selected_task" not in st.session_state:
    st.session_state.selected_task = "Generate Code"

# Sidebar: Local Ollama status, model selection & quick samples
with st.sidebar:
    st.header("Ollama & CodeLlama Settings")

    model_options = ["codellama:7b", "codellama:7b-instruct", "codellama:13b", "codellama:latest"]
    if DEFAULT_MODEL not in model_options:
        model_options.insert(0, DEFAULT_MODEL)

    selected_model = st.selectbox(
        "CodeLlama Model",
        options=model_options,
        index=model_options.index(DEFAULT_MODEL),
        help="Pull your chosen model first via `ollama pull codellama:7b`.",
    )
    temperature = st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.2, step=0.1)

    status = verify_ollama_codellama(model_name=selected_model)
    if status["ollama_running"] and status["model_available"]:
        st.success(f"Ollama Active & `{selected_model}` Ready")
    elif status["ollama_running"]:
        st.warning(
            f"Ollama is running, but `{selected_model}` was not found.\n\n"
            f"Run: `ollama pull {selected_model}`"
        )
        if status["pulled_models"]:
            st.caption("Installed models: " + ", ".join(status["pulled_models"][:6]))
    else:
        st.error(
            "Ollama server not detected at `http://localhost:11434`.\n\n"
            "Start it in Terminal with: `ollama serve`"
        )

    st.divider()
    st.subheader("Load Sample Input")
    for t_name in TASK_TYPES:
        if st.button(f"Sample: {t_name}", use_container_width=True):
            st.session_state.selected_task = t_name
            st.session_state.code_input = SAMPLE_INPUTS[t_name]
            st.rerun()

    st.divider()
    if st.button("Clear Output History", use_container_width=True):
        st.session_state.run_history = []
        st.rerun()

# Main Layout: Task 4 Controls (Dropdown + Text Area + Output Display)
col_left, col_right = st.columns([1, 1], gap="large")

with col_left:
    st.subheader("Input")
    task_type = st.selectbox(
        "Select Task Type",
        options=TASK_TYPES,
        index=TASK_TYPES.index(st.session_state.selected_task),
        key="task_dropdown",
    )
    st.session_state.selected_task = task_type

    language = "Python"
    if task_type == "Generate Code":
        language = st.selectbox("Target Language", ["Python", "SQL", "JavaScript", "Bash"], index=0)

    placeholder_map = {
        "Generate Code": "Describe the function, script, or algorithm you want CodeLlama to write...",
        "Explain Code": "Paste the Python code snippet you want explained step by step...",
        "Debug Code": "Paste the buggy Python code snippet you want CodeLlama to fix...",
        "Optimize Code": "Paste the working code you want refactored and optimized...",
    }

    user_code_or_prompt = st.text_area(
        "Prompt or Code Snippet",
        value=st.session_state.code_input,
        height=260,
        placeholder=placeholder_map[task_type],
    )
    st.session_state.code_input = user_code_or_prompt

    error_trace = ""
    if task_type == "Debug Code":
        error_trace = st.text_input(
            "Optional Error Message / Traceback",
            placeholder="e.g., IndexError: list index out of range / ZeroDivisionError",
        )

    run_btn = st.button(f"Run {task_type}", type="primary", use_container_width=True)

with col_right:
    st.subheader("CodeLlama Output")
    if run_btn:
        if not user_code_or_prompt.strip():
            st.warning("Please enter a prompt or code snippet before running.")
        else:
            with st.spinner(f"Running `{task_type}` locally with `{selected_model}`..."):
                try:
                    res = run_code_task(
                        task_type=task_type,
                        user_input=user_code_or_prompt,
                        language=language,
                        error_context=error_trace,
                        model_name=selected_model,
                        temperature=temperature,
                    )
                    st.session_state.run_history.insert(0, {
                        "task_type": res["task_type"],
                        "model": res["model"],
                        "latency_sec": res["latency_sec"],
                        "input": user_code_or_prompt,
                        "output": res["output"],
                    })
                except Exception as err:
                    st.error(
                        f"Could not generate output from `{selected_model}`.\n\n"
                        f"Ensure Ollama is running (`ollama serve`) and `ollama pull {selected_model}` "
                        f"has completed.\n\nDetails: `{err}`"
                    )

    if st.session_state.run_history:
        latest = st.session_state.run_history[0]
        st.caption(
            f"Task: **{latest['task_type']}** | Model: `{latest['model']}` | "
            f"Latency: **{latest['latency_sec']}s**"
        )
        st.markdown(latest["output"])
    else:
        st.info("Select a task type, enter a prompt or code snippet, and click **Run** to see structured CodeLlama output here.")

# Previous Runs History
if len(st.session_state.run_history) > 1:
    st.divider()
    st.subheader("Previous Runs in This Session")
    for idx, item in enumerate(st.session_state.run_history[1:], start=1):
        with st.expander(f"#{idx} — {item['task_type']} ({item['model']} | {item['latency_sec']}s)"):
            st.markdown("**Input:**")
            st.code(item["input"], language="python")
            st.markdown("**CodeLlama Output:**")
            st.markdown(item["output"])

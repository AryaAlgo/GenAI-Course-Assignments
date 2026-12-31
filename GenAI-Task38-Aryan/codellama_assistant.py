"""CodeLlama Local Coding Assistant using Ollama & LangChain (Assignment 38).

Implements:
- Task 1: `verify_ollama_codellama()` checking local Ollama daemon & pulled CodeLlama model
- Task 2: `basic_codellama_prompt()` direct LangChain `ChatOllama` interaction
- Task 3: Modular developer functions:
    1. `generate_code(...)`
    2. `explain_code(...)`
    3. `debug_code(...)`
    4. `optimize_code(...)`
- Unified dispatcher `run_code_task(...)` and interactive Terminal CLI
"""

import json
import os
import time
import urllib.error
import urllib.request
from typing import Dict, List, Optional, Tuple

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama

from prompts import (
    DEBUG_CODE_PROMPT,
    EXPLAIN_CODE_PROMPT,
    GENERATE_CODE_PROMPT,
    OPTIMIZE_CODE_PROMPT,
    TASK_TYPES,
)

load_dotenv()

DEFAULT_MODEL = os.getenv("OLLAMA_CODE_MODEL", "codellama:7b")
DEFAULT_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")


def verify_ollama_codellama(
    model_name: Optional[str] = None,
    base_url: Optional[str] = None,
) -> Dict[str, object]:
    """Task 1: Verify Ollama is running locally and check whether the target CodeLlama model is pulled."""
    target_model = model_name or os.getenv("OLLAMA_CODE_MODEL", DEFAULT_MODEL)
    url = (base_url or os.getenv("OLLAMA_BASE_URL", DEFAULT_BASE_URL)).rstrip("/")

    try:
        with urllib.request.urlopen(f"{url}/api/tags", timeout=3) as resp:
            if resp.status == 200:
                payload = json.loads(resp.read().decode("utf-8"))
                pulled_models = [m.get("name", "") for m in payload.get("models", [])]
                model_found = any(
                    m == target_model or m.startswith(target_model.split(":")[0] + ":")
                    for m in pulled_models
                )
                return {
                    "ollama_running": True,
                    "base_url": url,
                    "target_model": target_model,
                    "model_available": model_found,
                    "pulled_models": pulled_models,
                }
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        pass

    return {
        "ollama_running": False,
        "base_url": url,
        "target_model": target_model,
        "model_available": False,
        "pulled_models": [],
    }


def get_codellama_llm(
    model_name: Optional[str] = None,
    temperature: float = 0.2,
    base_url: Optional[str] = None,
) -> ChatOllama:
    """Initialize LangChain's `ChatOllama` wrapper pointing at local CodeLlama."""
    selected = model_name or os.getenv("OLLAMA_CODE_MODEL", DEFAULT_MODEL)
    url = base_url or os.getenv("OLLAMA_BASE_URL", DEFAULT_BASE_URL)
    return ChatOllama(
        model=selected,
        base_url=url,
        temperature=temperature,
    )


def basic_codellama_prompt(
    prompt_text: str,
    model_name: Optional[str] = None,
    temperature: float = 0.2,
) -> Tuple[str, float]:
    """Task 2: Send a simple direct prompt to CodeLlama via LangChain and return (response, seconds)."""
    llm = get_codellama_llm(model_name=model_name, temperature=temperature)
    t0 = time.perf_counter()
    msg = llm.invoke(prompt_text)
    elapsed = round(time.perf_counter() - t0, 2)
    text = msg.content if hasattr(msg, "content") else str(msg)
    return text.strip(), elapsed


# ---------------------------------------------------------------------------
# Task 3: Four Core Code Assistant Functions
# ---------------------------------------------------------------------------
def generate_code(
    requirement: str,
    language: str = "Python",
    model_name: Optional[str] = None,
    temperature: float = 0.2,
) -> str:
    """Task 3.1: Generate clean, documented code from a natural-language specification."""
    if not requirement.strip():
        raise ValueError("Requirement prompt cannot be empty.")
    llm = get_codellama_llm(model_name=model_name, temperature=temperature)
    chain = GENERATE_CODE_PROMPT | llm | StrOutputParser()
    return chain.invoke({"language": language, "user_input": requirement.strip()}).strip()


def explain_code(
    code_snippet: str,
    model_name: Optional[str] = None,
    temperature: float = 0.2,
) -> str:
    """Task 3.2: Produce a structured, step-by-step explanation of a code snippet."""
    if not code_snippet.strip():
        raise ValueError("Code snippet cannot be empty.")
    llm = get_codellama_llm(model_name=model_name, temperature=temperature)
    chain = EXPLAIN_CODE_PROMPT | llm | StrOutputParser()
    return chain.invoke({"user_input": code_snippet.strip()}).strip()


def debug_code(
    buggy_code: str,
    error_context: str = "No traceback provided — inspect for syntax, runtime, and logic bugs.",
    model_name: Optional[str] = None,
    temperature: float = 0.1,
) -> str:
    """Task 3.3: Diagnose root causes and return fixed, verified code."""
    if not buggy_code.strip():
        raise ValueError("Buggy code input cannot be empty.")
    llm = get_codellama_llm(model_name=model_name, temperature=temperature)
    chain = DEBUG_CODE_PROMPT | llm | StrOutputParser()
    err_note = error_context.strip() or "No traceback provided — inspect for syntax, runtime, and logic bugs."
    return chain.invoke({"user_input": buggy_code.strip(), "error_context": err_note}).strip()


def optimize_code(
    code_snippet: str,
    model_name: Optional[str] = None,
    temperature: float = 0.2,
) -> str:
    """Task 3.4: Suggest performance and readability improvements with refactored code."""
    if not code_snippet.strip():
        raise ValueError("Code snippet cannot be empty.")
    llm = get_codellama_llm(model_name=model_name, temperature=temperature)
    chain = OPTIMIZE_CODE_PROMPT | llm | StrOutputParser()
    return chain.invoke({"user_input": code_snippet.strip()}).strip()


def run_code_task(
    task_type: str,
    user_input: str,
    language: str = "Python",
    error_context: str = "",
    model_name: Optional[str] = None,
    temperature: float = 0.2,
) -> Dict[str, object]:
    """Unified dispatcher mapping Task 4 UI dropdown choices to Task 3 functions."""
    t0 = time.perf_counter()

    if task_type == "Generate Code":
        output = generate_code(
            requirement=user_input,
            language=language,
            model_name=model_name,
            temperature=temperature,
        )
    elif task_type == "Explain Code":
        output = explain_code(
            code_snippet=user_input,
            model_name=model_name,
            temperature=temperature,
        )
    elif task_type == "Debug Code":
        output = debug_code(
            buggy_code=user_input,
            error_context=error_context,
            model_name=model_name,
            temperature=min(temperature, 0.2),
        )
    elif task_type == "Optimize Code":
        output = optimize_code(
            code_snippet=user_input,
            model_name=model_name,
            temperature=temperature,
        )
    else:
        raise ValueError(f"Unsupported task_type '{task_type}'. Expected one of: {TASK_TYPES}")

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "task_type": task_type,
        "model": model_name or os.getenv("OLLAMA_CODE_MODEL", DEFAULT_MODEL),
        "latency_sec": elapsed,
        "output": output,
    }


def run_cli():
    """Simple interactive Terminal CLI for testing CodeLlama locally."""
    status = verify_ollama_codellama()
    print("=" * 64)
    print("  Local CodeLlama Coding Assistant (Ollama + LangChain)")
    print("=" * 64)
    print(f"Ollama Running:  {status['ollama_running']} ({status['base_url']})")
    print(f"Target Model:    {status['target_model']} (Available: {status['model_available']})\n")

    for i, task in enumerate(TASK_TYPES, start=1):
        print(f"  {i}. {task}")

    choice = input("\nSelect task [1-4, default 1]: ").strip() or "1"
    idx = int(choice) - 1 if choice.isdigit() and 1 <= int(choice) <= 4 else 0
    selected_task = TASK_TYPES[idx]

    print(f"\nSelected: {selected_task}")
    user_text = input("Enter your prompt or single-line code snippet: ").strip()
    if not user_text:
        print("Empty input. Exiting.")
        return

    res = run_code_task(selected_task, user_text)
    print(f"\n=== CodeLlama Output ({res['model']} | {res['latency_sec']}s) ===\n")
    print(res["output"])


if __name__ == "__main__":
    run_cli()

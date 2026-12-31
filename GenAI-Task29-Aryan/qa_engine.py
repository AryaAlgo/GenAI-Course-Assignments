"""Unified Q&A Chatbot Engine supporting OpenAI (Cloud) & Ollama (Local) — Assignment 29.

Implements:
- Shared ChatPromptTemplate (System + Human) reused identically across OpenAI & Ollama
- Optional multi-turn conversation history prompt (MessagesPlaceholder)
- Task 7: `get_answer(question, model_type="openai")` switching seamlessly between OpenAI & Ollama
- Task 8 (CLI Option): Simple interactive command-line Q&A chatbot with live model switching
"""

import os
import time
from typing import List, Optional, Tuple
import urllib.request
import urllib.error

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

load_dotenv()

SYSTEM_INSTRUCTION = (
    "You are a helpful, accurate, and concise Q&A assistant. "
    "Answer user questions clearly and maintain conversational context when prior messages are provided."
)

# Shared single-turn prompt template used by both OpenAI (Task 2) and Ollama (Task 5)
QA_PROMPT_TEMPLATE = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_INSTRUCTION),
    ("human", "{question}"),
])

# Shared multi-turn prompt template with conversation history (Task 3 & Unified App)
MULTI_TURN_PROMPT_TEMPLATE = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_INSTRUCTION),
    MessagesPlaceholder(variable_name="chat_history", optional=True),
    ("human", "{question}"),
])


def verify_ollama_running(base_url: Optional[str] = None) -> Tuple[bool, List[str]]:
    """Task 4 helper: Check whether the local Ollama daemon is reachable and list pulled models."""
    url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
    try:
        with urllib.request.urlopen(f"{url}/api/tags", timeout=3) as resp:
            if resp.status == 200:
                import json

                payload = json.loads(resp.read().decode("utf-8"))
                models = [m.get("name", "") for m in payload.get("models", [])]
                return True, models
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        pass
    return False, []


def get_chat_model(model_type: str = "openai", temperature: float = 0.2):
    """Initialize either OpenAI (cloud API) or Ollama (local open-source) LangChain chat model."""
    choice = model_type.strip().lower()

    if choice == "openai":
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY is not set. Add it to your .env file or shell environment."
            )
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            temperature=temperature,
        )

    if choice == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=os.getenv("OLLAMA_MODEL", "llama3"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            temperature=temperature,
        )

    raise ValueError(
        f"Unsupported model_type '{model_type}'. Please choose 'openai' or 'ollama'."
    )


def get_answer(
    question: str,
    model_type: str = "openai",
    chat_history: Optional[List[BaseMessage]] = None,
    temperature: float = 0.2,
) -> str:
    """Task 7: Return an answer to `question` from the selected model ('openai' or 'ollama')."""
    llm = get_chat_model(model_type=model_type, temperature=temperature)
    parser = StrOutputParser()

    if chat_history:
        chain = MULTI_TURN_PROMPT_TEMPLATE | llm | parser
        return chain.invoke({
            "chat_history": chat_history,
            "question": question,
        })

    chain = QA_PROMPT_TEMPLATE | llm | parser
    return chain.invoke({"question": question})


def run_cli():
    """Task 8 (CLI Option): Simple interactive terminal Q&A chatbot with model switching."""
    print("=" * 60)
    print("  Unified Q&A Chatbot (OpenAI Cloud / Ollama Local)")
    print("=" * 60)
    print("Commands: '/switch' to change model | '/clear' to reset history | 'quit' to exit\n")

    current_model = ""
    while current_model not in ("openai", "ollama"):
        choice = input("Choose initial model ('openai' or 'ollama') [default: openai]: ").strip().lower()
        current_model = choice or "openai"

    history: List[BaseMessage] = []
    print(f"\nActive model: {current_model.upper()}. Ask your question below!\n")

    while True:
        user_q = input(f"You ({current_model}): ").strip()
        if not user_q:
            continue
        if user_q.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        if user_q.lower() == "/clear":
            history.clear()
            print("Conversation history cleared.\n")
            continue
        if user_q.lower() == "/switch":
            current_model = "ollama" if current_model == "openai" else "openai"
            print(f"Switched active model to: {current_model.upper()}\n")
            continue

        try:
            t0 = time.perf_counter()
            answer = get_answer(user_q, model_type=current_model, chat_history=history)
            elapsed = time.perf_counter() - t0
            print(f"\nAssistant [{current_model.upper()} | {elapsed:.2f}s]:\n{answer}\n")
            history.append(HumanMessage(content=user_q))
            history.append(AIMessage(content=answer))
        except Exception as err:
            print(f"\nError calling {current_model.upper()}: {err}\n")


if __name__ == "__main__":
    run_cli()

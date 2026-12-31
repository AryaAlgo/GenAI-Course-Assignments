"""Task 1: Basic Ollama Chat with LangChain & LangSmith Tracing (Assignment 24).

Prerequisites:
1. Ollama running locally (`ollama serve`)
2. Model pulled locally (`ollama pull llama3` or `ollama pull mistral`)
3. LangSmith API key configured in `.env` (copy `.env.example` -> `.env`)
"""

import os
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

# Load LangSmith & Ollama settings from .env
load_dotenv()

# Ensure both modern (LANGSMITH_*) and legacy (LANGCHAIN_*) tracing vars stay in sync
if os.getenv("LANGSMITH_API_KEY") and not os.getenv("LANGCHAIN_API_KEY"):
    os.environ["LANGCHAIN_API_KEY"] = os.environ["LANGSMITH_API_KEY"]
if os.getenv("LANGSMITH_TRACING", "").lower() == "true":
    os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
if os.getenv("LANGSMITH_PROJECT") and not os.getenv("LANGCHAIN_PROJECT"):
    os.environ["LANGCHAIN_PROJECT"] = os.environ["LANGSMITH_PROJECT"]


def run_basic_chat(prompt_text, model_name=None):
    """Send a simple prompt to a local Ollama model via LangChain and trace it in LangSmith."""
    selected_model = model_name or os.getenv("OLLAMA_MODEL", "llama3")

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful, concise AI assistant running locally via Ollama."),
        ("human", "{question}"),
    ])

    llm = ChatOllama(model=selected_model, temperature=0.3)
    chain = prompt | llm | StrOutputParser()

    response = chain.invoke(
        {"question": prompt_text},
        config={
            "run_name": "Task1-Basic-Ollama-Prompt",
            "tags": ["assignment-24", "ollama", selected_model],
            "metadata": {"assignment": "GenAI-Task24", "model": selected_model},
        },
    )
    return selected_model, response


if __name__ == "__main__":
    tracing_enabled = os.getenv("LANGSMITH_TRACING", "false").lower() == "true"
    project_name = os.getenv("LANGSMITH_PROJECT", "GenAI-Task24-Ollama-Chatbot")

    sample_prompt = (
        "Explain in 3 concise bullet points how running a local LLM with Ollama "
        "differs from calling a cloud LLM API."
    )

    model_used, reply = run_basic_chat(sample_prompt)

    print(f"Ollama Model:      {model_used}")
    print(f"LangSmith Tracing: {'ENABLED' if tracing_enabled else 'DISABLED'} (Project: {project_name})")
    print(f"\nPrompt:\n{sample_prompt}")
    print(f"\nResponse:\n{reply}")

"""HuggingFace & LangChain Integration Module (Assignment 36).

Demonstrates replacing closed-source APIs (like OpenAI) with open-source
HuggingFace models using LangChain's official `langchain_huggingface` wrappers:
- `HuggingFaceEndpoint` (remote HuggingFace Inference API via HUGGINGFACEHUB_API_TOKEN)
- `ChatHuggingFace` (ChatModel wrapper supporting system + human ChatPromptTemplate)
- `HuggingFacePipeline` (optional local Transformers pipeline for e.g. google/flan-t5-base)
"""

import os
import time
from typing import Optional

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate

load_dotenv()

DEFAULT_HF_MODEL = os.getenv("HF_MODEL_ID", "mistralai/Mistral-7B-Instruct-v0.3")
DEFAULT_LOCAL_MODEL = os.getenv("HF_LOCAL_MODEL_ID", "google/flan-t5-base")


def get_hf_token() -> str:
    """Retrieve HuggingFace API token from environment variables."""
    token = (
        os.getenv("HUGGINGFACEHUB_API_TOKEN", "").strip()
        or os.getenv("HF_TOKEN", "").strip()
    )
    if not token:
        raise ValueError(
            "HUGGINGFACEHUB_API_TOKEN is not set. Generate a free Read token at "
            "https://huggingface.co/settings/tokens and add it to `.env`."
        )
    return token


def get_hf_endpoint(
    repo_id: Optional[str] = None,
    task: str = "text-generation",
    max_new_tokens: int = 256,
    temperature: float = 0.2,
):
    """Initialize a LangChain HuggingFaceEndpoint wrapper for an open-source Hub model."""
    from langchain_huggingface import HuggingFaceEndpoint

    token = get_hf_token()
    model_id = repo_id or os.getenv("HF_MODEL_ID", DEFAULT_HF_MODEL)

    return HuggingFaceEndpoint(
        repo_id=model_id,
        task=task,
        huggingfacehub_api_token=token,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )


def get_hf_chat_model(
    repo_id: Optional[str] = None,
    max_new_tokens: int = 256,
    temperature: float = 0.2,
):
    """Wrap HuggingFaceEndpoint with ChatHuggingFace for native system/human chat prompts."""
    from langchain_huggingface import ChatHuggingFace

    endpoint = get_hf_endpoint(
        repo_id=repo_id,
        task="text-generation",
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )
    return ChatHuggingFace(llm=endpoint)


def get_local_hf_pipeline(
    model_id: Optional[str] = None,
    task: str = "text2text-generation",
    max_new_tokens: int = 200,
):
    """Optional offline runner: load a lightweight local model (e.g., google/flan-t5-base)."""
    from langchain_huggingface import HuggingFacePipeline

    chosen = model_id or os.getenv("HF_LOCAL_MODEL_ID", DEFAULT_LOCAL_MODEL)
    return HuggingFacePipeline.from_model_id(
        model_id=chosen,
        task=task,
        pipeline_kwargs={"max_new_tokens": max_new_tokens},
    )


def build_prompt_template_chain(llm):
    """Section 2: Standard PromptTemplate LCEL chain (drop-in replacement for OpenAI)."""
    prompt = PromptTemplate(
        input_variables=["topic", "question"],
        template=(
            "You are a concise Generative AI Engineer answering a question about {topic}.\n"
            "Question: {question}\n"
            "Answer clearly in 3-4 sentences:"
        ),
    )
    return prompt | llm | StrOutputParser()


def build_chat_prompt_chain(chat_llm):
    """Section 3: ChatPromptTemplate chain with explicit system + human messages."""
    chat_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a concise Generative AI Engineer specializing in {topic}. "
            "Follow instructions strictly and respond clearly in 3-4 sentences.",
        ),
        ("human", "{question}"),
    ])
    return chat_prompt | chat_llm | StrOutputParser()


def run_cli():
    """Interactive CLI comparing PromptTemplate vs ChatPromptTemplate on HuggingFace."""
    print("=" * 64)
    print("  HuggingFace + LangChain Integration CLI (Assignment 36)")
    print("=" * 64)
    model_id = os.getenv("HF_MODEL_ID", DEFAULT_HF_MODEL)
    print(f"Configured HuggingFace Model: {model_id}")

    chat_llm = get_hf_chat_model(repo_id=model_id)
    chat_chain = build_chat_prompt_chain(chat_llm)

    print("Ask any question (type 'quit' to exit).\n")
    while True:
        q = input("You: ").strip()
        if not q:
            continue
        if q.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        t0 = time.perf_counter()
        ans = chat_chain.invoke({"topic": "Artificial Intelligence & Software Engineering", "question": q})
        elapsed = time.perf_counter() - t0
        print(f"\nHuggingFace ({model_id} | {elapsed:.2f}s):\n{ans}\n")


if __name__ == "__main__":
    run_cli()

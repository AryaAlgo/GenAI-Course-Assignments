"""Reusable LangChain Text Summarization Module (Assignment 34 — Tasks 2–13).

Supports all 4 summarization strategies via `summarize_document(text, method="map_reduce")`:
- "prompt"     : Direct PromptTemplate -> LLM -> StrOutputParser
- "stuff"      : LangChain `load_summarize_chain(..., chain_type="stuff")`
- "map_reduce" : LangChain `load_summarize_chain(..., chain_type="map_reduce")`
- "refine"     : LangChain `load_summarize_chain(..., chain_type="refine")`

Compatible with LangChain 0.3.x (`langchain.chains.summarize`), LangChain 1.x
(`langchain_classic.chains.summarize`), and pure LCEL fallback if legacy chains are absent.
Supports OpenAI (default), Groq, and local Ollama via `LLM_PROVIDER` in `.env`.
"""

import os
import time
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

DEFAULT_DATA_PATH = Path(__file__).resolve().parent / "data" / "enterprise_genai_report.txt"

# Reusable PromptTemplates
BASIC_SUMMARY_PROMPT = PromptTemplate(
    input_variables=["text"],
    template=(
        "System Instruction: You are an expert technical editor and executive summarizer. "
        "Read the document carefully and write a clear, accurate, well-structured summary "
        "capturing all major themes and key takeaways without adding outside facts.\n\n"
        "Document:\n{text}\n\n"
        "Summary:"
    ),
)

SHORT_5_6_LINE_PROMPT = PromptTemplate(
    input_variables=["text"],
    template=(
        "System Instruction: You are an executive summarizer. Summarize the document below "
        "in strictly 5 to 6 concise lines suitable for a busy leadership briefing.\n\n"
        "Document:\n{text}\n\n"
        "Short Summary (5-6 lines):"
    ),
)

BULLET_POINT_PROMPT = PromptTemplate(
    input_variables=["text"],
    template=(
        "System Instruction: You are a senior technical analyst. Summarize the document below "
        "into 6 to 8 crisp, high-signal bullet points covering every key section.\n\n"
        "Document:\n{text}\n\n"
        "Bullet-Point Summary:"
    ),
)

MAP_PROMPT = PromptTemplate(
    input_variables=["text"],
    template=(
        "Write a concise, information-dense summary of the following document section:\n\n"
        "{text}\n\n"
        "CONCISE SECTION SUMMARY:"
    ),
)

COMBINE_PROMPT = PromptTemplate(
    input_variables=["text"],
    template=(
        "You are an executive technical writer. Combine the following section summaries into "
        "one coherent, well-structured final summary covering all key insights without repetition:\n\n"
        "{text}\n\n"
        "FINAL COMBINED SUMMARY:"
    ),
)

REFINE_INITIAL_PROMPT = PromptTemplate(
    input_variables=["text"],
    template=(
        "Write a clear, concise summary of the following opening section of a document:\n\n"
        "{text}\n\n"
        "INITIAL SUMMARY:"
    ),
)

REFINE_UPDATE_PROMPT = PromptTemplate(
    input_variables=["existing_answer", "text"],
    template=(
        "Your job is to produce a cohesive final summary.\n"
        "We have provided an existing summary up to a certain point:\n"
        "{existing_answer}\n\n"
        "Refine the existing summary (only if needed) with additional important context below:\n"
        "------------\n"
        "{text}\n"
        "------------\n"
        "Given the new context, return the updated, well-structured summary. "
        "If the new context is not useful, return the original summary."
    ),
)


def get_llm(provider: Optional[str] = None, temperature: float = 0.0):
    """Initialize a LangChain chat model (OpenAI default, Groq, or local Ollama)."""
    selected = (provider or os.getenv("LLM_PROVIDER", "openai")).strip().lower()

    if selected == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
            temperature=temperature,
        )
    if selected == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=os.getenv("OLLAMA_MODEL", "llama3"),
            temperature=temperature,
        )

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=temperature,
    )


def load_text_document(file_path: Path = DEFAULT_DATA_PATH) -> List[Document]:
    """Task 1: Load a long text document using LangChain's TextLoader."""
    loader = TextLoader(str(file_path), encoding="utf-8")
    return loader.load()


def split_documents(
    docs: List[Document],
    chunk_size: int = 1500,
    chunk_overlap: int = 200,
) -> List[Document]:
    """Split long Document(s) into overlapping chunks for Map-Reduce and Refine chains."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(docs)


def _import_load_summarize_chain():
    """Import LangChain's `load_summarize_chain` across both 0.3.x and 1.x setups."""
    try:
        from langchain.chains.summarize import load_summarize_chain

        return load_summarize_chain
    except ImportError:
        try:
            from langchain_classic.chains.summarize import load_summarize_chain

            return load_summarize_chain
        except ImportError:
            return None


def _run_lcel_fallback(
    docs: List[Document],
    llm,
    chain_type: str,
    return_intermediate_steps: bool = False,
) -> dict:
    """Clean LCEL fallback if `load_summarize_chain` is unavailable in the local LangChain version."""
    parser = StrOutputParser()

    if chain_type == "stuff":
        combined = "\n\n".join(d.page_content for d in docs)
        out = (BASIC_SUMMARY_PROMPT | llm | parser).invoke({"text": combined})
        return {"output_text": out}

    if chain_type == "map_reduce":
        map_chain = MAP_PROMPT | llm | parser
        reduce_chain = COMBINE_PROMPT | llm | parser
        intermediates = [map_chain.invoke({"text": d.page_content}) for d in docs]
        final_out = reduce_chain.invoke({"text": "\n\n".join(intermediates)})
        res = {"output_text": final_out}
        if return_intermediate_steps:
            res["intermediate_steps"] = intermediates
        return res

    if chain_type == "refine":
        init_chain = REFINE_INITIAL_PROMPT | llm | parser
        refine_chain = REFINE_UPDATE_PROMPT | llm | parser
        current = init_chain.invoke({"text": docs[0].page_content})
        intermediates = [current]
        for d in docs[1:]:
            current = refine_chain.invoke({"existing_answer": current, "text": d.page_content})
            intermediates.append(current)
        res = {"output_text": current}
        if return_intermediate_steps:
            res["intermediate_steps"] = intermediates
        return res

    raise ValueError(f"Unsupported chain_type: {chain_type}")


def run_summarize_chain(
    docs: List[Document],
    llm,
    chain_type: Literal["stuff", "map_reduce", "refine"] = "map_reduce",
    return_intermediate_steps: bool = False,
) -> dict:
    """Execute LangChain's `load_summarize_chain` (with LCEL fallback if legacy module is absent)."""
    load_summarize_chain = _import_load_summarize_chain()

    if load_summarize_chain is None:
        return _run_lcel_fallback(
            docs=docs,
            llm=llm,
            chain_type=chain_type,
            return_intermediate_steps=return_intermediate_steps,
        )

    if chain_type == "stuff":
        chain = load_summarize_chain(
            llm=llm,
            chain_type="stuff",
            prompt=BASIC_SUMMARY_PROMPT,
        )
        return chain.invoke({"input_documents": docs})

    if chain_type == "map_reduce":
        chain = load_summarize_chain(
            llm=llm,
            chain_type="map_reduce",
            map_prompt=MAP_PROMPT,
            combine_prompt=COMBINE_PROMPT,
            return_intermediate_steps=return_intermediate_steps,
        )
        return chain.invoke({"input_documents": docs})

    if chain_type == "refine":
        chain = load_summarize_chain(
            llm=llm,
            chain_type="refine",
            question_prompt=REFINE_INITIAL_PROMPT,
            refine_prompt=REFINE_UPDATE_PROMPT,
            return_intermediate_steps=return_intermediate_steps,
        )
        return chain.invoke({"input_documents": docs})

    raise ValueError(f"Unsupported chain_type '{chain_type}'. Use 'stuff', 'map_reduce', or 'refine'.")


def summarize_document(
    text: str,
    method: str = "map_reduce",
    llm=None,
    chunk_size: int = 1500,
    chunk_overlap: int = 200,
) -> str:
    """Task 13: Reusable document summarizer supporting 'prompt', 'stuff', 'map_reduce', and 'refine'."""
    if not text or not text.strip():
        raise ValueError("Input text cannot be empty.")

    normalized_method = method.strip().lower().replace("-", "_")
    valid_methods = {"prompt", "stuff", "map_reduce", "refine"}
    if normalized_method not in valid_methods:
        raise ValueError(
            f"Unsupported summarization method '{method}'. Choose from: {sorted(valid_methods)}"
        )

    active_llm = llm or get_llm()

    if normalized_method == "prompt":
        chain = BASIC_SUMMARY_PROMPT | active_llm | StrOutputParser()
        return chain.invoke({"text": text})

    base_doc = [Document(page_content=text, metadata={"source": "input_text"})]

    if normalized_method == "stuff":
        res = run_summarize_chain(base_doc, llm=active_llm, chain_type="stuff")
        return res["output_text"]

    # Chunk document for map_reduce and refine strategies
    chunks = split_documents(base_doc, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    res = run_summarize_chain(chunks, llm=active_llm, chain_type=normalized_method)
    return res["output_text"]


if __name__ == "__main__":
    docs = load_text_document()
    full_text = docs[0].page_content
    print(f"Loaded {DEFAULT_DATA_PATH.name} ({len(full_text):,} characters).")
    chosen = input("Choose summarization method ('prompt', 'stuff', 'map_reduce', 'refine') [default: map_reduce]: ").strip() or "map_reduce"
    t0 = time.perf_counter()
    summary = summarize_document(full_text, method=chosen)
    elapsed = time.perf_counter() - t0
    print(f"\n=== Summary ({chosen.upper()} | {elapsed:.2f}s) ===\n{summary}")

"""Modular LangChain Prompting, Structured Output, Chains & LCEL Pipeline (Assignment 25).

Uses LangChain and Pydantic only. Supports both OpenAI (default) and local Ollama via
the LLM_PROVIDER environment variable (`openai` or `ollama`).
"""

import os
from pathlib import Path
from dotenv import load_dotenv

from langchain_community.document_loaders import (
    CSVLoader,
    DirectoryLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_community.vectorstores import FAISS
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import (
    RunnableBranch,
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import ValidationError

from schemas import Answer

load_dotenv()


def get_llm_and_embeddings(provider=None):
    """Initialize chat LLM and embedding model for OpenAI (default) or local Ollama."""
    selected = (provider or os.getenv("LLM_PROVIDER", "openai")).strip().lower()

    if selected == "ollama":
        from langchain_ollama import ChatOllama, OllamaEmbeddings

        llm = ChatOllama(model=os.getenv("OLLAMA_MODEL", "llama3"), temperature=0)
        embeddings = OllamaEmbeddings(
            model=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
        )
        return llm, embeddings

    from langchain_openai import ChatOpenAI, OpenAIEmbeddings

    llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)
    embeddings = OpenAIEmbeddings(
        model=os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")
    )
    return llm, embeddings


def build_knowledge_vectorstore(data_dir="data", embeddings=None, chunk_size=400, chunk_overlap=80):
    """Load .txt, .csv, .pdf documents from data/, split into chunks, and store in FAISS."""
    loaders = [
        DirectoryLoader(
            data_dir,
            glob="**/*.txt",
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"},
        ),
        DirectoryLoader(
            data_dir,
            glob="**/*.csv",
            loader_cls=CSVLoader,
            loader_kwargs={"encoding": "utf-8"},
        ),
        DirectoryLoader(
            data_dir,
            glob="**/*.pdf",
            loader_cls=PyPDFLoader,
        ),
    ]

    docs = []
    for loader in loaders:
        docs.extend(loader.load())

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return docs, chunks, vectorstore


def format_docs_with_sources(docs):
    """Format retrieved Document objects into a clean context block with source metadata."""
    formatted = []
    for idx, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        row = doc.metadata.get("row")
        loc = f"page {page + 1}" if page is not None else (f"row {row}" if row is not None else "full text")
        formatted.append(f"[Doc {idx} | Source: {source} ({loc})]\n{doc.page_content.strip()}")
    return "\n\n---\n\n".join(formatted)


def parse_with_retry_and_fallback(raw_text, parser, llm, question, max_retries=2):
    """Task 4: Validate LLM output against Pydantic schema with retry and graceful fallback."""
    current_text = raw_text
    last_error = None

    for attempt in range(max_retries + 1):
        try:
            return parser.parse(current_text), attempt
        except (OutputParserException, ValidationError, ValueError) as err:
            last_error = err
            if attempt < max_retries:
                repair_prompt = ChatPromptTemplate.from_messages([
                    (
                        "system",
                        "You fix malformed outputs so they strictly satisfy the required JSON schema. "
                        "Return ONLY valid JSON with no markdown fences or extra commentary.\n{format_instructions}",
                    ),
                    (
                        "human",
                        "Original question: {question}\n"
                        "Invalid output:\n{bad_output}\n"
                        "Validation error:\n{error_msg}\n\n"
                        "Return the corrected JSON object now.",
                    ),
                ])
                repair_chain = repair_prompt | llm | StrOutputParser()
                current_text = repair_chain.invoke({
                    "format_instructions": parser.get_format_instructions(),
                    "question": question,
                    "bad_output": current_text,
                    "error_msg": str(err),
                })

    # Graceful fallback when schema compliance still fails after retries
    fallback = Answer(
        answer=f"Fallback response (schema validation failed after {max_retries} retries): {str(raw_text)[:200]}",
        confidence=0.0,
        source=f"Fallback Handler ({type(last_error).__name__})",
    )
    return fallback, max_retries


def build_conditional_chain(llm, retriever):
    """Task 6: Route factual/company queries to RAG retrieval and other queries directly to the LLM."""
    classifier_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Classify whether the user question is a 'factual' question (asking for specific facts, "
            "company policies, leave days, stipends, employee details, or technical guidelines) or "
            "'general' (creative writing, greetings, brainstorming, or opinion). "
            "Respond with ONLY one word: factual or general.",
        ),
        ("human", "{question}"),
    ])
    classifier_chain = classifier_prompt | llm | StrOutputParser() | RunnableLambda(lambda s: s.strip().lower())

    rag_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Answer the factual question strictly using the retrieved context below. "
            "Cite the source filename in your response.\n\nContext:\n{context}",
        ),
        ("human", "{question}"),
    ])
    rag_branch = (
        RunnableParallel({
            "context": RunnableLambda(lambda x: format_docs_with_sources(retriever.invoke(x["question"]))),
            "question": RunnableLambda(lambda x: x["question"]),
        })
        | rag_prompt
        | llm
        | StrOutputParser()
        | RunnableLambda(lambda ans: {"route": "factual (RAG retrieval)", "response": ans})
    )

    direct_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a creative, friendly AI assistant. Respond directly and helpfully."),
        ("human", "{question}"),
    ])
    direct_branch = (
        RunnableLambda(lambda x: {"question": x["question"]})
        | direct_prompt
        | llm
        | StrOutputParser()
        | RunnableLambda(lambda ans: {"route": "general (Direct LLM)", "response": ans})
    )

    branch = RunnableBranch(
        (lambda x: "factual" in x["category"], rag_branch),
        direct_branch,
    )

    return (
        RunnableParallel({
            "category": classifier_chain,
            "question": RunnableLambda(lambda x: x["question"]),
        })
        | branch
    )


def build_parallel_chain(llm, retriever):
    """Task 7: Generate answer, 1-sentence summary, and 3 follow-up questions in parallel."""
    answer_prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer the user's question accurately using the provided context.\n\nContext:\n{context}"),
        ("human", "{question}"),
    ])
    summary_prompt = ChatPromptTemplate.from_messages([
        ("system", "Write a single crisp 1-sentence executive summary of the context relevant to the question.\n\nContext:\n{context}"),
        ("human", "{question}"),
    ])
    followup_prompt = ChatPromptTemplate.from_messages([
        ("system", "Suggest 3 brief, relevant follow-up questions the user might ask next based on the context.\n\nContext:\n{context}"),
        ("human", "{question}"),
    ])

    context_prep = RunnableParallel({
        "context": RunnableLambda(lambda q: format_docs_with_sources(retriever.invoke(q))),
        "question": RunnablePassthrough(),
    })

    parallel_branches = RunnableParallel({
        "answer": answer_prompt | llm | StrOutputParser(),
        "summary": summary_prompt | llm | StrOutputParser(),
        "follow_up_questions": followup_prompt | llm | StrOutputParser(),
    })

    return context_prep | parallel_branches


def build_lcel_rag_chain(llm, retriever, structured=True):
    """Task 9: End-to-end LCEL RAG chain: Retriever | Prompt | LLM | Output Parser."""
    if structured:
        parser = PydanticOutputParser(pydantic_object=Answer)
        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "You are NovaTech's Knowledge Assistant. Answer the user's question strictly "
                "using the Context below and return valid JSON matching the schema.\n"
                "{format_instructions}\n\nContext:\n{context}",
            ),
            ("human", "{question}"),
        ]).partial(format_instructions=parser.get_format_instructions())

        return (
            RunnableParallel({
                "context": retriever | RunnableLambda(format_docs_with_sources),
                "question": RunnablePassthrough(),
            })
            | prompt
            | llm
            | parser
        )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are NovaTech's Knowledge Assistant. Answer concisely using ONLY the Context below "
            "and mention the source document.\n\nContext:\n{context}",
        ),
        ("human", "{question}"),
    ])
    return (
        RunnableParallel({
            "context": retriever | RunnableLambda(format_docs_with_sources),
            "question": RunnablePassthrough(),
        })
        | prompt
        | llm
        | StrOutputParser()
    )


if __name__ == "__main__":
    llm, embeddings = get_llm_and_embeddings()
    _, chunks, vectorstore = build_knowledge_vectorstore("data", embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    rag_chain = build_lcel_rag_chain(llm, retriever, structured=True)
    result = rag_chain.invoke("How much annual learning stipend do NovaTech engineers receive?")
    print(f"Indexed {len(chunks)} chunks into FAISS.")
    print("Structured LCEL RAG Output:", result.model_dump())

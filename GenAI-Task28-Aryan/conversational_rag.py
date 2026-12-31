"""Conversational Q&A RAG Assistant with Message History & Trimming (Assignment 28).

Implements:
- Part 1: Document ingestion (PyPDFLoader + TextLoader) & RecursiveCharacterTextSplitter
- Part 2: Embeddings (HuggingFace / OpenAI / Ollama) & FAISS vector store retriever
- Part 3: Grounded RAG ChatPromptTemplate with MessagesPlaceholder ("I don't know" fallback)
- Part 4: History-aware RAG chain, per-session message storage, and history trimming
          (by message count OR approximate token length)
- Part 6: Interactive CLI chatbot (Streamlit UI lives in app.py)
"""

import os
from pathlib import Path
from typing import Dict, List, Literal, Tuple

from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    trim_messages,
)
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda, RunnableParallel
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

RAG_SYSTEM_PROMPT = (
    "You are NovaTech's Document Q&A Assistant. Answer the user's question ONLY using "
    "the retrieved document context provided below. Maintain natural conversational flow "
    "for follow-up questions while staying strictly faithful to the context.\n"
    "If the answer is not found in the retrieved context, respond clearly with: "
    "\"I don't know — that information is not covered in the provided documents.\"\n"
    "Never invent facts outside the context, and cite the source filename when answering.\n\n"
    "Retrieved Context:\n{context}"
)

CONTEXTUALIZE_SYSTEM_PROMPT = (
    "Given the conversation history and the latest user message, rewrite the latest "
    "user message into a clear, standalone search query that can be understood without "
    "the chat history (resolve pronouns like 'it', 'that', 'previous point', or 'explain more'). "
    "Do NOT answer the question — return ONLY the standalone search query."
)


def approximate_token_counter(messages: List[BaseMessage]) -> int:
    """Fast, provider-independent token estimator (~4 chars per token + per-message overhead)."""
    total = 0
    for msg in messages:
        content = msg.content if isinstance(msg.content, str) else str(msg.content)
        total += max(1, len(content) // 4) + 4
    return total


def get_llm(provider: str | None = None):
    """Initialize a LangChain chat model (OpenAI, Groq, or local Ollama)."""
    selected = (provider or os.getenv("LLM_PROVIDER", "openai")).strip().lower()

    if selected == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
            temperature=0,
        )
    if selected == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=os.getenv("OLLAMA_MODEL", "llama3"),
            temperature=0,
        )

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=0,
    )


def get_embeddings(backend: str | None = None):
    """Initialize an embedding model (HuggingFace local default, OpenAI, or Ollama)."""
    selected = (backend or os.getenv("EMBEDDING_BACKEND", "huggingface")).strip().lower()

    if selected == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            model=os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")
        )
    if selected == "ollama":
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(
            model=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
        )

    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=os.getenv("HF_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    )


def load_documents(data_dir: str = "data"):
    """Task 1: Load all PDF and TXT documents from data_dir using PyPDFLoader & TextLoader."""
    loaders = [
        DirectoryLoader(
            data_dir,
            glob="**/*.pdf",
            loader_cls=PyPDFLoader,
        ),
        DirectoryLoader(
            data_dir,
            glob="**/*.txt",
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"},
        ),
    ]
    docs = []
    for loader in loaders:
        docs.extend(loader.load())
    return docs


def split_documents(docs, chunk_size: int = 450, chunk_overlap: int = 90):
    """Task 2: Split documents into overlapping chunks using RecursiveCharacterTextSplitter."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(docs)


def format_docs(docs) -> Tuple[str, List[str]]:
    """Format retrieved chunks into a context string along with deduplicated source labels."""
    blocks = []
    sources = []
    for idx, doc in enumerate(docs, start=1):
        src_name = Path(doc.metadata.get("source", "unknown")).name
        page = doc.metadata.get("page")
        label = f"{src_name} (page {page + 1})" if page is not None else src_name
        if label not in sources:
            sources.append(label)
        blocks.append(f"[Excerpt {idx} | Source: {label}]\n{doc.page_content.strip()}")
    return "\n\n---\n\n".join(blocks), sources


def trim_chat_history(
    messages: List[BaseMessage],
    mode: Literal["messages", "tokens"] = "messages",
    max_limit: int = 6,
) -> List[BaseMessage]:
    """Task 8: Trim oldest messages when message count or token budget is exceeded."""
    if not messages:
        return []

    if mode == "messages":
        return trim_messages(
            messages,
            max_tokens=max_limit,
            strategy="last",
            token_counter=len,
            start_on="human",
            include_system=True,
            allow_partial=False,
        )

    return trim_messages(
        messages,
        max_tokens=max_limit,
        strategy="last",
        token_counter=approximate_token_counter,
        start_on="human",
        include_system=True,
        allow_partial=False,
    )


class ConversationalRAGAssistant:
    """End-to-end Q&A RAG Assistant with per-session message history & trimming."""

    def __init__(
        self,
        data_dir: str = "data",
        llm_provider: str | None = None,
        embedding_backend: str | None = None,
        chunk_size: int = 450,
        chunk_overlap: int = 90,
        top_k: int = 4,
        trim_mode: Literal["messages", "tokens"] = "messages",
        trim_limit: int = 6,
    ):
        self.data_dir = data_dir
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        self.trim_mode = trim_mode
        self.trim_limit = trim_limit

        self.llm = get_llm(llm_provider)
        self.embeddings = get_embeddings(embedding_backend)

        self.raw_docs = []
        self.chunks = []
        self.vectorstore = None
        self.retriever = None
        self._sessions: Dict[str, InMemoryChatMessageHistory] = {}

        # Task 5: Prompt with System RAG instructions + MessagesPlaceholder + Human question
        self.rag_prompt = ChatPromptTemplate.from_messages([
            ("system", RAG_SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{question}"),
        ])

        self.contextualize_prompt = ChatPromptTemplate.from_messages([
            ("system", CONTEXTUALIZE_SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{question}"),
        ])

        self.contextualize_chain = self.contextualize_prompt | self.llm | StrOutputParser()
        self.answer_chain = self.rag_prompt | self.llm | StrOutputParser()

    def build_index(self) -> Tuple[int, int]:
        """Tasks 1–4: Load docs, split into chunks, embed, and create FAISS retriever."""
        self.raw_docs = load_documents(self.data_dir)
        self.chunks = split_documents(
            self.raw_docs,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        self.vectorstore = FAISS.from_documents(self.chunks, self.embeddings)
        self.retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": self.top_k},
        )
        return len(self.raw_docs), len(self.chunks)

    def get_session_history(self, session_id: str = "default") -> InMemoryChatMessageHistory:
        """Return or initialize an InMemoryChatMessageHistory for session_id."""
        if session_id not in self._sessions:
            self._sessions[session_id] = InMemoryChatMessageHistory()
        return self._sessions[session_id]

    def reset_session(self, session_id: str = "default") -> None:
        """Clear all stored messages for a session."""
        if session_id in self._sessions:
            self._sessions[session_id].clear()

    def ask(self, question: str, session_id: str = "default") -> dict:
        """Tasks 6–8: Trim history -> contextualize query -> retrieve -> answer -> update history."""
        if self.retriever is None:
            raise RuntimeError("Vector store not initialized. Call .build_index() first.")

        session_history = self.get_session_history(session_id)
        full_messages = list(session_history.messages)
        trimmed_history = trim_chat_history(
            full_messages,
            mode=self.trim_mode,
            max_limit=self.trim_limit,
        )

        # Rewrite follow-up questions into standalone retrieval queries when history exists
        if trimmed_history:
            standalone_query = self.contextualize_chain.invoke({
                "chat_history": trimmed_history,
                "question": question,
            }).strip()
        else:
            standalone_query = question

        # LCEL retrieval + answer generation chain
        retrieved_docs = self.retriever.invoke(standalone_query)
        context_text, sources = format_docs(retrieved_docs)

        rag_step = (
            RunnableParallel({
                "context": RunnableLambda(lambda _: context_text),
                "chat_history": RunnableLambda(lambda _: trimmed_history),
                "question": RunnableLambda(lambda q: q),
            })
            | self.answer_chain
        )
        answer = rag_step.invoke(question)

        # Task 7: Store user and AI messages after each interaction
        session_history.add_user_message(question)
        session_history.add_ai_message(answer)

        return {
            "question": question,
            "standalone_query": standalone_query,
            "answer": answer,
            "sources": sources,
            "history_total_messages": len(session_history.messages),
            "history_used_messages": len(trimmed_history),
            "trimmed_count": max(0, len(full_messages) - len(trimmed_history)),
        }


if __name__ == "__main__":
    print("Initializing Conversational RAG Assistant...")
    assistant = ConversationalRAGAssistant(
        data_dir="data",
        trim_mode="messages",
        trim_limit=6,
    )
    n_docs, n_chunks = assistant.build_index()
    print(f"Ready! Loaded {n_docs} documents -> {n_chunks} chunks in FAISS.")
    print("Type 'reset' to clear chat history or 'quit' to exit.\n")

    while True:
        user_q = input("You: ").strip()
        if user_q.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        if user_q.lower() == "reset":
            assistant.reset_session("cli")
            print("Conversation history cleared.\n")
            continue
        if not user_q:
            continue

        result = assistant.ask(user_q, session_id="cli")
        print(f"\nAssistant: {result['answer']}")
        print(
            f"  [Sources: {', '.join(result['sources']) or 'None'} | "
            f"History used: {result['history_used_messages']} msgs | "
            f"Trimmed: {result['trimmed_count']}]\n"
        )

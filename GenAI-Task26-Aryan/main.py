"""FastAPI Backend Service for Groq Chatbot & RAG (Assignment 26 — Parts 3 & 4).

Run locally:
    uvicorn main:app --reload

Swagger UI docs:
    http://127.0.0.1:8000/docs
"""

from contextlib import asynccontextmanager
import logging
import os
import time
from typing import List

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, status
from groq import GroqError
from pydantic import BaseModel, Field, field_validator

from groq_service import DEFAULT_GROQ_MODEL, GroqRAGPipeline, groq_chat

load_dotenv()

# Task 8: Basic structured logging
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("groq_fastapi")

# Shared RAG pipeline state initialized during FastAPI startup
rag_pipeline: GroqRAGPipeline | None = None
rag_chunk_count: int = 0


# Task 6: Pydantic Request & Response Validation Models
class ChatRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="User question to send to the Groq chatbot or RAG pipeline.",
        examples=["How many days of paid annual leave do NovaTech employees receive?"],
    )
    use_rag: bool = Field(
        default=True,
        description="If true, ground the answer using FAISS document retrieval; if false, call Groq directly.",
    )
    top_k: int = Field(
        default=3,
        ge=1,
        le=8,
        description="Number of document chunks to retrieve when use_rag is true.",
    )

    @field_validator("query")
    @classmethod
    def query_must_not_be_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Query must not be empty or whitespace only.")
        return cleaned


class ChatResponse(BaseModel):
    answer: str
    mode: str
    model: str
    latency_ms: float
    sources: List[str] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str
    service: str
    model: str
    groq_api_key_configured: bool
    rag_ready: bool
    indexed_chunks: int


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize the FAISS RAG vector store on server startup."""
    global rag_pipeline, rag_chunk_count
    enable_rag = os.getenv("ENABLE_RAG_ON_STARTUP", "true").lower() == "true"

    if enable_rag and os.path.isdir("data"):
        try:
            logger.info("Initializing GroqRAGPipeline from 'data/' directory...")
            pipeline = GroqRAGPipeline(data_dir="data")
            rag_chunk_count = pipeline.build_index()
            rag_pipeline = pipeline
            logger.info("RAG pipeline ready with %d indexed chunks.", rag_chunk_count)
        except Exception as exc:
            logger.warning(
                "RAG initialization skipped (direct Groq chat remains available): %s", exc
            )
            rag_pipeline = None
            rag_chunk_count = 0
    else:
        logger.info("Starting in direct Groq chat mode (RAG disabled or 'data/' missing).")

    yield
    logger.info("Shutting down Groq FastAPI service.")


# Task 5: FastAPI Application
app = FastAPI(
    title="Groq API Chatbot & RAG Service",
    description="Low-latency Generative AI backend powered by Groq LLM, FAISS RAG, and FastAPI.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", tags=["General"])
def root():
    """Root landing endpoint pointing developers to health check and Swagger UI."""
    return {
        "message": "Groq Chatbot & RAG FastAPI Service is running.",
        "docs": "/docs",
        "health": "/health",
        "chat": "POST /chat",
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check():
    """Task 5: Health check endpoint returning service, API key, and RAG index status."""
    model_name = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)
    key_present = bool(os.getenv("GROQ_API_KEY", "").strip())
    logger.info("Health check requested | rag_ready=%s | chunks=%d", rag_pipeline is not None, rag_chunk_count)
    return HealthResponse(
        status="ok",
        service="groq-rag-fastapi",
        model=model_name,
        groq_api_key_configured=key_present,
        rag_ready=rag_pipeline is not None,
        indexed_chunks=rag_chunk_count,
    )


@app.post("/chat", response_model=ChatResponse, tags=["Chat"])
def chat_endpoint(payload: ChatRequest):
    """Task 5 & 6: Answer user questions using Groq RAG (default) or direct Groq chat."""
    start_time = time.perf_counter()
    model_name = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)
    logger.info(
        "POST /chat received | use_rag=%s | query='%s'",
        payload.use_rag,
        payload.query[:80],
    )

    try:
        if payload.use_rag and rag_pipeline is not None:
            result = rag_pipeline.answer_question(payload.query, top_k=payload.top_k)
            latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
            logger.info(
                "POST /chat completed | mode=rag | latency_ms=%.2f | sources=%s",
                latency_ms,
                result["sources"],
            )
            return ChatResponse(
                answer=result["answer"],
                mode="rag",
                model=result["model"],
                latency_ms=latency_ms,
                sources=result["sources"],
            )

        answer = groq_chat(payload.query, model=model_name)
        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        mode_used = "direct_chat" if not payload.use_rag else "direct_chat_fallback"
        logger.info(
            "POST /chat completed | mode=%s | latency_ms=%.2f",
            mode_used,
            latency_ms,
        )
        return ChatResponse(
            answer=answer,
            mode=mode_used,
            model=model_name,
            latency_ms=latency_ms,
            sources=[],
        )

    except ValueError as err:
        logger.error("Configuration error in /chat: %s", err)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(err),
        ) from err
    except GroqError as err:
        logger.error("Groq API error in /chat: %s", err)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Groq API call failed: {err}",
        ) from err
    except Exception as err:
        logger.exception("Unexpected error in /chat: %s", err)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error while processing your request.",
        ) from err

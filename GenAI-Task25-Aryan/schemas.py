"""Pydantic output schemas for Assignment 25 (Prompting & LangChain Chains)."""

from pydantic import BaseModel, Field, field_validator


class Answer(BaseModel):
    """Structured chatbot response schema (Task 3)."""

    answer: str = Field(
        ...,
        min_length=1,
        description="Concise, accurate answer to the user's question.",
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Model confidence score between 0.0 (low) and 1.0 (high).",
    )
    source: str = Field(
        ...,
        min_length=1,
        description="Source filename, document title, or 'General LLM Knowledge'.",
    )

    @field_validator("answer", "source")
    @classmethod
    def must_not_be_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be empty or whitespace only.")
        return cleaned

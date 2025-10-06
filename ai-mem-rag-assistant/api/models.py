"""Pydantic models backing the screenplay analysis API."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str


class QueryRequest(BaseModel):
    question: str = Field(..., description="The current user question or task.")
    chat_history: List[ChatMessage] = Field(
        default_factory=list,
        description="Chronological list of prior messages to preserve context.",
    )
    index_name: Optional[str] = Field(
        default=None, description="Override the Pinecone index to query."
    )
    chain_provider: Optional[str] = Field(
        default=None, description="LLM provider for answer generation."
    )
    chain_model: Optional[str] = Field(
        default=None, description="LLM model for answer generation."
    )
    search_provider: Optional[str] = Field(
        default=None, description="LLM provider for question condensation."
    )
    search_model: Optional[str] = Field(
        default=None, description="LLM model for question condensation."
    )


class RetrievedDocument(BaseModel):
    page_content: str
    metadata: Dict[str, Any]


class QueryResponse(BaseModel):
    answer: str
    citations: List[str]
    retrieved_documents: List[RetrievedDocument]
    condensed_question: str


class TextIngestRequest(BaseModel):
    text: str
    index_name: Optional[str] = None
    parsing_mode: Literal["screenplay", "auto"] = "screenplay"


class IngestResponse(BaseModel):
    embedded_documents: int
    index_name: str
    parsing_mode: Literal["screenplay", "auto"]
    detail: Optional[str] = None

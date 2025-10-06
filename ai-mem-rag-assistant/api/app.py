"""FastAPI entrypoint that wraps the screenplay RAG assistant."""

from __future__ import annotations

import os
import tempfile
from typing import List, Optional, Tuple

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from api.models import (
    IngestResponse,
    QueryRequest,
    QueryResponse,
    RetrievedDocument,
    TextIngestRequest,
)
from api.rag_engine import ScreenplayRAGEngine, serialize_document
from tools.doc_loader import load_documents
from tools.voyage_embeddings import vo_embed
from langchain_pinecone import PineconeVectorStore


app = FastAPI(title="Screenplay RAG Assistant", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _default_index_name() -> Optional[str]:
    return (
        os.getenv("DEFAULT_PINECONE_INDEX")
        or os.getenv("PINECONE_INDEX_NAME")
        or os.getenv("PINECONE_INDEX")
    )


def _resolve_index(index_name: Optional[str]) -> str:
    resolved = index_name or _default_index_name()
    if not resolved:
        raise HTTPException(
            status_code=400,
            detail="No Pinecone index provided. Supply index_name or set DEFAULT_PINECONE_INDEX.",
        )
    return resolved


def _resolve_provider(
    provider: Optional[str], model: Optional[str], env_prefix: str
) -> Tuple[str, str]:
    env_provider = os.getenv(f"{env_prefix}_PROVIDER")
    env_model = os.getenv(f"{env_prefix}_MODEL")
    resolved_provider = provider or env_provider
    resolved_model = model or env_model
    if not resolved_provider or not resolved_model:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Missing provider/model for {env_prefix.lower()} LLM. Provide both in request or set {env_prefix}_PROVIDER and {env_prefix}_MODEL."
            ),
        )
    return resolved_provider, resolved_model


async def _save_upload(upload: UploadFile) -> str:
    suffix = os.path.splitext(upload.filename or "uploaded_file")[-1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await upload.read()
        tmp.write(content)
        return tmp.name


def _embed_documents(documents, index_name: str) -> int:
    if not documents:
        return 0
    embeddings = vo_embed()
    PineconeVectorStore.from_documents(
        documents=documents,
        embedding=embeddings,
        index_name=index_name,
    )
    return len(documents)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.post("/ingest/file", response_model=IngestResponse)
async def ingest_file(
    file: UploadFile = File(...),
    index_name: Optional[str] = Form(None),
    parsing_mode: str = Form("screenplay"),
) -> IngestResponse:
    resolved_index = _resolve_index(index_name)
    temp_path = await _save_upload(file)
    try:
        documents = load_documents(
            file_path=temp_path, document_type=parsing_mode or "auto"
        )
    finally:
        os.remove(temp_path)
    if not documents:
        raise HTTPException(status_code=400, detail="Unable to parse uploaded document.")
    count = _embed_documents(documents, resolved_index)
    return IngestResponse(
        embedded_documents=count,
        index_name=resolved_index,
        parsing_mode=parsing_mode or "auto",
        detail=f"Embedded {count} documents",
    )


@app.post("/ingest/text", response_model=IngestResponse)
async def ingest_text(request: TextIngestRequest) -> IngestResponse:
    resolved_index = _resolve_index(request.index_name)
    documents = load_documents(
        text=request.text, document_type=request.parsing_mode or "auto"
    )
    if not documents:
        raise HTTPException(status_code=400, detail="Unable to parse provided text.")
    count = _embed_documents(documents, resolved_index)
    return IngestResponse(
        embedded_documents=count,
        index_name=resolved_index,
        parsing_mode=request.parsing_mode,
        detail=f"Embedded {count} documents",
    )


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest) -> QueryResponse:
    index_name = _resolve_index(request.index_name)
    chain_provider, chain_model = _resolve_provider(
        request.chain_provider, request.chain_model, "CHAIN"
    )
    search_provider, search_model = _resolve_provider(
        request.search_provider, request.search_model, "SEARCH"
    )
    try:
        engine = ScreenplayRAGEngine(
            index_name=index_name,
            chain_provider=chain_provider,
            chain_model=chain_model,
            search_provider=search_provider,
            search_model=search_model,
        )
    except ValueError as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    condensed = engine.condense_question(request.question, request.chat_history)
    documents = engine.retrieve_documents(condensed)
    answer = engine.answer(request.question, request.chat_history, documents)
    citations: List[str] = []
    retrieved_docs: List[RetrievedDocument] = []
    for doc in documents:
        metadata = dict(doc.metadata or {})
        citation = metadata.get("citation_label") or metadata.get("source") or "Unknown"
        citations.append(str(citation))
        retrieved_docs.append(RetrievedDocument(**serialize_document(doc)))
    return QueryResponse(
        answer=answer,
        citations=citations,
        retrieved_documents=retrieved_docs,
        condensed_question=condensed,
    )

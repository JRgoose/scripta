"""Core retrieval and generation utilities for the screenplay analysis API."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, Iterable, List, Optional, Sequence

from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder, PromptTemplate
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.prompts import format_document
from langchain_pinecone import PineconeVectorStore
from langchain.schema import Document

from tools.retriever_tools import retriever_tool_meta
from tools.voyage_embeddings import vo_embed
from utils.llm_manager import LLMManager


DEFAULT_DOCUMENT_PROMPT = PromptTemplate.from_template(template="{page_content}")


@lru_cache(maxsize=16)
def _get_condense_prompt() -> PromptTemplate:
    template = """"Given the following context, conversation, or a follow up question, rephrase the follow up question to be a standalone question that will optimize contextual retrieval.
    Chat History:
    {chat_history}
    Follow Up Input: {question}
    Standalone question:"""
    return PromptTemplate.from_template(template)


@lru_cache(maxsize=16)
def _get_answer_prompt() -> ChatPromptTemplate:
    template = """You are a screenplay analysis and writing partner. Use the retrieved context to deliver evidence-backed insights on story structure, character development, pacing, tone, and craft. Provide practical guidance for annotations, comparisons, and rewrites.

Always attribute statements to their source using the provided citation labels inside square brackets (e.g., [Script | Scene 5 ...] or [Script | Character Density Overview]).

If the context is insufficient, clearly state what additional material would help you respond.

<context>
{context}
</context>
    """
    return ChatPromptTemplate.from_messages(
        [
            ("system", template),
            MessagesPlaceholder(variable_name="chat_history"),
            ("user", "{question}"),
        ]
    )


@lru_cache(maxsize=16)
def _load_vectorstore(index_name: str) -> PineconeVectorStore:
    embeddings = vo_embed()
    return PineconeVectorStore.from_existing_index(embedding=embeddings, index_name=index_name)


def _format_screenplay_context(doc: Document, document_prompt: PromptTemplate) -> str:
    metadata = doc.metadata or {}
    doc_type = metadata.get("document_type", "")
    citation = metadata.get("citation_label", metadata.get("source", "Unknown"))

    if doc_type == "screenplay_scene":
        scene_id = metadata.get("scene_id", "?")
        heading = metadata.get("scene_heading", "Unnamed Scene")
        location = metadata.get("scene_location", "Unknown location")
        time_of_day = metadata.get("scene_time_of_day", "Unspecified time")
        page_range = metadata.get("page_range", "pp. ?")
        characters = metadata.get("characters", "")
        dialogue_density = metadata.get("dialogue_density")

        meta_lines = [
            f"Setting: {location} ({time_of_day})",
            f"Pages: {page_range}",
        ]
        if characters:
            meta_lines.append(f"Key characters: {characters}")
        if dialogue_density not in (None, ""):
            meta_lines.append(f"Dialogue density: {dialogue_density}")

        context_text = format_document(doc, document_prompt)
        meta_block = " | ".join(meta_lines)
        return (
            f"Scene {scene_id}: {heading}\n{meta_block}\n{context_text}\nCitation: {citation}"
        )

    if doc_type.startswith("screenplay_"):
        header = doc_type.replace("screenplay_", "").replace("_", " ").title()
        context_text = format_document(doc, document_prompt)
        return f"{header}\n{context_text}\nCitation: {citation}"

    context_text = format_document(doc, document_prompt)
    source_label = metadata.get("source", "Unknown")
    return f"{context_text}\nSource: {source_label}\nCitation: {citation}"


def _combine_documents(
    docs: Sequence[Document],
    document_prompt: PromptTemplate = DEFAULT_DOCUMENT_PROMPT,
    document_separator: str = "\n\n",
) -> str:
    formatted = []
    for doc in docs:
        if doc.metadata and doc.metadata.get("document_type", "").startswith("screenplay"):
            formatted.append(_format_screenplay_context(doc, document_prompt))
        else:
            formatted.append(
                f"{format_document(doc, document_prompt)}\nSource: {doc.metadata.get('source', 'Unknown')}"
            )
    return document_separator.join(formatted)


def _format_chat_history(chat_history: Iterable[Dict[str, str]]) -> List[BaseMessage]:
    buffer: List[BaseMessage] = []
    for message in chat_history:
        role = message.get("role")
        content = message.get("content", "")
        if not content:
            continue
        if role == "user":
            buffer.append(HumanMessage(content=content))
        elif role == "assistant":
            buffer.append(AIMessage(content=content))
    return buffer


def _normalize_llm_response(response: Any) -> str:
    if response is None:
        return ""
    if isinstance(response, str):
        return response
    if hasattr(response, "content"):
        return response.content or ""
    return str(response)


class ScreenplayRAGEngine:
    """Encapsulates retrieval-augmented answering tuned for screenplay critique."""

    def __init__(
        self,
        index_name: str,
        chain_provider: str,
        chain_model: str,
        search_provider: Optional[str] = None,
        search_model: Optional[str] = None,
    ) -> None:
        if not index_name:
            raise ValueError("index_name is required to initialise the RAG engine")

        self.index_name = index_name
        self.vectorstore = _load_vectorstore(index_name)
        self.retriever = retriever_tool_meta(self.vectorstore)

        self.chain_llm = LLMManager.load_llm(chain_provider, chain_model)
        if self.chain_llm is None:
            raise ValueError("Unable to load chain LLM. Check provider, model, and API key.")

        search_provider = search_provider or chain_provider
        search_model = search_model or chain_model
        self.search_llm = LLMManager.load_llm(search_provider, search_model) or self.chain_llm

        self.condense_prompt = _get_condense_prompt()
        self.answer_prompt = _get_answer_prompt()

    def condense_question(
        self, question: str, chat_history: Iterable[Dict[str, str]]
    ) -> str:
        formatted_history = _format_chat_history(chat_history)
        try:
            prompt_value = self.condense_prompt.format_prompt(
                chat_history=formatted_history, question=question
            )
            response = self.search_llm.invoke(prompt_value.to_messages())
            condensed = _normalize_llm_response(response).strip()
            return condensed or question
        except Exception:
            return question

    def retrieve_documents(self, query: str) -> List[Document]:
        return list(self.retriever(query))

    def build_context(self, documents: Sequence[Document]) -> str:
        return _combine_documents(documents)

    def answer(
        self,
        question: str,
        chat_history: Iterable[Dict[str, str]],
        documents: Sequence[Document],
    ) -> str:
        formatted_history = _format_chat_history(chat_history)
        context = self.build_context(documents)
        prompt_value = self.answer_prompt.format_prompt(
            question=question, chat_history=formatted_history, context=context
        )
        response = self.chain_llm.invoke(prompt_value.to_messages())
        return _normalize_llm_response(response)


def serialize_document(doc: Document) -> Dict[str, Any]:
    metadata: Dict[str, Any] = dict(doc.metadata or {})
    for key, value in list(metadata.items()):
        if isinstance(value, set):
            metadata[key] = sorted(value)
    return {
        "page_content": doc.page_content,
        "metadata": metadata,
    }


__all__ = [
    "ScreenplayRAGEngine",
    "serialize_document",
]

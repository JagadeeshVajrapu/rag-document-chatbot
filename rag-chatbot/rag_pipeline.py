from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate


SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer only from the provided context. "
    "If the answer is not found, say you don't know."
)

UNKNOWN_CONTEXT_MESSAGE = "I don’t have enough information from the provided documents."


class RAGPipeline:
    """End-to-end RAG pipeline: ingest documents -> retrieve -> generate answers."""

    def __init__(self, config, vector_store_manager):
        self.config = config
        self.vector_store = vector_store_manager
        # LLM is created lazily so /upload can work without LLM API keys.
        self.llm = None
        self._prompt = self._build_prompt()

    def _create_llm(self):
        """Create the configured chat model."""
        provider = self.config.llm_provider
        if provider == "openai":
            if not self.config.openai_api_key:
                raise RuntimeError("Missing OPENAI_API_KEY for LLM provider 'openai'.")
            try:
                from langchain_openai import ChatOpenAI
            except ImportError as e:
                # Fallback: if OpenAI chat class can't be imported (runtime env mismatch),
                # try Groq so /chat can keep working.
                if self.config.groq_api_key:
                    from langchain_groq import ChatGroq

                    return ChatGroq(model=self.config.groq_model, temperature=0.0, groq_api_key=self.config.groq_api_key)
                raise RuntimeError(
                    "Missing dependency for OpenAI LLM (`langchain-openai`) and GROQ_API_KEY is not set."
                ) from e

            return ChatOpenAI(model=self.config.openai_model, temperature=0.0, openai_api_key=self.config.openai_api_key)

        if provider == "groq":
            if not self.config.groq_api_key:
                raise RuntimeError("Missing GROQ_API_KEY for LLM provider 'groq'.")
            from langchain_groq import ChatGroq

            return ChatGroq(
                model=self.config.groq_model,
                temperature=0.0,
                groq_api_key=self.config.groq_api_key,
            )

        raise RuntimeError(f"Unsupported LLM_PROVIDER: {provider}")

    def _build_prompt(self) -> ChatPromptTemplate:
        """Build the chat prompt enforcing context-only answers."""
        human_template = (
            "Question: {question}\n\n"
            "Provided context:\n{context}\n\n"
            "Instructions: Answer only using the provided context. "
            "If the answer is not in the context, say you don't know."
        )
        return ChatPromptTemplate.from_messages(
            [
                ("system", SYSTEM_PROMPT),
                ("human", human_template),
            ]
        )

    def _load_documents(self, file_path: Path) -> List[Document]:
        """Load a document file into LangChain Documents."""
        suffix = file_path.suffix.lower()
        if suffix == ".pdf":
            from langchain_community.document_loaders import PyPDFLoader

            return PyPDFLoader(str(file_path)).load()

        if suffix == ".txt":
            from langchain_community.document_loaders import TextLoader

            # Try utf-8 first; fall back to latin-1 for common legacy encodings.
            try:
                return TextLoader(str(file_path), encoding="utf-8").load()
            except UnicodeDecodeError:
                return TextLoader(str(file_path), encoding="latin-1").load()

        raise ValueError(f"Unsupported file type: {suffix}")

    def _split_documents(self, docs: Sequence[Document]) -> List[Document]:
        """Split loaded documents into fixed-size overlapping chunks."""
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
        )
        return splitter.split_documents(list(docs))

    def ingest(self, file_path: Path) -> int:
        """Load, split, and add document chunks to the vector store."""
        loaded = self._load_documents(file_path)
        if not loaded:
            return 0
        chunks = self._split_documents(loaded)
        return self.vector_store.add_documents(chunks)

    def _format_context(self, docs: Sequence[Document]) -> str:
        """Format retrieved chunks for inclusion in the LLM prompt."""
        parts = []
        for i, d in enumerate(docs, start=1):
            snippet = (d.page_content or "").strip()
            if not snippet:
                continue
            parts.append(f"[Chunk {i}]\n{snippet}")
        return "\n\n".join(parts).strip()

    def _is_relevant(self, scores: Sequence[float]) -> bool:
        """Decide whether retrieval found enough signal to answer."""
        if not scores:
            return False

        if self.config.score_higher_is_better:
            best = max(scores)
            return best >= self.config.min_similarity_score

        # Lower scores are "more similar" (distance strategy).
        best = min(scores)
        return best <= self.config.min_similarity_score

    def answer(self, question: str) -> str:
        """
        Retrieve relevant chunks and generate an answer strictly from context.

        Returns the required unknown-context message if retrieval is insufficient.
        """
        q = (question or "").strip()
        if not q:
            raise ValueError("Question cannot be empty.")

        retrieved = self.vector_store.similarity_search_with_scores(q, k=self.config.top_k)
        if not retrieved:
            return UNKNOWN_CONTEXT_MESSAGE

        docs = [doc for doc, _score in retrieved if (doc.page_content or "").strip()]
        scores = [float(score) for _doc, score in retrieved]
        if not docs or not self._is_relevant(scores):
            return UNKNOWN_CONTEXT_MESSAGE

        context = self._format_context(docs)
        if not context:
            return UNKNOWN_CONTEXT_MESSAGE

        messages = self._prompt.format_messages(context=context, question=q)
        if self.llm is None:
            self.llm = self._create_llm()

        try:
            result = self.llm.invoke(messages)
        except Exception as e:
            # Groq sometimes decommissions models. If that happens, retry once
            # using the configured fallback model.
            text = str(e).lower()
            if self.config.llm_provider == "groq" and "model_decommissioned" in text:
                fallback_model = getattr(self.config, "groq_model_fallback", None)
                if fallback_model and fallback_model != self.config.groq_model:
                    from langchain_groq import ChatGroq

                    self.llm = ChatGroq(
                        model=fallback_model,
                        temperature=0.0,
                        groq_api_key=self.config.groq_api_key,
                    )
                    result = self.llm.invoke(messages)
                else:
                    raise
            else:
                raise
        answer_text = getattr(result, "content", None) or str(result)
        answer_text = answer_text.strip()

        # Functional requirement: if the model can't find the answer in context,
        # return the required unknown-context message.
        normalized = answer_text.lower()
        # Match common model variants like: "I don't know", "I don’t know", "I do not know".
        dont_know_match = re.search(r"don['’‘ʼʹ`´]*t\s+know", normalized) is not None
        do_not_know_match = re.search(r"do\s+not\s+know", normalized) is not None
        if dont_know_match or do_not_know_match:
            return UNKNOWN_CONTEXT_MESSAGE
        return answer_text


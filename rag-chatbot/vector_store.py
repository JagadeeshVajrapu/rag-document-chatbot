from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from langchain_core.documents import Document


def _get_distance_strategy(distance_strategy: str):
    """Map env string to LangChain DistanceStrategy enum."""
    # This import path has changed across LangChain versions.
    try:
        from langchain_community.vectorstores.utils import DistanceStrategy
    except Exception:  # pragma: no cover
        from langchain.vectorstores.utils import DistanceStrategy  # type: ignore

    ds = distance_strategy.strip().lower()
    if ds == "cosine":
        return DistanceStrategy.COSINE
    if ds in {"max_inner_product", "ip", "inner_product"}:
        return DistanceStrategy.MAX_INNER_PRODUCT
    # Default fallback for safety.
    if ds in {"l2", "euclidean"}:
        return DistanceStrategy.EUCLIDEAN_DISTANCE
    return DistanceStrategy.COSINE


class VectorStoreManager:
    """
    Manage FAISS persistence and similarity search.

    Responsibilities:
    - create embeddings provider
    - load existing FAISS index (if present)
    - add new documents and save index
    - retrieve top-k relevant chunks
    """

    def __init__(self, config):
        self.config = config
        # Lazily created so FastAPI can start even if a provider dependency
        # isn't available at startup.
        self.embeddings = None
        self.vector_store = None

    def _ensure_embeddings(self):
        """Create embeddings object on-demand."""
        if self.embeddings is None:
            self.embeddings = self._create_embeddings()
        return self.embeddings

    def _create_embeddings(self):
        """Create embeddings object based on configured provider."""
        provider = self.config.embedding_provider
        if provider == "openai":
            if not self.config.openai_api_key:
                raise RuntimeError("Missing OPENAI_API_KEY for embedding provider 'openai'.")

            # LangChain uses env var OPENAI_API_KEY internally, but we also pass it.
            try:
                from langchain_openai import OpenAIEmbeddings
            except ImportError as e:
                # Fallback: if the backend runtime can't import OpenAI embeddings,
                # still allow the app to index using local HuggingFace embeddings.
                try:
                    from langchain_community.embeddings import HuggingFaceEmbeddings

                    return HuggingFaceEmbeddings(model_name=self.config.huggingface_embeddings_model)
                except Exception:
                    raise RuntimeError(
                        "Missing dependency for OpenAI embeddings (`langchain-openai`). "
                        "Also failed to initialize HuggingFace embeddings."
                    ) from e

            return OpenAIEmbeddings(model=self.config.openai_embedding_model, openai_api_key=self.config.openai_api_key)

        if provider == "huggingface":
            from langchain_community.embeddings import HuggingFaceEmbeddings

            return HuggingFaceEmbeddings(model_name=self.config.huggingface_embeddings_model)

        raise RuntimeError(f"Unsupported EMBEDDING_PROVIDER: {provider}")

    def _load_existing_if_available(self) -> None:
        """Load FAISS index from disk if it exists."""
        idx_dir = self.config.faiss_index_dir
        index_faiss = idx_dir / "index.faiss"
        index_pkl = idx_dir / "index.pkl"
        if index_faiss.exists() and index_pkl.exists():
            from langchain_community.vectorstores import FAISS

            allow_dangerous = True
            try:
                # If metadata indicates an embedding mismatch, don't load the index.
                meta_path = self._metadata_path()
                if meta_path.exists():
                    stored = json.loads(meta_path.read_text(encoding="utf-8"))
                    expected = self._expected_metadata()
                    if stored.get("embedding_provider") != expected["embedding_provider"] or stored.get(
                        "embedding_model"
                    ) != expected["embedding_model"]:
                        return

                self.vector_store = FAISS.load_local(
                    str(idx_dir),
                    self._ensure_embeddings(),
                    allow_dangerous_deserialization=allow_dangerous,
                )
            except TypeError:
                # Older/newer versions may not support allow_dangerous_deserialization.
                self.vector_store = FAISS.load_local(str(idx_dir), self._ensure_embeddings())

    def _ensure_loaded(self) -> None:
        """Load existing FAISS index if present (or keep None)."""
        if self.vector_store is not None:
            return
        self._load_existing_if_available()

    def _metadata_path(self) -> Path:
        return self.config.faiss_index_dir / "metadata.json"

    def _expected_metadata(self) -> dict:
        """Metadata used to verify embedding compatibility."""
        if self.config.embedding_provider == "openai":
            model = self.config.openai_embedding_model
        else:
            model = self.config.huggingface_embeddings_model

        return {
            "embedding_provider": self.config.embedding_provider,
            "embedding_model": model,
            "distance_strategy": self.config.distance_strategy,
        }

    def _ensure_vector_store(self, initial_docs: Sequence[Document]) -> None:
        """Create a new FAISS index from documents if none is loaded."""
        if self.vector_store is None:
            # If an index already exists on disk, reuse it.
            self._ensure_loaded()
        if self.vector_store is not None:
            return

        from langchain_community.vectorstores import FAISS

        distance_strategy = _get_distance_strategy(self.config.distance_strategy)
        try:
            self.vector_store = FAISS.from_documents(
                list(initial_docs),
                self._ensure_embeddings(),
                distance_strategy=distance_strategy,
            )
        except TypeError:
            # Some LangChain versions may not support distance_strategy here.
            self.vector_store = FAISS.from_documents(
                list(initial_docs),
                self._ensure_embeddings(),
            )

    def add_documents(self, docs: Sequence[Document]) -> int:
        """Add documents (chunks) to the FAISS index and persist them."""
        from langchain_community.vectorstores import FAISS

        filtered = [d for d in docs if (d.page_content or "").strip()]
        if not filtered:
            return 0

        if not isinstance(self.vector_store, FAISS) and self.vector_store is not None:
            # Defensive: don't break if internal type changes.
            pass

        self._ensure_vector_store(filtered)
        assert self.vector_store is not None
        self.vector_store.add_documents(filtered)
        self.save()
        return len(filtered)

    def save(self) -> None:
        """Save the FAISS index to disk."""
        if self.vector_store is None:
            return
        from langchain_community.vectorstores import FAISS

        assert isinstance(self.vector_store, FAISS)
        self.config.faiss_index_dir.mkdir(parents=True, exist_ok=True)
        self.vector_store.save_local(str(self.config.faiss_index_dir))

        # Persist metadata for embedding compatibility checks.
        meta = self._expected_metadata()
        self._metadata_path().write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def similarity_search_with_scores(
        self, query: str, k: int
    ) -> List[Tuple[Document, float]]:
        """Retrieve top-k chunks with similarity scores."""
        if self.vector_store is None:
            # Try loading persisted index before giving up.
            self._ensure_loaded()
        if self.vector_store is None:
            return []

        # Prefer the scored variant for unknown-query detection.
        try:
            results = self.vector_store.similarity_search_with_score(query, k=k)
        except Exception:
            # Fallback: if score isn't available, approximate with 1.0.
            results_docs = self.vector_store.similarity_search(query, k=k)
            return [(d, 1.0) for d in results_docs]

        # LangChain returns List[Tuple[Document, score]].
        return [(doc, float(score)) for doc, score in results]


from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

# Ensure sibling imports work regardless of the cwd you run uvicorn from.
_BASE_DIR = Path(__file__).resolve().parent
if str(_BASE_DIR) not in sys.path:
    sys.path.insert(0, str(_BASE_DIR))

from utils import (
    allowed_upload_extension,
    ensure_dir,
    load_config,
    load_environment,
    make_unique_upload_path,
    save_upload_file,
)
from rag_pipeline import RAGPipeline
from vector_store import VectorStoreManager

logger = logging.getLogger("rag-chatbot")
logging.basicConfig(level=logging.INFO)

app = FastAPI(title="RAG Chatbot", version="1.0.0")


class UploadResponse(BaseModel):
    status: str = Field(..., examples=["indexed"])
    source_filename: str
    saved_path: str
    chunks_added: int


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1)


class ChatResponse(BaseModel):
    answer: str


class _AppState:
    """Holds runtime objects and initialization errors."""

    def __init__(self):
        self.config = None
        self.vector_store_manager: Optional[VectorStoreManager] = None
        self.rag_pipeline: Optional[RAGPipeline] = None
        self.init_error: Optional[str] = None


state = _AppState()


def _ensure_components() -> None:
    """Initialize config + RAG objects on-demand."""
    if state.config is None:
        # Ensure env is loaded before config construction.
        load_environment()
        state.config = load_config()
        ensure_dir(state.config.upload_dir)
        ensure_dir(state.config.faiss_index_dir)

    if state.vector_store_manager is None:
        state.vector_store_manager = VectorStoreManager(state.config)

    if state.rag_pipeline is None:
        state.rag_pipeline = RAGPipeline(state.config, state.vector_store_manager)

    state.init_error = None


@app.on_event("startup")
def on_startup() -> None:
    """Initialize configuration and RAG components."""
    # Only clear previous failures; actual heavy initialization is done lazily.
    state.init_error = None
    try:
        load_environment()
        # Avoid importing provider-dependent modules during startup.
        state.config = load_config()
        ensure_dir(state.config.upload_dir)
        ensure_dir(state.config.faiss_index_dir)
        logger.info("Config loaded; components will initialize on demand.")
    except Exception as e:  # pragma: no cover
        state.init_error = str(e)
        logger.exception("Failed to initialize application config: %s", e)


@app.get("/")
def health_check():
    """Health check endpoint."""
    return {"status": "ok"}


@app.post("/upload", response_model=UploadResponse)
def upload_document(file: UploadFile = File(...)) -> UploadResponse:
    """
    Upload a PDF/TXT document and index it with embeddings into FAISS.
    """
    if state.init_error is not None:
        raise HTTPException(status_code=500, detail=state.init_error)
    if state.rag_pipeline is None:
        try:
            _ensure_components()
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    filename = (file.filename or "").strip()
    if not filename:
        raise HTTPException(status_code=400, detail="Missing filename in upload.")
    if not allowed_upload_extension(filename):
        raise HTTPException(status_code=400, detail="Invalid file type. Upload only PDF or TXT files.")

    suffix = Path(filename).suffix.lower()
    if suffix not in {".pdf", ".txt"}:
        raise HTTPException(status_code=400, detail="Invalid file extension.")

    max_bytes = state.config.max_upload_mb * 1024 * 1024
    destination_path = make_unique_upload_path(state.config.upload_dir, filename)

    try:
        bytes_written = save_upload_file(file, destination_path, max_bytes=max_bytes)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    if bytes_written <= 0:
        raise HTTPException(status_code=400, detail="Empty upload. No content received.")

    try:
        chunks_added = state.rag_pipeline.ingest(destination_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to ingest document: {e}")

    return UploadResponse(
        status="indexed",
        source_filename=filename,
        saved_path=str(destination_path),
        chunks_added=chunks_added,
    )


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """Answer a question using retrieved context from indexed documents."""
    if state.init_error is not None:
        raise HTTPException(status_code=500, detail=state.init_error)
    if state.rag_pipeline is None:
        try:
            _ensure_components()
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    question = (request.question or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        answer = state.rag_pipeline.answer(question)
    except RuntimeError as e:
        # Common case: missing API key / provider misconfiguration.
        raise HTTPException(status_code=500, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to generate answer: {e}")

    return ChatResponse(answer=answer)


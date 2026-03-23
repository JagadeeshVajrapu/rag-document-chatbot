import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv


def load_environment(env_path: Optional[str] = None) -> None:
    """Load environment variables from a .env file."""
    load_dotenv(dotenv_path=env_path, override=False)


def _parse_bool(value: Optional[str], default: bool = False) -> bool:
    """Parse common boolean strings from environment variables."""
    if value is None:
        return default
    v = value.strip().lower()
    return v in {"1", "true", "t", "yes", "y", "on"}


@dataclass(frozen=True)
class AppConfig:
    """Central configuration loaded from environment variables."""

    llm_provider: str
    embedding_provider: str
    # LLM
    openai_api_key: Optional[str]
    groq_api_key: Optional[str]
    openai_model: str
    groq_model: str
    groq_model_fallback: str
    # Embeddings
    openai_embedding_model: str
    huggingface_embeddings_model: str
    # Retrieval
    faiss_index_dir: Path
    upload_dir: Path
    top_k: int
    min_similarity_score: float
    score_higher_is_better: bool
    distance_strategy: str
    max_upload_mb: int


def load_config() -> AppConfig:
    """Create the runtime config from environment variables."""
    # Defaults are chosen to match the provided .env.example.
    llm_provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()
    embedding_provider = os.getenv("EMBEDDING_PROVIDER", "openai").strip().lower()

    openai_api_key = os.getenv("OPENAI_API_KEY")
    groq_api_key = os.getenv("GROQ_API_KEY")

    openai_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    groq_model = os.getenv("GROQ_MODEL", "llama3-70b-8192")
    # Groq deprecations for Llama 3 8B/70B require hyphenated "llama-3.x" model IDs.
    groq_model_fallback = os.getenv("GROQ_MODEL_FALLBACK", "llama-3.3-70b-versatile")
    openai_embedding_model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    huggingface_embeddings_model = os.getenv(
        "HUGGINGFACE_EMBEDDINGS_MODEL",
        "sentence-transformers/all-MiniLM-L6-v2",
    )

    faiss_index_dir = Path(os.getenv("FAISS_INDEX_DIR", "data/faiss_index"))
    upload_dir = Path(os.getenv("UPLOAD_DIR", "data/uploads"))

    top_k = int(os.getenv("TOP_K", "3"))
    min_similarity_score = float(os.getenv("MIN_SIMILARITY_SCORE", "0.25"))
    score_higher_is_better = _parse_bool(os.getenv("SCORE_HIGHER_IS_BETTER"), default=True)
    distance_strategy = os.getenv("DISTANCE_STRATEGY", "cosine").strip().lower()

    max_upload_mb = int(os.getenv("MAX_UPLOAD_MB", "20"))

    # If the runtime is missing OpenAI LangChain integration, automatically
    # fall back to configured non-OpenAI providers.
    if llm_provider == "openai":
        try:
            import langchain_openai  # noqa: F401
        except ImportError:
            if groq_api_key:
                llm_provider = "groq"

    if embedding_provider == "openai":
        try:
            import langchain_openai  # noqa: F401
        except ImportError:
            # Prefer HuggingFace embeddings as a local fallback.
            embedding_provider = "huggingface"

    return AppConfig(
        llm_provider=llm_provider,
        embedding_provider=embedding_provider,
        openai_api_key=openai_api_key,
        groq_api_key=groq_api_key,
        openai_model=openai_model,
        groq_model=groq_model,
        groq_model_fallback=groq_model_fallback,
        openai_embedding_model=openai_embedding_model,
        huggingface_embeddings_model=huggingface_embeddings_model,
        faiss_index_dir=faiss_index_dir,
        upload_dir=upload_dir,
        top_k=top_k,
        min_similarity_score=min_similarity_score,
        score_higher_is_better=score_higher_is_better,
        distance_strategy=distance_strategy,
        max_upload_mb=max_upload_mb,
    )


def ensure_dir(path: Path) -> None:
    """Ensure a directory exists."""
    path.mkdir(parents=True, exist_ok=True)


def allowed_upload_extension(filename: str) -> bool:
    """Return True for supported document types."""
    suffix = Path(filename).suffix.lower().lstrip(".")
    return suffix in {"pdf", "txt"}


def make_unique_upload_path(upload_dir: Path, original_filename: str) -> Path:
    """Create a unique path for an uploaded file."""
    suffix = Path(original_filename).suffix.lower()
    unique_name = f"upload_{uuid.uuid4().hex}{suffix}"
    return upload_dir / unique_name


def save_upload_file(upload_file, destination_path: Path, max_bytes: int) -> int:
    """
    Save an UploadFile to disk in chunks.

    Returns the number of bytes written.
    """
    destination_path.parent.mkdir(parents=True, exist_ok=True)

    bytes_written = 0
    with destination_path.open("wb") as f:
        while True:
            chunk = upload_file.file.read(1024 * 1024)  # 1MB chunks
            if not chunk:
                break
            bytes_written += len(chunk)
            if bytes_written > max_bytes:
                raise ValueError(f"File exceeds maximum size ({max_bytes} bytes)")
            f.write(chunk)

    return bytes_written


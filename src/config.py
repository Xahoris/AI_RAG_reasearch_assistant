"""Configuration settings and data models for the application."""

from pathlib import Path

from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_CHROMA_DIR = PROJECT_ROOT / "chroma_store"
DEFAULT_COLLECTION_NAME = "research_papers"
DEFAULT_CHUNK_SIZE = 300
DEFAULT_CHUNK_OVERLAP = 50
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_EMBEDDING_BATCH_SIZE = 100
DEFAULT_RETRIEVAL_TOP_K = 5
DEFAULT_NUM_SUB_QUERIES = 3
DEFAULT_PER_QUERY_TOP_K = 5
DEFAULT_RRF_CONSTANT = 60
DEFAULT_LLM_MODEL = "gpt-4o-mini"
DEFAULT_LLM_TEMPERATURE = 0.2


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env file."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: str

    # Ingestion settings
    chunk_size: int = DEFAULT_CHUNK_SIZE
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    embedding_batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE
    chroma_dir: Path = DEFAULT_CHROMA_DIR
    collection_name: str = DEFAULT_COLLECTION_NAME
    data_dir: Path = DEFAULT_DATA_DIR

    # Retrieval & LLM settings
    retrieval_top_k: int = DEFAULT_RETRIEVAL_TOP_K
    num_sub_queries: int = DEFAULT_NUM_SUB_QUERIES
    per_query_top_k: int = DEFAULT_PER_QUERY_TOP_K
    rrf_constant: int = DEFAULT_RRF_CONSTANT
    llm_model: str = DEFAULT_LLM_MODEL
    llm_temperature: float = DEFAULT_LLM_TEMPERATURE


class PageContent(BaseModel):
    """Extracted text content from a single PDF page."""

    text: str
    page_number: int
    source_pdf: str


class TextChunk(BaseModel):
    """A chunk of text ready for embedding."""

    text: str
    chunk_index: int
    page_number: int
    source_pdf: str
    token_count: int

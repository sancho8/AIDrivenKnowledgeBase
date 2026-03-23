"""Application configuration."""

from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # API Configuration
    APP_NAME: str = "AI Knowledge Base Pipeline"
    APP_VERSION: str = "0.1.0"
    API_V1_STR: str = "/api/v1"
    DEBUG: bool = False

    # Server Configuration
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    # Whisper Configuration
    WHISPER_MODEL: str = "base"  # Options: tiny, base, small, medium, large
    WHISPER_DEVICE: str = "cpu"  # Options: cpu, cuda
    WHISPER_LANGUAGE: Optional[str] = None  # Leave None for auto-detection

    # Chunking Configuration
    CHUNK_SIZE: int = 512  # Size of text chunks in characters
    CHUNK_OVERLAP: int = 50  # Overlap between chunks

    # Qdrant Configuration
    QDRANT_HOST: str = "localhost"
    QDRANT_PORT: int = 6333
    QDRANT_DB_PATH: str = "./data/qdrant"  # Local path for embedded Qdrant
    QDRANT_USE_MEMORY: bool = False  # Set to True for in-memory storage (for testing)
    QDRANT_COLLECTION_NAME: str = "knowledge_base"
    QDRANT_VECTOR_SIZE: int = 384  # Vector size from sentence-transformers model
    QDRANT_NOTES_COLLECTION_NAME: str = "knowledge_notes"

    # Embedding Configuration
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"  # Lightweight model from sentence-transformers
    EMBEDDING_BATCH_SIZE: int = 32

    # Notes Agents Configuration
    NOTES_MAX_KEY_IDEAS: int = 10
    NOTES_MAX_CHECKLIST_ITEMS: int = 10
    NOTES_MAX_TAGS: int = 5
    NOTES_RELATED_LIMIT: int = 5
    NOTES_RELATED_MIN_SCORE: float = 0.55  # minimum cosine similarity to qualify as a related note
    NOTES_MAIN_CHUNKS_LIMIT: int = 15

    # Ollama Configuration (used by notes agents)
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_TAGGING_MODEL: str = "llama3.2:3b"

    # File Storage
    UPLOAD_DIR: str = "./data/uploads"
    TRANSCRIPTS_DIR: str = "./data/transcripts"
    TEMP_DIR: str = "./data/temp"
    TASKS_PERSISTENCE_PATH: str = "./data/tasks.json"

    # YouTube Configuration
    YT_DLP_AUDIO_FORMAT: str = "m4a"
    YT_DLP_MAX_FILESIZE: int = 2147483648  # 2GB

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()

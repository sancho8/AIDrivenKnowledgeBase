"""Data models and schemas for the API."""

from pydantic import BaseModel, Field, HttpUrl
from typing import List, Optional, Dict, Any
from datetime import datetime
from enum import Enum


class ChunkStatusEnum(str, Enum):
    """Status of chunk processing."""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETE = "complete"
    FAILED = "failed"


class TranscriptionStatusEnum(str, Enum):
    """Status of transcription task."""
    QUEUED = "queued"
    DOWNLOADING = "downloading"
    TRANSCRIBING = "transcribing"
    CHUNKING = "chunking"
    STORING = "storing"
    COMPLETE = "complete"
    FAILED = "failed"


# Request Models
class YouTubeTranscriptionRequest(BaseModel):
    """Request to transcribe a YouTube video."""
    youtube_url: HttpUrl = Field(..., description="YouTube video URL")
    language: Optional[str] = Field(None, description="Language code (e.g., 'en', 'es')")
    
    class Config:
        json_schema_extra = {
            "example": {
                "youtube_url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                "language": "en"
            }
        }


# Response Models
class TextChunk(BaseModel):
    """A chunk of text with metadata."""
    chunk_id: str = Field(..., description="Unique identifier for the chunk")
    content: str = Field(..., description="The text content of the chunk")
    start_time: Optional[float] = Field(None, description="Start time in seconds (if from video)")
    end_time: Optional[float] = Field(None, description="End time in seconds (if from video)")
    chunk_index: int = Field(..., description="Sequential index of the chunk")
    vector_id: Optional[str] = Field(None, description="Qdrant vector ID")


class TranscriptionResult(BaseModel):
    """Result of transcription and chunking."""
    task_id: str = Field(..., description="Unique identifier for this task")
    status: TranscriptionStatusEnum = Field(..., description="Current status of the task")
    youtube_url: str = Field(..., description="Original YouTube URL")
    video_title: Optional[str] = Field(None, description="Title of the video")
    duration: Optional[int] = Field(None, description="Duration in seconds")
    full_transcript: Optional[str] = Field(None, description="Complete transcribed text")
    chunks: List[TextChunk] = Field(default_factory=list, description="Text chunks")
    chunk_count: int = Field(default=0, description="Total number of chunks")
    collection_name: str = Field(..., description="Qdrant collection name")
    created_at: datetime = Field(default_factory=datetime.utcnow, description="Creation timestamp")
    updated_at: datetime = Field(default_factory=datetime.utcnow, description="Last update timestamp")
    error_message: Optional[str] = Field(None, description="Error message if task failed")


class TranscriptionStatusResponse(BaseModel):
    """Status check response for a transcription task."""
    task_id: str
    status: TranscriptionStatusEnum
    progress: Optional[Dict[str, Any]] = Field(None, description="Progress details")
    result: Optional[TranscriptionResult] = None


class HealthCheck(BaseModel):
    """Health check response."""
    status: str = Field(..., description="Status of the application")
    version: str = Field(..., description="API version")
    qdrant_connection: bool = Field(..., description="Qdrant database connection status")
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class ErrorResponse(BaseModel):
    """Standard error response."""
    error: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Detailed error information")
    task_id: Optional[str] = Field(None, description="Task ID if applicable")


class NoteRecord(BaseModel):
    """Generated note record stored in notes collection."""

    note_id: str
    task_id: str
    title: Optional[str] = None
    summary: str
    key_ideas: List[str] = Field(default_factory=list)
    checklist: List[str] = Field(default_factory=list)
    tags: List[str] = Field(default_factory=list)
    related_note_ids: List[str] = Field(default_factory=list)
    source_chunk_ids: List[str] = Field(default_factory=list)
    content: str
    created_at: datetime


class NoteGenerationResponse(BaseModel):
    """Response for note generation endpoint."""

    task_id: str
    note: NoteRecord
    notes_collection: str


class NotesListResponse(BaseModel):
    """Response for listing stored notes."""

    count: int
    notes: List[NoteRecord] = Field(default_factory=list)


class ChatRequest(BaseModel):
    """Request to ask a question about the knowledge base."""

    query: str = Field(..., description="Question to ask the model based on notes")
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of top relevant notes to include as context",
    )

    class Config:
        json_schema_extra = {
            "example": {
                "query": "What are the key principles of habit formation?",
                "top_k": 5,
            }
        }


class ChatResponse(BaseModel):
    """Response from the chat endpoint."""

    query: str = Field(..., description="The user's question")
    answer: str = Field(..., description="Model's answer based on notes context")
    context_notes: List[NoteRecord] = Field(
        default_factory=list,
        description="Relevant notes used to generate the answer",
    )
    context_count: int = Field(..., description="Number of notes used as context")
    created_at: datetime = Field(default_factory=datetime.utcnow)


class LinkRebuildResponse(BaseModel):
    """Response from the rebuild links endpoint."""

    status: str = Field(..., description="Status of the rebuild operation (e.g., 'completed', 'in-progress')")
    total_notes: int = Field(..., description="Total number of notes processed")
    links_created: int = Field(..., description="Total number of bidirectional links created")
    errors: int = Field(..., description="Number of errors encountered during rebuild")

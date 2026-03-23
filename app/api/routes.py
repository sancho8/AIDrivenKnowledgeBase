"""API endpoints for transcription and retrieval."""

import logging
from typing import Optional
from datetime import datetime

from fastapi import APIRouter, HTTPException, BackgroundTasks, Query
from pydantic import ValidationError

from app.models import (
    YouTubeTranscriptionRequest,
    TranscriptionResult,
    TranscriptionStatusResponse,
    HealthCheck,
    TranscriptionStatusEnum,
    NoteGenerationResponse,
    NotesListResponse,
    ChatRequest,
    ChatResponse,
    LinkRebuildResponse,
)

logger = logging.getLogger(__name__)

# These will be injected by the main app
router = APIRouter(prefix="/api/v1")

# Global references (will be set by main app)
task_manager = None
qdrant_service = None
notes_agent_service = None
chat_service = None
link_manager_service = None


def set_dependencies(tm, qs, nas=None, cs=None, lms=None):
    """Set global dependencies. Called by main app."""
    global task_manager, qdrant_service, notes_agent_service, chat_service, link_manager_service
    task_manager = tm
    qdrant_service = qs
    notes_agent_service = nas
    chat_service = cs
    link_manager_service = lms


@router.get(
    "/health",
    response_model=HealthCheck,
    tags=["Health & Status"],
    summary="Check API Health",
    responses={
        200: {
            "description": "API is healthy",
            "content": {
                "application/json": {
                    "example": {
                        "status": "healthy",
                        "version": "0.1.0",
                        "qdrant_connection": True,
                        "timestamp": "2026-03-20T02:09:00Z",
                    }
                }
            },
        }
    },
)
async def health_check():
    """
    Check the health status of the API and its dependencies.
    
    Returns the operational status of:
    - API service itself
    - Vector database (Qdrant) connectivity
    - Current version information
    """
    try:
        qdrant_healthy = qdrant_service.health_check()

        return HealthCheck(
            status="healthy" if qdrant_healthy else "degraded",
            version="0.1.0",
            qdrant_connection=qdrant_healthy,
            timestamp=datetime.utcnow(),
        )
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return HealthCheck(
            status="unhealthy",
            version="0.1.0",
            qdrant_connection=False,
            timestamp=datetime.utcnow(),
        )


@router.post(
    "/transcribe",
    response_model=dict,
    tags=["Transcription"],
    summary="Start YouTube Video Transcription",
    status_code=202,
)
async def transcribe_video(
    request: YouTubeTranscriptionRequest,
    background_tasks: BackgroundTasks,
):
    """
    Initiate transcription of a YouTube video.
    
    This endpoint:
    1. Creates a new transcription task
    2. Queues it for background processing
    3. Returns a task ID for progress tracking
    
    The transcription process includes:
    - Download video audio from YouTube
    - Transcribe audio to text using Whisper
    - Intelligently chunk the transcript
    - Generate embeddings for each chunk
    - Store chunks in the vector database (Qdrant)
    
    **Note**: This is an asynchronous operation. Use the returned `task_id`
    to check progress via the `/transcribe/{task_id}` endpoint.
    
    **Example**:
    ```
    POST /api/v1/transcribe
    {
        "youtube_url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "language": "en"
    }
    ```
    """
    try:
        # Create task
        task_id = task_manager.create_task(
            youtube_url=str(request.youtube_url),
            language=request.language,
        )

        # Add background task for processing
        background_tasks.add_task(task_manager.process_task, task_id)

        return {
            "task_id": task_id,
            "status": "queued",
            "message": "Transcription task created. Use task_id to check progress.",
        }

    except ValidationError as e:
        logger.error(f"Validation error: {str(e)}")
        raise HTTPException(status_code=400, detail=f"Invalid request: {str(e)}")
    except Exception as e:
        logger.error(f"Failed to create transcription task: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@router.get(
    "/transcribe/{task_id}",
    response_model=TranscriptionStatusResponse,
    tags=["Transcription"],
    summary="Get Transcription Status",
)
async def get_transcription_status(task_id: str):
    """
    Get the current status and progress of a transcription task.
    
    Returns:
    - **task_id**: The unique identifier of the task
    - **status**: Current status (queued, downloading, transcribing, chunking, storing, complete, failed)
    - **progress**: Progress details including stage and percentage completion
    - **result**: The full result (only available when status is 'complete')
    
    Possible status values:
    - `queued`: Task waiting to start
    - `downloading`: Video is being downloaded
    - `transcribing`: Audio is being transcribed
    - `chunking`: Text is being split into chunks
    - `storing`: Chunks are being stored in Qdrant
    - `complete`: Task finished successfully
    - `failed`: Task encountered an error
    """
    try:
        task = task_manager.get_task(task_id)

        if not task:
            raise HTTPException(status_code=404, detail=f"Task not found: {task_id}")

        result = None
        if task["result"]:
            result = task["result"]

        return TranscriptionStatusResponse(
            task_id=task_id,
            status=task["status"],
            progress=task.get("progress"),
            result=result,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get transcription status: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@router.get(
    "/transcribe/{task_id}/result",
    response_model=TranscriptionResult,
    tags=["Transcription"],
    summary="Get Transcription Result",
)
async def get_transcription_result(task_id: str):
    """
    Retrieve the detailed result of a completed transcription task.
    
    Only call this endpoint after the task status is 'complete'.
    
    Returns:
    - **task_id**: Task identifier
    - **status**: Will be 'complete' for successful tasks
    - **youtube_url**: Original YouTube URL processed
    - **video_title**: Title of the video
    - **duration**: Duration of video in seconds
    - **full_transcript**: Complete transcribed text
    - **chunks**: List of text chunks with metadata
    - **chunk_count**: Total number of chunks created
    - **collection_name**: Qdrant collection where chunks are stored
    
    Each chunk includes:
    - `content`: The text of the chunk
    - `start_time`/`end_time`: Timestamps from the video (if available)
    - `vector_id`: ID in the vector database
    """
    try:
        result = task_manager.get_task_result(task_id)

        if not result:
            task = task_manager.get_task(task_id)
            if not task:
                raise HTTPException(status_code=404, detail=f"Task not found: {task_id}")

            if task["status"] != TranscriptionStatusEnum.COMPLETE:
                raise HTTPException(
                    status_code=202,
                    detail=f"Task not completed yet. Status: {task['status']}",
                )
            else:
                raise HTTPException(
                    status_code=404, detail="Result not found for completed task"
                )

        return result

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get transcription result: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@router.get(
    "/search",
    response_model=dict,
    tags=["Search"],
    summary="Semantic Search Knowledge Base",
)
async def search_knowledge_base(
    query: str = Query(..., description="Natural language search query", examples={"default": {"value": "machine learning"}}),
    limit: int = Query(5, ge=1, le=50, description="Maximum number of results to return"),
    score_threshold: float = Query(0.5, ge=0, le=1, description="Minimum similarity score (0-1)"),
):
    """
    Perform semantic search across the knowledge base.
    
    This endpoint uses:
    - **Semantic embeddings** to find conceptually similar chunks
    - **Vector similarity** rather than keyword matching
    - **Cosine distance** for measuring similarity
    
    Parameters:
    - **query**: Your natural language search question or topic
    - **limit**: How many results to return (1-50)
    - **score_threshold**: Minimum similarity score (0.0-1.0)
      - Lower values: More results, potentially less relevant
      - Higher values: Fewer results, but highly relevant
      - Recommended: 0.5-0.7 for most use cases
    
    Returns relevant chunks with:
    - **score**: Similarity score (0-1, higher is better)
    - **content**: The text of the chunk
    - **task_id**: Which video this chunk came from
    - **start_time/end_time**: Video timestamps if available
    
    **Example**: 
    ```
    GET /api/v1/search?query=artificial+intelligence&limit=5&score_threshold=0.6
    ```
    """
    try:
        results = qdrant_service.search(
            query=query,
            limit=limit,
            score_threshold=score_threshold,
        )

        return {
            "query": query,
            "result_count": len(results),
            "results": results,
        }

    except Exception as e:
        logger.error(f"Search failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")


@router.get(
    "/chunks",
    response_model=dict,
    tags=["Collections"],
    summary="Browse Stored Chunks",
)
async def list_chunks(
    task_id: Optional[str] = Query(None, description="Filter chunks by transcription task ID"),
    limit: int = Query(20, ge=1, le=200, description="Maximum number of chunks to return"),
):
    """
    Browse raw text chunks stored in the vector database.

    Use `task_id` to see all chunks from a specific video transcription,
    or omit it to return the most recently stored chunks across all tasks.
    """
    try:
        if task_id:
            chunks = qdrant_service.get_by_task_id(task_id=task_id, limit=limit)
        else:
            chunks = qdrant_service.get_recent_chunks(limit=limit)

        return {
            "task_id": task_id,
            "count": len(chunks),
            "chunks": chunks,
        }
    except Exception as e:
        logger.error(f"Failed to list chunks: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@router.get(
    "/collection/info",
    response_model=dict,
    tags=["Collections"],
    summary="Get Collection Information",
)
async def get_collection_info(
    include_chunks: bool = Query(True, description="Include recent processed chunks in response"),
    chunk_limit: int = Query(20, ge=1, le=200, description="Max chunks returned when include_chunks=true"),
):
    """
    Retrieve metadata about the vector database collection.
    
    Returns statistics including:
    - **name**: Collection name
    - **points_count**: Number of text chunks stored
    - **vectors_count**: Number of vectors (embeddings)
    - **index_size**: Size of the index on disk
    - **config**: Collection configuration details
    
    Useful for:
    - Monitoring collection growth
    - Understanding storage usage
    - Verifying successful imports
    - Quick inspection of recently processed chunks
    """
    try:
        info = qdrant_service.get_collection_info()

        if not info:
            raise HTTPException(status_code=503, detail="Collection information unavailable")

        if include_chunks:
            chunks = qdrant_service.get_recent_chunks(limit=chunk_limit)
            info["chunks_count"] = len(chunks)
            info["chunks"] = chunks

        return info

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get collection info: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@router.get(
    "/tasks",
    response_model=dict,
    tags=["Transcription"],
    summary="List Transcription Tasks",
)
async def list_tasks(
    status: Optional[str] = Query(None, description="Filter by status (e.g., 'complete', 'failed')"),
    limit: int = Query(10, ge=1, le=100, description="Maximum number of tasks to return"),
):
    """
    List recent transcription tasks.
    
    Returns a paginated list of transcription tasks with their current status.
    
    Parameters:
    - **status**: Optional filter by task status
      - `queued`: Waiting to start
      - `downloading`: Downloading video
      - `transcribing`: Transcribing audio
      - `chunking`: Processing chunks
      - `storing`: Storing in database
      - `complete`: Successfully finished
      - `failed`: Task encountered an error
    - **limit**: Maximum tasks to return (1-100)
    
    Response includes:
    - **total**: Total number of tasks in system
    - **returned**: Number of tasks in this response
    - **tasks**: List of task summaries
    
    Tasks are sorted by creation date (newest first).
    """
    try:
        tasks = list(task_manager.tasks.values())

        # Filter by status if provided
        if status:
            tasks = [t for t in tasks if str(t["status"]) == status]

        # Sort by creation time, most recent first
        tasks.sort(key=lambda x: x["created_at"], reverse=True)

        # Limit results
        tasks = tasks[:limit]

        # Format response
        formatted_tasks = []
        for task in tasks:
            formatted_tasks.append(
                {
                    "task_id": task["task_id"],
                    "status": task["status"],
                    "youtube_url": task["youtube_url"],
                    "created_at": task["created_at"],
                    "updated_at": task["updated_at"],
                }
            )

        return {
            "total": len(task_manager.tasks),
            "returned": len(formatted_tasks),
            "tasks": formatted_tasks,
        }

    except Exception as e:
        logger.error(f"Failed to list tasks: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@router.post(
    "/notes/generate/{task_id}",
    response_model=NoteGenerationResponse,
    tags=["Notes Agents"],
    summary="Generate summary note from transcription",
)
async def generate_note_for_task(task_id: str):
    """Run summary + tagging agents and store resulting note in notes collection."""
    try:
        if not notes_agent_service:
            raise HTTPException(status_code=503, detail="Notes agents are not initialized")

        note = notes_agent_service.generate_note_for_task(task_id=task_id)
        return {
            "task_id": task_id,
            "note": note,
            "notes_collection": notes_agent_service.notes_collection_name,
        }
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Failed to generate note: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@router.post(
    "/notes/generate-from-chunks/{task_id}",
    response_model=NoteGenerationResponse,
    tags=["Notes Agents"],
    summary="Generate note from existing knowledge_base chunks",
)
async def generate_note_from_existing_chunks(
    task_id: str,
    title: Optional[str] = Query(None, description="Optional title override for the generated note"),
):
    """Run notes agents using chunks already stored in knowledge_base for a task_id."""
    try:
        if not notes_agent_service:
            raise HTTPException(status_code=503, detail="Notes agents are not initialized")

        note = notes_agent_service.generate_note_from_existing_chunks(task_id=task_id, title=title)
        return {
            "task_id": task_id,
            "note": note,
            "notes_collection": notes_agent_service.notes_collection_name,
        }
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Failed to generate note from chunks: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@router.get(
    "/notes",
    response_model=NotesListResponse,
    tags=["Notes Agents"],
    summary="List generated notes",
)
async def list_generated_notes(
    limit: int = Query(20, ge=1, le=200, description="Maximum notes to return"),
):
    """List note payloads from the notes collection."""
    try:
        if not notes_agent_service:
            raise HTTPException(status_code=503, detail="Notes agents are not initialized")

        notes = notes_agent_service.list_notes(limit=limit)
        return {
            "count": len(notes),
            "notes": notes,
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to list notes: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@router.get(
    "/notes/search",
    response_model=NotesListResponse,
    tags=["Notes Agents"],
    summary="Semantic search over generated notes",
)
async def search_generated_notes(
    query: str = Query(..., description="Search query for generated notes"),
    limit: int = Query(5, ge=1, le=50, description="Maximum notes to return"),
):
    """Semantic search over notes collection (for future chat context retrieval)."""
    try:
        if not notes_agent_service:
            raise HTTPException(status_code=503, detail="Notes agents are not initialized")

        notes = notes_agent_service.search_notes(query=query, limit=limit)
        return {
            "count": len(notes),
            "notes": notes,
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to search notes: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@router.post(
    "/chat",
    response_model=ChatResponse,
    tags=["Chat"],
    summary="Ask a question about your knowledge base notes",
)
async def ask_question(request: ChatRequest):
    """Ask a question and get an answer based on your stored notes using RAG with LLM.

    The system will:
    1. Search your notes for relevant context
    2. Pass the context to a local LLM
    3. Generate an answer grounded in your knowledge base
    """
    try:
        if not chat_service:
            raise HTTPException(status_code=503, detail="Chat service is not initialized")

        result = chat_service.answer_question(query=request.query, top_k=request.top_k)
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to answer question: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@router.post(
    "/notes/rebuild-links",
    response_model=LinkRebuildResponse,
    tags=["Notes Links"],
    summary="Rebuild bidirectional links between all notes",
    status_code=200,
)
async def rebuild_notes_links(background_tasks: BackgroundTasks = None):
    """Scan all notes and rebuild bidirectional semantic links.

    This endpoint triggers the LinkManagerService to:
    1. Retrieve all notes from the knowledge_notes collection
    2. For each note, find semantically related notes using vector similarity
    3. Use LLM to re-rank candidates by topical relevance
    4. Update each note with max 5 bidirectional links
    5. Update backlinks for related notes

    **Note**: This operation can take time depending on the number of notes.
    If `background_tasks` are supported, set `wait_for_completion=false` 
    to trigger async processing; otherwise the request will wait for completion.

    Returns statistics about the rebuild:
    - **status**: Completion status ('completed', 'in-progress')
    - **total_notes**: Number of notes processed
    - **links_created**: Total bidirectional links created
    - **errors**: Number of errors encountered

    **Example**:
    ```
    POST /api/v1/notes/rebuild-links
    ```

    Response:
    ```json
    {
        "status": "completed",
        "total_notes": 25,
        "links_created": 87,
        "errors": 0
    }
    ```
    """
    try:
        if not link_manager_service:
            raise HTTPException(status_code=503, detail="Link manager is not initialized")

        # Perform rebuild synchronously (you can optionally add background_tasks processing)
        result = link_manager_service.rebuild_all_links()

        return LinkRebuildResponse(
            status=result.get("status", "completed"),
            total_notes=result.get("total_notes", 0),
            links_created=result.get("links_created", 0),
            errors=result.get("errors", 0),
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to rebuild links: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

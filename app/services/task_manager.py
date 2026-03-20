"""Task management for async transcription jobs."""

import json
import logging
import os
import uuid
from typing import Dict, Any, Optional
from datetime import datetime

from app.models import TranscriptionStatusEnum, TranscriptionResult, TextChunk
from app.services import (
    YouTubeTranscriptionService,
    TextChunkingService,
    QdrantService,
)

logger = logging.getLogger(__name__)


class TranscriptionTaskManager:
    """Manages transcription tasks and their state."""

    def __init__(
        self,
        youtube_service: YouTubeTranscriptionService,
        chunking_service: TextChunkingService,
        qdrant_service: QdrantService,
        tasks_persistence_path: str = "./data/tasks.json",
    ):
        """Initialize the task manager.

        Args:
            youtube_service: YouTube transcription service
            chunking_service: Text chunking service
            qdrant_service: Qdrant vector database service
            tasks_persistence_path: Path to the JSON file used for task persistence
        """
        self.youtube_service = youtube_service
        self.chunking_service = chunking_service
        self.qdrant_service = qdrant_service
        self.notes_agent_service = None
        self._tasks_path = tasks_persistence_path

        # In-memory task storage, loaded from disk on startup
        self.tasks: Dict[str, Dict[str, Any]] = {}
        self._load_tasks()

    # ------------------------------------------------------------------
    # Persistence helpers
    # ------------------------------------------------------------------

    def _serialize_task(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """Convert an in-memory task dict to a JSON-serializable form.

        The full TranscriptionResult (transcript + chunks) is intentionally
        omitted — chunks already live in Qdrant, so only the key metadata
        fields needed to reconstruct the task UX are kept.
        """
        result: Optional[TranscriptionResult] = task.get("result")
        result_meta: Optional[Dict[str, Any]] = None
        if result is not None:
            result_meta = {
                "video_title": result.video_title,
                "duration": result.duration,
                "chunk_count": result.chunk_count,
                "collection_name": result.collection_name,
            }

        return {
            "task_id": task["task_id"],
            "status": task["status"].value if isinstance(task["status"], TranscriptionStatusEnum) else task["status"],
            "youtube_url": task["youtube_url"],
            "language": task.get("language"),
            "error": task.get("error"),
            "created_at": task["created_at"].isoformat() if isinstance(task["created_at"], datetime) else task["created_at"],
            "updated_at": task["updated_at"].isoformat() if isinstance(task["updated_at"], datetime) else task["updated_at"],
            "progress": task.get("progress", {}),
            "note_id": task.get("note_id"),
            "note_error": task.get("note_error"),
            "result_meta": result_meta,
        }

    def _deserialize_task(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Reconstruct an in-memory task dict from a persisted JSON object."""
        status = TranscriptionStatusEnum(data["status"])

        result_meta = data.get("result_meta")
        result: Optional[TranscriptionResult] = None
        if result_meta and status == TranscriptionStatusEnum.COMPLETE:
            result = TranscriptionResult(
                task_id=data["task_id"],
                status=status,
                youtube_url=data["youtube_url"],
                video_title=result_meta.get("video_title"),
                duration=result_meta.get("duration"),
                chunk_count=result_meta.get("chunk_count", 0),
                collection_name=result_meta.get("collection_name", self.qdrant_service.collection_name),
            )

        task: Dict[str, Any] = {
            "task_id": data["task_id"],
            "status": status,
            "youtube_url": data["youtube_url"],
            "language": data.get("language"),
            "result": result,
            "error": data.get("error"),
            "created_at": datetime.fromisoformat(data["created_at"]) if isinstance(data["created_at"], str) else data["created_at"],
            "updated_at": datetime.fromisoformat(data["updated_at"]) if isinstance(data["updated_at"], str) else data["updated_at"],
            "progress": data.get("progress", {}),
        }
        if data.get("note_id"):
            task["note_id"] = data["note_id"]
        if data.get("note_error"):
            task["note_error"] = data["note_error"]
        return task

    def _load_tasks(self):
        """Load persisted tasks from disk. Silently skips if file is absent or corrupt."""
        if not os.path.exists(self._tasks_path):
            return
        try:
            with open(self._tasks_path, "r", encoding="utf-8") as fh:
                raw: Dict[str, Any] = json.load(fh)
            for task_id, data in raw.items():
                try:
                    self.tasks[task_id] = self._deserialize_task(data)
                except Exception as exc:
                    logger.warning(f"Skipping corrupted task entry '{task_id}': {exc}")
            logger.info(f"Loaded {len(self.tasks)} task(s) from {self._tasks_path}")
        except Exception as exc:
            logger.warning(f"Could not load task persistence file '{self._tasks_path}': {exc}")

    def _save_tasks(self):
        """Persist all current tasks to disk as JSON."""
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self._tasks_path)), exist_ok=True)
            serialized = {tid: self._serialize_task(t) for tid, t in self.tasks.items()}
            # Write atomically via a temp file to avoid partial writes on crash
            tmp_path = self._tasks_path + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as fh:
                json.dump(serialized, fh, indent=2, ensure_ascii=False)
            os.replace(tmp_path, self._tasks_path)
        except Exception as exc:
            logger.error(f"Failed to persist tasks to '{self._tasks_path}': {exc}")

    def set_notes_agent_service(self, notes_agent_service: Any):
        """Attach notes agent orchestrator for post-transcription note generation."""
        self.notes_agent_service = notes_agent_service

    def create_task(self, youtube_url: str, language: Optional[str] = None) -> str:
        """Create a new transcription task.

        Args:
            youtube_url: YouTube video URL
            language: Optional language code

        Returns:
            Task ID
        """
        task_id = str(uuid.uuid4())

        self.tasks[task_id] = {
            "task_id": task_id,
            "status": TranscriptionStatusEnum.QUEUED,
            "youtube_url": str(youtube_url),
            "language": language,
            "result": None,
            "error": None,
            "created_at": datetime.utcnow(),
            "updated_at": datetime.utcnow(),
            "progress": {"stage": "queued", "percentage": 0},
        }

        logger.info(f"Created task: {task_id}")
        self._save_tasks()
        return task_id

    def get_task(self, task_id: str) -> Optional[Dict[str, Any]]:
        """Get task by ID.

        Args:
            task_id: Task ID

        Returns:
            Task data or None if not found
        """
        return self.tasks.get(task_id)

    def update_task_status(
        self, task_id: str, status: TranscriptionStatusEnum, progress: Optional[Dict] = None
    ):
        """Update task status.

        Args:
            task_id: Task ID
            status: New status
            progress: Optional progress information
        """
        if task_id in self.tasks:
            self.tasks[task_id]["status"] = status
            self.tasks[task_id]["updated_at"] = datetime.utcnow()
            if progress:
                self.tasks[task_id]["progress"].update(progress)
            self._save_tasks()

    def set_task_error(self, task_id: str, error: str):
        """Set task error.

        Args:
            task_id: Task ID
            error: Error message
        """
        if task_id in self.tasks:
            self.tasks[task_id]["error"] = error
            self.tasks[task_id]["status"] = TranscriptionStatusEnum.FAILED
            self.tasks[task_id]["updated_at"] = datetime.utcnow()
            self._save_tasks()

    def process_task(self, task_id: str) -> bool:
        """Process a transcription task (synchronous wrapper for async processing).

        Args:
            task_id: Task ID

        Returns:
            True if successful, False otherwise
        """
        try:
            task = self.get_task(task_id)
            if not task:
                logger.error(f"Task not found: {task_id}")
                return False

            youtube_url = task["youtube_url"]

            # Update status: downloading
            self.update_task_status(
                task_id, TranscriptionStatusEnum.DOWNLOADING, {"stage": "downloading", "percentage": 10}
            )

            # Download and transcribe
            logger.info(f"Processing task {task_id}: {youtube_url}")
            result = self.youtube_service.process_youtube_video(youtube_url)

            # Update status: transcribing (completed)
            self.update_task_status(
                task_id,
                TranscriptionStatusEnum.TRANSCRIBING,
                {"stage": "transcribed", "percentage": 50},
            )

            # Get segments for more granular chunking
            segments = result.get("segments", [])
            if segments:
                chunks = self.chunking_service.chunk_transcript_with_timestamps(segments)
            else:
                # Fallback to text-based chunking
                transcript_text = result.get("transcript", "")
                chunks = self.chunking_service.chunk_text(transcript_text)

            # Update status: chunking
            self.update_task_status(
                task_id, TranscriptionStatusEnum.CHUNKING, {"stage": "chunking", "percentage": 70}
            )

            # Store chunks in Qdrant
            vector_ids = self.qdrant_service.store_chunks(chunks, task_id)

            # Update status: storing
            self.update_task_status(
                task_id, TranscriptionStatusEnum.STORING, {"stage": "storing", "percentage": 90}
            )

            # Create TextChunk objects with vector IDs
            text_chunks = []
            for i, (chunk, vector_id) in enumerate(zip(chunks, vector_ids)):
                text_chunks.append(
                    TextChunk(
                        chunk_id=chunk.get("chunk_id", f"chunk_{i}"),
                        content=chunk["content"],
                        start_time=chunk.get("start_time"),
                        end_time=chunk.get("end_time"),
                        chunk_index=i,
                        vector_id=vector_id,
                    )
                )

            # Create result object
            video_info = result.get("video_info", {})
            transcription_result = TranscriptionResult(
                task_id=task_id,
                status=TranscriptionStatusEnum.COMPLETE,
                youtube_url=youtube_url,
                video_title=video_info.get("title"),
                duration=video_info.get("duration"),
                full_transcript=result.get("transcript", ""),
                chunks=text_chunks,
                chunk_count=len(text_chunks),
                collection_name=self.qdrant_service.collection_name,
            )

            # Store result
            self.tasks[task_id]["result"] = transcription_result

            # Auto-run notes generation if orchestrator is available (idempotent on reruns)
            if self.notes_agent_service is not None:
                self.update_task_status(
                    task_id,
                    TranscriptionStatusEnum.STORING,
                    {"stage": "generating_notes", "percentage": 95},
                )
                try:
                    generated_note = self.notes_agent_service.generate_note_for_task(task_id)
                    self.tasks[task_id]["note_id"] = generated_note.note_id
                except Exception as note_error:
                    logger.error(f"Notes generation failed for task {task_id}: {str(note_error)}")
                    self.tasks[task_id]["note_error"] = str(note_error)
                # Persist note_id / note_error immediately
                self._save_tasks()

            self.update_task_status(
                task_id,
                TranscriptionStatusEnum.COMPLETE,
                {"stage": "complete", "percentage": 100},
            )

            logger.info(f"Task completed successfully: {task_id}")
            return True

        except Exception as e:
            logger.error(f"Task processing failed: {str(e)}")
            self.set_task_error(task_id, str(e))
            return False

    def get_task_result(self, task_id: str) -> Optional[TranscriptionResult]:
        """Get result of a completed task.

        Args:
            task_id: Task ID

        Returns:
            TranscriptionResult or None if not found or not complete
        """
        task = self.get_task(task_id)
        if task:
            return task.get("result")
        return None

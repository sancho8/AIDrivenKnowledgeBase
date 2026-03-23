"""Main FastAPI application."""

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware

from app.config.settings import settings
from app.config.openapi import configure_openapi
from app.api import router, set_dependencies
from app.services import (
    YouTubeTranscriptionService,
    TextChunkingService,
    QdrantService,
    NotesAgentOrchestrator,
    ChatService,
)
from app.services.link_manager_service import LinkManagerService
from app.services.task_manager import TranscriptionTaskManager

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Global service instances
youtube_service: YouTubeTranscriptionService = None
chunking_service: TextChunkingService = None
qdrant_service: QdrantService = None
task_manager: TranscriptionTaskManager = None
notes_agent_service: NotesAgentOrchestrator = None
link_manager_service: LinkManagerService = None
chat_service: ChatService = None


def _run_notes_audit(tm: TranscriptionTaskManager) -> None:
    """Log completed tasks that are missing generated notes.

    Runs once at startup after all services are ready so operators can
    see at a glance which videos still need notes processing.
    """
    from app.models import TranscriptionStatusEnum  # local import to avoid cycles

    missing = [
        task
        for task in tm.tasks.values()
        if task.get("status") == TranscriptionStatusEnum.COMPLETE
        and not task.get("note_id")
    ]

    if not missing:
        logger.info("[NotesAudit] All completed tasks have generated notes.")
        return

    logger.warning(
        f"[NotesAudit] {len(missing)} completed task(s) are missing notes:"
    )
    for task in missing:
        result = task.get("result")
        video_title = result.video_title if result else None
        title_display = f'"{video_title}"' if video_title else "(title unknown)"
        logger.warning(
            f"[NotesAudit]   task_id={task['task_id']}  video={title_display}"
            f"  url={task.get('youtube_url', '')}"
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    global youtube_service, chunking_service, qdrant_service, task_manager, notes_agent_service, link_manager_service, chat_service

    # Startup
    logger.info("Starting AI Knowledge Base Pipeline")

    try:
        # Initialize services
        logger.info("Initializing YouTube Transcription Service...")
        youtube_service = YouTubeTranscriptionService(
            whisper_model=settings.WHISPER_MODEL,
            whisper_device=settings.WHISPER_DEVICE,
            language=settings.WHISPER_LANGUAGE,
            temp_dir=settings.TEMP_DIR,
            transcripts_dir=settings.TRANSCRIPTS_DIR,
        )

        logger.info("Initializing Text Chunking Service...")
        chunking_service = TextChunkingService(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
        )

        logger.info("Initializing Qdrant Service...")
        qdrant_service = QdrantService(
            host=settings.QDRANT_HOST,
            port=settings.QDRANT_PORT,
            db_path=settings.QDRANT_DB_PATH,
            use_memory=settings.QDRANT_USE_MEMORY,
            collection_name=settings.QDRANT_COLLECTION_NAME,
            embedding_model=settings.EMBEDDING_MODEL,
            vector_size=settings.QDRANT_VECTOR_SIZE,
        )

        logger.info("Initializing Task Manager...")
        task_manager = TranscriptionTaskManager(
            youtube_service=youtube_service,
            chunking_service=chunking_service,
            qdrant_service=qdrant_service,
            tasks_persistence_path=settings.TASKS_PERSISTENCE_PATH,
        )

        logger.info("Initializing Link Manager Service...")
        link_manager_service = LinkManagerService(
            qdrant_service=qdrant_service,
            notes_collection_name=settings.QDRANT_NOTES_COLLECTION_NAME,
        )

        logger.info("Initializing Notes Agent Orchestrator...")
        notes_agent_service = NotesAgentOrchestrator(
            task_manager=task_manager,
            qdrant_service=qdrant_service,
            notes_collection_name=settings.QDRANT_NOTES_COLLECTION_NAME,
            link_manager_service=link_manager_service,
        )
        task_manager.set_notes_agent_service(notes_agent_service)

        logger.info("Initializing Chat Service...")
        chat_service = ChatService(notes_orchestrator=notes_agent_service)

        # Set API dependencies
        set_dependencies(task_manager, qdrant_service, notes_agent_service, chat_service, link_manager_service)

        logger.info("All services initialized successfully")
        logger.info(f"Server starting at {settings.HOST}:{settings.PORT}")

        # Run notes audit: log any completed tasks that are missing generated notes
        asyncio.get_event_loop().call_soon(_run_notes_audit, task_manager)

    except Exception as e:
        logger.error(f"Failed to initialize services: {str(e)}")
        raise

    yield

    # Shutdown
    logger.info("Shutting down AI Knowledge Base Pipeline")
    try:
        if youtube_service:
            youtube_service.cleanup_temp_files()
        logger.info("Cleanup completed")
    except Exception as e:
        logger.error(f"Error during shutdown: {str(e)}")


# Create FastAPI app
app = FastAPI(
    title=settings.APP_NAME,
    description="YouTube transcription and RAG-ready vector storage API",
    version=settings.APP_VERSION,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    swagger_ui_parameters={
        "deepLinking": True,
        "presets": ["remix.presets.apis", "remix.presets.codes"],
        "layout": "BaseLayout",
    },
)

# CORS must be added before any other middleware or route registration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
)


@app.middleware("http")
async def add_cors_headers(request: Request, call_next):
    """Add CORS + Private Network Access headers to every response."""
    request_origin = request.headers.get("origin", "*")
    allowed_origin = request_origin if request_origin else "*"

    if request.method == "OPTIONS":
        response = Response(status_code=200)
        response.headers["Access-Control-Allow-Origin"] = allowed_origin
        response.headers["Vary"] = "Origin"
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, DELETE, OPTIONS, PATCH"
        requested_headers = request.headers.get("access-control-request-headers", "*")
        response.headers["Access-Control-Allow-Headers"] = requested_headers
        response.headers["Access-Control-Max-Age"] = "86400"
        # Chrome Private Network Access (PNA) support for loopback targets.
        response.headers["Access-Control-Allow-Private-Network"] = "true"

        return response

    response = await call_next(request)
    response.headers["Access-Control-Allow-Origin"] = allowed_origin
    response.headers["Vary"] = "Origin"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, DELETE, OPTIONS, PATCH"
    response.headers["Access-Control-Allow-Headers"] = "*"
    response.headers["Access-Control-Expose-Headers"] = "*"
    response.headers["Access-Control-Allow-Private-Network"] = "true"
    return response

# Set custom OpenAPI schema
configure_openapi(app, settings.APP_VERSION)

# Include routes
app.include_router(router)


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "docs": "/docs",
        "openapi": "/openapi.json",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
    )

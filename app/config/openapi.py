"""OpenAPI/Swagger configuration utilities."""

from fastapi import FastAPI
from fastapi.openapi.utils import get_openapi


def configure_openapi(app: FastAPI, version: str) -> None:
    """Attach a custom OpenAPI schema generator to a FastAPI app."""

    def custom_openapi():
        if app.openapi_schema:
            return app.openapi_schema

        openapi_schema = get_openapi(
            title="AI Knowledge Base Pipeline API",
            version=version,
            description="""
            ## Overview

            A REST API for building AI-driven knowledge bases from YouTube videos.
            It transcribes videos, processes semantic chunks, stores them in Qdrant,
            and exposes semantic search endpoints for RAG workflows.

            ## Workflow

            ```
            YouTube URL → Download → Transcribe → Chunk → Embed → Store in Qdrant → Searchable
            ```
            """,
            routes=app.routes,
            tags=[
                {
                    "name": "Health & Status",
                    "description": "System health checks and service status",
                },
                {
                    "name": "Transcription",
                    "description": "YouTube transcription task lifecycle",
                },
                {
                    "name": "Search",
                    "description": "Semantic search over stored chunks",
                },
                {
                    "name": "Collections",
                    "description": "Vector collection information",
                },
                {
                    "name": "Notes Agents",
                    "description": "LangChain-orchestrated summary and tagging agents",
                },
            ],
        )

        openapi_schema["servers"] = [
            {"url": "http://localhost:8000", "description": "Local Development"}
        ]

        app.openapi_schema = openapi_schema
        return app.openapi_schema

    app.openapi = custom_openapi

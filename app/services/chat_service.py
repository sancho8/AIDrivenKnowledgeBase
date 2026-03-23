"""Chat service for Q&A over notes using RAG pattern with local LLM."""

import logging
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from app.config.settings import settings
from app.models import NoteRecord
from app.services.notes_agent_service import NotesAgentOrchestrator

logger = logging.getLogger(__name__)


class ChatService:
    """Handles user queries by retrieving relevant notes and using LLM for context-aware answers."""

    def __init__(self, notes_orchestrator: NotesAgentOrchestrator):
        """Initialize chat service with notes orchestrator and LLM."""
        self.notes_orchestrator = notes_orchestrator
        self.llm = ChatOllama(
            model=settings.OLLAMA_TAGGING_MODEL,
            base_url=settings.OLLAMA_BASE_URL,
            temperature=0.3,  # slightly higher than 0 for more natural responses
        )
        logger.info(
            f"Chat service initialized: Ollama {settings.OLLAMA_TAGGING_MODEL} @ {settings.OLLAMA_BASE_URL}"
        )

    def answer_question(self, query: str, top_k: int = 5) -> Dict[str, Any]:
        """Answer a user query using RAG over notes.

        Args:
            query: The user's question
            top_k: Number of top relevant notes to retrieve as context

        Returns:
            Dict with query, answer, context_notes, and context_count
        """
        logger.info(f"[chat_service.answer] query={query!r} top_k={top_k}")

        # Retrieve relevant notes
        relevant_notes = self.notes_orchestrator.search_notes(query=query, limit=top_k)
        logger.info(
            f"[chat_service.answer] retrieved {len(relevant_notes)} relevant notes"
        )

        if not relevant_notes:
            return {
                "query": query,
                "answer": "I don't have any notes in the knowledge base to answer this question. Please add some transcriptions first.",
                "context_notes": [],
                "context_count": 0,
            }

        # Format notes as context for the LLM
        context_text = self._format_context(relevant_notes)

        # Generate answer using LLM with notes as context
        answer = self._generate_answer(query=query, context=context_text)
        logger.info(
            f"[chat_service.answer] generated answer (len={len(answer)})"
        )

        # Convert raw note payloads to NoteRecord objects
        context_note_records = [
            NoteRecord(**note) for note in relevant_notes
        ]

        return {
            "query": query,
            "answer": answer,
            "context_notes": context_note_records,
            "context_count": len(context_note_records),
        }

    def _format_context(self, notes: List[Dict[str, Any]]) -> str:
        """Format retrieved notes as a context block for the LLM."""
        context_lines: List[str] = []
        for note in notes:
            title = note.get("title", "Untitled")
            video_name = note.get("title", "Untitled")
            summary = note.get("summary", "")
            tags = note.get("tags", [])
            tag_str = ", ".join(tags) if tags else "untagged"
            note_id = note.get("note_id", "unknown")
            task_id = note.get("task_id", "unknown")
            score = float(note.get("score", 0.0))

            context_lines.append("Source:")
            context_lines.append(f"- note_title: {title}")
            context_lines.append(f"- video_name: {video_name}")
            context_lines.append(f"- task_id: {task_id}")
            context_lines.append(f"- note_id: {note_id}")
            context_lines.append(f"- relevance_score: {score:.4f}")
            context_lines.append(f"Tags: {tag_str}")
            context_lines.append(f"Summary: {summary}")
            context_lines.append("")

        return "\n".join(context_lines)

    def _generate_answer(self, query: str, context: str) -> str:
        """Use LLM to generate an answer based on context."""
        system_prompt = (
            "You are a helpful assistant answering questions based on cached study notes. "
            "Provide concise, accurate answers grounded in the provided notes. "
            "If the notes don't contain enough information, acknowledge the limitation. "
            "Cite sources using source metadata, never numeric labels like Note 1/2. "
            "For each key claim, cite in this format: "
            "[source: <note_title> | video: <video_name> | task_id: <task_id> | note_id: <note_id>]."
        )

        user_prompt = (
            f"Question: {query}\n\n"
            f"Relevant notes from the knowledge base:\n\n"
            f"{context}\n\n"
            "Please answer based only on these sources. "
            "If information is missing, say so clearly. "
            "Do not use Note 1/2 numbering in citations."
        )

        try:
            response = self.llm.invoke(
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=user_prompt),
                ]
            )
            answer = response.content if isinstance(response.content, str) else str(response.content)
            return answer.strip()
        except Exception as exc:
            logger.error(f"[chat_service.generate_answer] LLM error: {exc}")
            raise RuntimeError(f"Failed to generate answer: {str(exc)}") from exc

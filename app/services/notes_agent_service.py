"""LangChain-orchestrated notes generation and tagging over Qdrant data."""

import logging
import re
import uuid
from collections import Counter
from datetime import datetime
from typing import Any, Dict, List, Optional

from langchain_core.runnables import RunnableLambda
from qdrant_client.http import models

from app.config.settings import settings
from app.models import NoteRecord
from app.services.qdrant_service import QdrantService
from app.services.task_manager import TranscriptionTaskManager

logger = logging.getLogger(__name__)


class NotesAgentOrchestrator:
    """Multi-agent orchestration (main ideas -> summary -> tagging) for notes."""

    def __init__(
        self,
        task_manager: TranscriptionTaskManager,
        qdrant_service: QdrantService,
        notes_collection_name: str,
    ):
        self.task_manager = task_manager
        self.qdrant_service = qdrant_service
        self.notes_collection_name = notes_collection_name

        self._ensure_notes_collection_exists()

        self.pipeline = (
            RunnableLambda(self._main_ideas_filter_agent)
            | RunnableLambda(self._summary_agent)
            | RunnableLambda(self._tagging_agent)
            | RunnableLambda(self._store_note_agent)
        )

    def _ensure_notes_collection_exists(self):
        """Create notes collection if it does not already exist."""
        collections = self.qdrant_service.client.get_collections()
        existing = {collection.name for collection in collections.collections}

        if self.notes_collection_name in existing:
            return

        self.qdrant_service.client.create_collection(
            collection_name=self.notes_collection_name,
            vectors_config=models.VectorParams(
                size=self.qdrant_service.vector_size,
                distance=models.Distance.COSINE,
            ),
        )
        logger.info(f"Created notes collection: {self.notes_collection_name}")

    def generate_note_for_task(self, task_id: str) -> NoteRecord:
        """Generate and store a note for a completed transcription task."""
        existing_note = self._get_existing_note_by_task_id(task_id)
        if existing_note:
            logger.info(f"Note already exists for task {task_id}. Returning existing note.")
            return NoteRecord(**existing_note)

        task_result = self.task_manager.get_task_result(task_id)
        if not task_result:
            raise ValueError("Task result not found. Ensure transcription is complete first.")

        chunks = [
            {
                "chunk_id": chunk.chunk_id,
                "content": chunk.content,
                "start_time": chunk.start_time,
                "end_time": chunk.end_time,
                "chunk_index": chunk.chunk_index,
            }
            for chunk in task_result.chunks
        ]

        payload = {
            "task_id": task_id,
            "title": task_result.video_title or "Untitled source",
            "transcript": task_result.full_transcript or "",
            "chunks": chunks,
        }

        note_payload = self.pipeline.invoke(payload)
        return NoteRecord(**note_payload)

    def generate_note_from_existing_chunks(self, task_id: str, title: Optional[str] = None) -> NoteRecord:
        """Generate and store a note from chunks already stored in knowledge_base."""
        existing_note = self._get_existing_note_by_task_id(task_id)
        if existing_note:
            logger.info(f"Note already exists for task {task_id}. Returning existing note.")
            return NoteRecord(**existing_note)

        chunks = self.qdrant_service.get_by_task_id(task_id=task_id, limit=500)
        if not chunks:
            raise ValueError("No chunks found in knowledge_base for this task_id.")

        transcript = " ".join(chunk.get("content", "") for chunk in chunks).strip()
        payload = {
            "task_id": task_id,
            "title": title or f"Imported notes for {task_id}",
            "transcript": transcript,
            "chunks": chunks,
        }

        note_payload = self.pipeline.invoke(payload)
        return NoteRecord(**note_payload)

    def _get_existing_note_by_task_id(self, task_id: str) -> Optional[Dict[str, Any]]:
        """Return existing note payload for a task if already processed."""
        try:
            points, _ = self.qdrant_service.client.scroll(
                collection_name=self.notes_collection_name,
                limit=1,
                with_payload=True,
                scroll_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="task_id",
                            match=models.MatchValue(value=task_id),
                        )
                    ]
                ),
            )

            if not points:
                return None

            payload = points[0].payload or None
            return payload
        except Exception as e:
            logger.error(f"Failed checking existing note by task_id: {str(e)}")
            return None

    def list_notes(self, limit: int = 20) -> List[Dict[str, Any]]:
        """List note payloads from notes collection."""
        points, _ = self.qdrant_service.client.scroll(
            collection_name=self.notes_collection_name,
            limit=limit,
            with_payload=True,
        )

        notes = [point.payload for point in points if point.payload]
        notes.sort(key=lambda item: item.get("created_at", ""), reverse=True)
        return notes

    def search_notes(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        """Search notes collection semantically for future chat usage."""
        query_embedding = self.qdrant_service.encode_text([query])[0]
        response = self.qdrant_service.client.query_points(
            collection_name=self.notes_collection_name,
            query=query_embedding,
            limit=limit,
            with_payload=True,
        )

        return [
            {
                "score": match.score,
                **(match.payload or {}),
            }
            for match in response.points
        ]

    def _summary_agent(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Agent 1: summarize transcript into note form."""
        transcript = context.get("transcript") or ""
        chunks = context.get("main_chunks") or context.get("chunks", [])

        source_text = transcript.strip()
        if not source_text:
            source_text = " ".join(chunk.get("content", "") for chunk in chunks)

        sentences = [
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+", source_text)
            if sentence and sentence.strip()
        ]

        summary = " ".join(sentences[:2]).strip()
        if not summary:
            summary = source_text[:400].strip()

        key_ideas = self._extract_key_ideas(sentences)
        checklist = self._build_checklist(sentences, key_ideas)

        source_chunk_ids = [chunk.get("chunk_id") for chunk in chunks if chunk.get("chunk_id")]

        note_content = self._format_note_content(
            title=context.get("title", "Untitled source"),
            summary=summary,
            key_ideas=key_ideas,
            checklist=checklist,
        )

        context["note"] = {
            "note_id": str(uuid.uuid4()),
            "task_id": context["task_id"],
            "title": context.get("title"),
            "summary": summary,
            "key_ideas": key_ideas,
            "checklist": checklist,
            "tags": [],
            "related_note_ids": [],
            "source_chunk_ids": source_chunk_ids,
            "content": note_content,
            "created_at": datetime.utcnow().isoformat(),
        }
        return context

    def _main_ideas_filter_agent(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Intermediate agent: keep only chunks that likely contain core ideas."""
        chunks = context.get("chunks", [])
        if not chunks:
            context["main_chunks"] = []
            return context

        title = context.get("title", "")
        scored_chunks = []
        for chunk in chunks:
            content = (chunk.get("content") or "").strip()
            if not content:
                continue

            score = self._score_chunk_main_idea(content=content, title=title)
            scored_chunks.append((score, chunk))

        if not scored_chunks:
            context["main_chunks"] = []
            return context

        top_n = max(1, settings.NOTES_MAIN_CHUNKS_LIMIT)
        selected = [item[1] for item in sorted(scored_chunks, key=lambda x: x[0], reverse=True)[:top_n]]

        # Preserve original narrative order in final note construction
        selected.sort(key=lambda chunk: chunk.get("chunk_index", 0))
        context["main_chunks"] = selected
        return context

    def _tagging_agent(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Agent 2: assign tags and link to related existing notes."""
        note = context["note"]
        tag_candidates = self._infer_tags(note["content"])
        note["tags"] = tag_candidates[: settings.NOTES_MAX_TAGS]

        related = self.search_notes(query=note["summary"], limit=settings.NOTES_RELATED_LIMIT + 1)
        note_id = note["note_id"]
        note["related_note_ids"] = [
            item.get("note_id")
            for item in related
            if item.get("note_id") and item.get("note_id") != note_id
        ][: settings.NOTES_RELATED_LIMIT]

        context["note"] = note
        return context

    def _store_note_agent(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Persist note in dedicated notes collection in Qdrant."""
        note = context["note"]
        note_embedding = self.qdrant_service.encode_text([note["content"]])[0]

        self.qdrant_service.client.upsert(
            collection_name=self.notes_collection_name,
            points=[
                models.PointStruct(
                    id=note["note_id"],
                    vector=note_embedding,
                    payload=note,
                )
            ],
        )

        return note

    def _extract_key_ideas(self, sentences: List[str]) -> List[str]:
        if not sentences:
            return []

        ideas = []
        for sentence in sentences:
            if len(sentence.split()) < 6:
                continue
            ideas.append(sentence)
            if len(ideas) >= settings.NOTES_MAX_KEY_IDEAS:
                break
        return ideas

    def _build_checklist(self, sentences: List[str], key_ideas: List[str]) -> List[str]:
        action_patterns = re.compile(r"\b(should|must|need to|focus on|start|avoid|improve|build|review|practice)\b", re.IGNORECASE)
        checklist: List[str] = []

        for sentence in sentences:
            if action_patterns.search(sentence):
                checklist.append(sentence)
            if len(checklist) >= settings.NOTES_MAX_CHECKLIST_ITEMS:
                break

        if checklist:
            return checklist[: settings.NOTES_MAX_CHECKLIST_ITEMS]

        fallback = [f"Review: {idea}" for idea in key_ideas[: settings.NOTES_MAX_CHECKLIST_ITEMS]]
        return fallback

    def _infer_tags(self, text: str) -> List[str]:
        token_pattern = re.compile(r"[a-zA-Z]{4,}")
        stopwords = {
            "this", "that", "with", "from", "your", "have", "will", "into", "about", "their",
            "there", "which", "these", "those", "they", "them", "what", "when", "where", "while",
        }
        tokens = [token.lower() for token in token_pattern.findall(text)]
        tokens = [token for token in tokens if token not in stopwords]

        tag_rules = {
            "ai": ["ai", "model", "llm", "machine", "learning"],
            "productivity": ["focus", "productivity", "habit", "routine", "time"],
            "leadership": ["leader", "leadership", "influence", "team", "vision"],
            "communication": ["communicate", "communication", "listen", "conversation", "message"],
            "finance": ["money", "saving", "finance", "budget", "invest"],
            "self-development": ["growth", "discipline", "mindset", "improve", "practice"],
            "software": ["code", "software", "api", "system", "architecture"],
        }

        detected_tags: List[str] = []
        token_set = set(tokens)
        for tag, keywords in tag_rules.items():
            if any(keyword in token_set for keyword in keywords):
                detected_tags.append(tag)

        if not detected_tags:
            freq = Counter(tokens)
            detected_tags = [word for word, _ in freq.most_common(settings.NOTES_MAX_TAGS)]

        return detected_tags

    def _score_chunk_main_idea(self, content: str, title: str) -> float:
        """Heuristic score for main-idea relevance."""
        words = re.findall(r"[a-zA-Z]{3,}", content.lower())
        if not words:
            return 0.0

        stopwords = {
            "this", "that", "with", "from", "your", "have", "will", "into", "about", "their",
            "there", "which", "these", "those", "they", "them", "what", "when", "where", "while",
        }
        informative_words = [word for word in words if word not in stopwords]
        density_score = min(len(informative_words) / 80.0, 1.0)

        cue_patterns = re.compile(
            r"\b(key|important|main|core|first|second|third|principle|idea|summary|remember|focus)\b",
            re.IGNORECASE,
        )
        cue_score = 0.3 if cue_patterns.search(content) else 0.0

        title_tokens = {token.lower() for token in re.findall(r"[a-zA-Z]{3,}", title)}
        overlap = len(title_tokens.intersection(set(informative_words)))
        title_overlap_score = min(overlap * 0.15, 0.6)

        length_score = min(len(content) / 500.0, 0.8)

        return density_score + cue_score + title_overlap_score + length_score

    @staticmethod
    def _format_note_content(title: str, summary: str, key_ideas: List[str], checklist: List[str]) -> str:
        key_ideas_md = "\n".join(f"- {item}" for item in key_ideas)
        checklist_md = "\n".join(f"- [ ] {item}" for item in checklist)

        return (
            f"# {title}\n\n"
            f"## Summary\n{summary}\n\n"
            f"## Key Ideas\n{key_ideas_md}\n\n"
            f"## Checklist\n{checklist_md}\n"
        )

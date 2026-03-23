"""LangChain-orchestrated notes generation and tagging over Qdrant data."""

import json
import logging
import re
import uuid
from collections import Counter
from datetime import datetime
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableLambda
from langchain_ollama import ChatOllama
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

        self._notes_llm = ChatOllama(
            model=settings.OLLAMA_TAGGING_MODEL,
            base_url=settings.OLLAMA_BASE_URL,
            temperature=0,
        )
        logger.info(
            f"Notes agents LLM: Ollama {settings.OLLAMA_TAGGING_MODEL} @ {settings.OLLAMA_BASE_URL}"
        )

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

    def _log_context_from_payload(self, payload: Dict[str, Any]) -> tuple[str, str]:
        """Extract task_id and video title for structured agent logs."""
        task_id = str(payload.get("task_id") or "unknown")
        video = str(payload.get("title") or "Untitled source")
        return task_id, video

    def _log_context_from_note(self, note: Dict[str, Any]) -> tuple[str, str]:
        """Extract task_id and video title from note payload for structured logs."""
        task_id = str(note.get("task_id") or "unknown")
        video = str(note.get("title") or "Untitled source")
        return task_id, video

    def _summary_agent(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Agent 1: build note structure from selected chunks using llama."""
        task_id, video = self._log_context_from_payload(context)
        logger.info(f"[notes_agent.summary] start task_id={task_id} video={video}")

        transcript = context.get("transcript") or ""
        chunks = context.get("main_chunks") or context.get("chunks", [])

        summary_payload = self._llm_build_note_summary(
            title=context.get("title", "Untitled source"),
            transcript=transcript,
            chunks=chunks,
        )
        summary = summary_payload["summary"]
        key_ideas = summary_payload["key_ideas"]
        checklist = summary_payload["checklist"]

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

        logger.info(
            f"[notes_agent.summary] complete task_id={task_id} video={video} "
            f"summary_len={len(summary)} key_ideas={len(key_ideas)} checklist={len(checklist)}"
        )
        return context

    def _main_ideas_filter_agent(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Intermediate agent: keep only chunks that likely contain core ideas."""
        task_id, video = self._log_context_from_payload(context)
        input_chunks = len(context.get("chunks", []))
        logger.info(
            f"[notes_agent.main_ideas] start task_id={task_id} video={video} input_chunks={input_chunks}"
        )

        chunks = context.get("chunks", [])
        if not chunks:
            context["main_chunks"] = []
            logger.info(
                f"[notes_agent.main_ideas] complete task_id={task_id} video={video} selected_chunks=0"
            )
            return context

        context["main_chunks"] = self._llm_select_main_chunks(
            title=context.get("title", ""),
            chunks=chunks,
        )
        logger.info(
            f"[notes_agent.main_ideas] complete task_id={task_id} video={video} "
            f"selected_chunks={len(context['main_chunks'])}"
        )
        return context

    def _tagging_agent(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Agent 2: assign tags via LLM and link to related existing notes."""
        note = context["note"]
        task_id, video = self._log_context_from_note(note)
        logger.info(f"[notes_agent.tagging] start task_id={task_id} video={video}")

        note["tags"] = self._llm_infer_tags(
            title=note.get("title") or "",
            summary=note.get("summary") or "",
            key_ideas=note.get("key_ideas") or [],
        )

        related = self.search_notes(query=note["summary"], limit=settings.NOTES_RELATED_LIMIT + 1)
        note_id = note["note_id"]
        note["related_note_ids"] = [
            item["note_id"]
            for item in related
            if item.get("note_id")
            and item["note_id"] != note_id
            and item.get("score", 0.0) >= settings.NOTES_RELATED_MIN_SCORE
        ][: settings.NOTES_RELATED_LIMIT]

        context["note"] = note
        logger.info(
            f"[notes_agent.tagging] complete task_id={task_id} video={video} "
            f"tags={len(note['tags'])} related_notes={len(note['related_note_ids'])}"
        )
        return context

    def _llm_select_main_chunks(self, title: str, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Use llama to select the chunks most relevant for note generation."""
        heuristic_shortlist = self._heuristic_select_main_chunks(
            title=title,
            chunks=chunks,
            limit=max(settings.NOTES_MAIN_CHUNKS_LIMIT * 3, 12),
        )
        if not heuristic_shortlist:
            return []

        candidate_lines = []
        for chunk in heuristic_shortlist:
            chunk_id = chunk.get("chunk_id") or f"chunk_{chunk.get('chunk_index', 0)}"
            content = (chunk.get("content") or "").strip().replace("\n", " ")
            preview = content[:320]
            candidate_lines.append(
                f"- chunk_id={chunk_id}; chunk_index={chunk.get('chunk_index', 0)}; content={preview}"
            )

        max_chunks = max(1, settings.NOTES_MAIN_CHUNKS_LIMIT)
        user_prompt = (
            f"Video title: {title}\n\n"
            f"Select up to {max_chunks} chunks that contain the most important ideas for study notes. "
            f"Prefer chunks that contain principles, explanations, key takeaways, or actionable advice.\n\n"
            f"Candidate chunks:\n" + "\n".join(candidate_lines) + "\n\n"
            "Return ONLY valid JSON in this shape: "
            '{"selected_chunk_ids": ["chunk_1", "chunk_2"]}'
        )

        try:
            result = self._invoke_llm_json(
                system_prompt="You select the most relevant transcript chunks for note generation. Output JSON only.",
                user_prompt=user_prompt,
            )
            selected_ids = result.get("selected_chunk_ids", [])
            if not isinstance(selected_ids, list):
                raise ValueError("selected_chunk_ids must be a list")

            selected_id_set = {str(chunk_id).strip() for chunk_id in selected_ids if str(chunk_id).strip()}
            selected = [
                chunk for chunk in heuristic_shortlist if (chunk.get("chunk_id") or "") in selected_id_set
            ]
            if not selected:
                raise ValueError("LLM returned no valid chunk ids")

            selected.sort(key=lambda chunk: chunk.get("chunk_index", 0))
            return selected[:max_chunks]
        except Exception as exc:
            logger.warning(f"LLM main-idea selection failed, falling back to heuristics: {exc}")
            return self._heuristic_select_main_chunks(title=title, chunks=chunks, limit=max_chunks)

    def _llm_build_note_summary(
        self,
        title: str,
        transcript: str,
        chunks: List[Dict[str, Any]],
    ) -> Dict[str, List[str] | str]:
        """Use llama to build summary, key ideas, and checklist."""
        chunk_text = "\n\n".join(
            f"[{chunk.get('chunk_id')}] {(chunk.get('content') or '').strip()}" for chunk in chunks[: settings.NOTES_MAIN_CHUNKS_LIMIT]
        ).strip()
        source_text = chunk_text or transcript.strip()
        if not source_text:
            return {
                "summary": "",
                "key_ideas": [],
                "checklist": [],
            }

        user_prompt = (
            f"Video title: {title}\n\n"
            "Source material for note creation:\n"
            f"{source_text[:8000]}\n\n"
            f"Create structured study notes from the source. "
            f"Return ONLY valid JSON with these fields: "
            '{"summary": "...", "key_ideas": ["..."], "checklist": ["..."]}. '
            f"Rules: summary must be 2-4 sentences; key_ideas must contain at most {settings.NOTES_MAX_KEY_IDEAS} concise bullets; "
            f"checklist must contain at most {settings.NOTES_MAX_CHECKLIST_ITEMS} actionable items."
        )

        try:
            result = self._invoke_llm_json(
                system_prompt="You turn transcript excerpts into concise study notes. Output JSON only.",
                user_prompt=user_prompt,
            )
            summary = str(result.get("summary", "")).strip()
            key_ideas = self._clean_string_list(
                result.get("key_ideas"),
                settings.NOTES_MAX_KEY_IDEAS,
                lowercase=False,
            )
            checklist = self._clean_string_list(
                result.get("checklist"),
                settings.NOTES_MAX_CHECKLIST_ITEMS,
                lowercase=False,
            )
            if not summary:
                raise ValueError("summary is empty")
            return {
                "summary": summary,
                "key_ideas": key_ideas,
                "checklist": checklist,
            }
        except Exception as exc:
            logger.warning(f"LLM summary generation failed, falling back to heuristics: {exc}")
            return self._heuristic_build_note_summary(transcript=transcript, chunks=chunks)

    def _llm_infer_tags(self, title: str, summary: str, key_ideas: List[str]) -> List[str]:
        """Ask the local Ollama LLM to generate tags. Falls back to heuristics on failure."""
        max_tags = settings.NOTES_MAX_TAGS
        ideas_text = "\n".join(f"- {idea}" for idea in key_ideas[:5])
        user_prompt = (
            f"Title: {title}\n\n"
            f"Summary: {summary}\n\n"
            f"Key ideas:\n{ideas_text}\n\n"
            f"Generate exactly {max_tags} concise, lowercase tags (single words or hyphenated) "
            f"that best describe the topics covered. "
            f"Return ONLY a JSON array of strings with no extra text. "
            f'Example: ["productivity", "mindset", "time-management"]'
        )
        try:
            tags = self._invoke_llm_json(
                system_prompt="You are a content tagging assistant. Follow the output format exactly.",
                user_prompt=user_prompt,
            )
            if not isinstance(tags, list):
                raise ValueError("LLM did not return a list")
            cleaned = self._clean_string_list(tags, max_tags, lowercase=True)
            logger.info(f"LLM tags: {cleaned}")
            return cleaned[:max_tags]
        except Exception as exc:
            logger.warning(f"LLM tagging failed, falling back to heuristics: {exc}")
            return self._infer_tags(
                f"{title} {summary} {' '.join(key_ideas)}"
            )[:max_tags]

    def _invoke_llm_json(self, system_prompt: str, user_prompt: str) -> Any:
        """Invoke llama and parse the first JSON value from the response."""
        response = self._notes_llm.invoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]
        )
        raw = response.content if isinstance(response.content, str) else str(response.content)
        return self._parse_first_json_value(raw)

    def _parse_first_json_value(self, raw: str) -> Any:
        """Extract the first JSON object/array from a model response."""
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
            cleaned = re.sub(r"\s*```$", "", cleaned)

        decoder = json.JSONDecoder()
        candidate_positions = [index for index, char in enumerate(cleaned) if char in "[{"]
        for start_index in candidate_positions:
            try:
                value, _ = decoder.raw_decode(cleaned[start_index:])
                return value
            except json.JSONDecodeError:
                continue

        raise ValueError(f"No JSON value found in LLM response: {raw!r}")

    def _clean_string_list(self, values: Any, limit: int, lowercase: bool = False) -> List[str]:
        """Normalize list-like model output to unique, non-empty strings."""
        if not isinstance(values, list):
            return []

        cleaned: List[str] = []
        seen = set()
        for value in values:
            item = str(value).strip()
            if not item:
                continue
            if lowercase:
                item = item.lower()
            normalized = item if re.fullmatch(r"[a-z0-9- ]+", item) else item.strip()
            key = normalized.lower()
            if key in seen:
                continue
            seen.add(key)
            cleaned.append(normalized)
            if len(cleaned) >= limit:
                break
        return cleaned

    def _heuristic_select_main_chunks(
        self,
        title: str,
        chunks: List[Dict[str, Any]],
        limit: int,
    ) -> List[Dict[str, Any]]:
        """Heuristic fallback for chunk selection when llama is unavailable."""
        scored_chunks = []
        for chunk in chunks:
            content = (chunk.get("content") or "").strip()
            if not content:
                continue
            score = self._score_chunk_main_idea(content=content, title=title)
            scored_chunks.append((score, chunk))

        if not scored_chunks:
            return []

        selected = [item[1] for item in sorted(scored_chunks, key=lambda item: item[0], reverse=True)[:limit]]
        selected.sort(key=lambda chunk: chunk.get("chunk_index", 0))
        return selected

    def _heuristic_build_note_summary(
        self,
        transcript: str,
        chunks: List[Dict[str, Any]],
    ) -> Dict[str, List[str] | str]:
        """Heuristic fallback for note generation when llama is unavailable."""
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
        return {
            "summary": summary,
            "key_ideas": key_ideas,
            "checklist": checklist,
        }

    def _store_note_agent(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Persist note in dedicated notes collection in Qdrant."""
        note = context["note"]
        task_id, video = self._log_context_from_note(note)
        logger.info(
            f"[notes_agent.store] start task_id={task_id} video={video} note_id={note.get('note_id', '')}"
        )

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

        # Patch existing related notes so they also reference this new note (bidirectional links)
        self._add_backlinks(
            new_note_id=note["note_id"],
            related_note_ids=note.get("related_note_ids", []),
        )

        logger.info(
            f"[notes_agent.store] complete task_id={task_id} video={video} note_id={note.get('note_id', '')}"
        )

        return note

    def _add_backlinks(self, new_note_id: str, related_note_ids: List[str]) -> None:
        """Patch each related note so it also references the newly stored note (bidirectional links)."""
        if not related_note_ids:
            return
        for target_id in related_note_ids:
            try:
                points, _ = self.qdrant_service.client.scroll(
                    collection_name=self.notes_collection_name,
                    limit=1,
                    with_payload=True,
                    scroll_filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="note_id",
                                match=models.MatchValue(value=target_id),
                            )
                        ]
                    ),
                )
                if not points:
                    continue
                existing = points[0].payload or {}
                existing_related: List[str] = existing.get("related_note_ids") or []
                if new_note_id in existing_related:
                    continue  # already linked — nothing to do
                updated_related = (existing_related + [new_note_id])[: settings.NOTES_RELATED_LIMIT]
                self.qdrant_service.client.set_payload(
                    collection_name=self.notes_collection_name,
                    payload={"related_note_ids": updated_related},
                    points=[target_id],
                )
                logger.info(
                    f"[notes_agent.store] back-linked note_id={target_id} -> new_note_id={new_note_id}"
                )
            except Exception as exc:
                logger.warning(f"[notes_agent.store] failed to back-link note_id={target_id}: {exc}")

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

    def _infer_tags(self, text: str) -> List[str]:  # kept as fallback when Ollama is unavailable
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

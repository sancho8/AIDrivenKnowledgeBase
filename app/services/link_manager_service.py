"""Service for managing bidirectional links between notes based on semantic similarity."""

import json
import logging
import math
import re
from typing import Any, Dict, List, Set

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from qdrant_client.http import models

from app.config.settings import settings
from app.services.qdrant_service import QdrantService

logger = logging.getLogger(__name__)


MIN_SEMANTIC_SCORE = 0.35
MIN_OVERLAP_SCORE = 0.12


class LinkManagerService:
    """Manages semantic linking between notes in Qdrant knowledge_notes collection."""

    def __init__(self, qdrant_service: QdrantService, notes_collection_name: str):
        """Initialize link manager.

        Args:
            qdrant_service: QdrantService instance for vector operations
            notes_collection_name: Name of the notes collection (typically 'knowledge_notes')
        """
        self.qdrant_service = qdrant_service
        self.notes_collection_name = notes_collection_name
        self._links_llm = ChatOllama(
            model=settings.OLLAMA_TAGGING_MODEL,
            base_url=settings.OLLAMA_BASE_URL,
            temperature=0,
        )

    def rebuild_all_links(self) -> Dict[str, Any]:
        """Scan all notes and rebuild bidirectional links based on semantic similarity.

        Returns:
            Dictionary with statistics about link rebuilding
        """
        logger.info("[link_manager] start rebuilding all note links")

        # Get all notes
        all_notes, _ = self.qdrant_service.client.scroll(
            collection_name=self.notes_collection_name,
            limit=1000,
            with_payload=True,
        )

        if not all_notes:
            logger.info("[link_manager] no notes found to link")
            return {
                "status": "completed",
                "total_notes": 0,
                "links_created": 0,
                "errors": 0,
            }

        notes_by_id = {str(point.id): point.payload or {} for point in all_notes}
        total_notes = len(notes_by_id)
        links_created = 0
        errors = 0
        computed_links: Dict[str, List[str]] = {note_id: [] for note_id in notes_by_id}

        # First compute candidate links for every note.
        for note_id, note_payload in notes_by_id.items():
            try:
                computed_links[note_id] = self._find_related_notes(
                    note_id=note_id,
                    note_payload=note_payload,
                    all_notes_by_id=notes_by_id,
                )

            except Exception as exc:
                logger.error(f"[link_manager] failed to update links for note_id={note_id}: {exc}")
                errors += 1

        # Then enforce bidirectional links while keeping each note within the target size.
        for note_id, related_ids in list(computed_links.items()):
            for related_id in related_ids:
                if related_id not in computed_links:
                    continue
                reverse_ids = computed_links[related_id]
                if note_id in reverse_ids:
                    continue
                reverse_ids.append(note_id)
                computed_links[related_id] = self._dedupe_and_limit(reverse_ids)

        for note_id, note_payload in notes_by_id.items():
            related_ids = self._dedupe_and_limit(computed_links.get(note_id, []))
            if related_ids == note_payload.get("related_note_ids", []):
                continue

            self.qdrant_service.client.set_payload(
                collection_name=self.notes_collection_name,
                payload={"related_note_ids": related_ids},
                points=[note_id],
            )
            logger.info(
                f"[link_manager] updated note_id={note_id} "
                f"with {len(related_ids)} related notes"
            )
            links_created += len(related_ids)

        logger.info(
            f"[link_manager] completed: total_notes={total_notes} "
            f"links_created={links_created} errors={errors}"
        )

        return {
            "status": "completed",
            "total_notes": total_notes,
            "links_created": links_created,
            "errors": errors,
        }

    def find_and_link_note(self, note_id: str) -> Dict[str, Any]:
        """Find related notes for a specific note and update its links.

        Args:
            note_id: UUID of the note to link

        Returns:
            Dictionary with link results
        """
        logger.info(f"[link_manager] start finding links for note_id={note_id}")

        # Get the target note
        points, _ = self.qdrant_service.client.scroll(
            collection_name=self.notes_collection_name,
            limit=1,
            with_payload=True,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="note_id",
                        match=models.MatchValue(value=note_id),
                    )
                ]
            ),
        )

        if not points:
            logger.error(f"[link_manager] note_id={note_id} not found")
            return {
                "status": "error",
                "message": "Note not found",
            }

        target_note = points[0].payload or {}

        # Get all other notes
        all_notes, _ = self.qdrant_service.client.scroll(
            collection_name=self.notes_collection_name,
            limit=1000,
            with_payload=True,
        )

        if not all_notes:
            logger.warning(f"[link_manager] no other notes found for linking")
            return {
                "status": "completed",
                "note_id": note_id,
                "links_found": 0,
            }

        notes_by_id = {str(point.id): point.payload or {} for point in all_notes}

        # Find related notes
        try:
            related_ids = self._find_related_notes(
                note_id=note_id,
                note_payload=target_note,
                all_notes_by_id=notes_by_id,
            )

            related_ids = self._dedupe_and_limit(related_ids)

            # Update the note
            self.qdrant_service.client.set_payload(
                collection_name=self.notes_collection_name,
                payload={"related_note_ids": related_ids},
                points=[note_id],
            )

            # Update related notes with backlinks
            for related_id in related_ids:
                if related_id in notes_by_id:
                    related_note = notes_by_id[related_id]
                    existing_related = related_note.get("related_note_ids") or []

                    if note_id not in existing_related:
                        updated_related = self._dedupe_and_limit(existing_related + [note_id])
                        self.qdrant_service.client.set_payload(
                            collection_name=self.notes_collection_name,
                            payload={"related_note_ids": updated_related},
                            points=[related_id],
                        )
                        logger.info(
                            f"[link_manager] back-linked note_id={related_id} -> note_id={note_id}"
                        )

            logger.info(
                f"[link_manager] completed: note_id={note_id} links_found={len(related_ids)}"
            )

            return {
                "status": "completed",
                "note_id": note_id,
                "links_found": len(related_ids),
                "related_note_ids": related_ids,
            }

        except Exception as exc:
            logger.error(f"[link_manager] failed to find links for note_id={note_id}: {exc}")
            return {
                "status": "error",
                "note_id": note_id,
                "message": str(exc),
            }

    def _find_related_notes(
        self,
        note_id: str,
        note_payload: Dict[str, Any],
        all_notes_by_id: Dict[str, Dict[str, Any]],
    ) -> List[str]:
        """Find semantically similar notes using existing semantic search.

        Args:
            note_id: ID of the note to find related notes for
            note_payload: Payload of the note
            all_notes_by_id: Dictionary of all notes indexed by ID

        Returns:
            List of related note IDs (max: NOTES_RELATED_LIMIT)
        """
        # Use a richer query so short summaries do not weaken similarity search.
        query_text = self._build_query_text(note_payload)

        if not query_text:
            return []

        # Encode the query
        query_embedding = self.qdrant_service.encode_text([query_text])[0]

        # Search for similar notes in the collection
        desired_links = self._target_link_count(total_notes=len(all_notes_by_id))
        candidate_limit = max(desired_links * 6, 18)
        response = self.qdrant_service.client.query_points(
            collection_name=self.notes_collection_name,
            query=query_embedding,
            limit=candidate_limit,
            with_payload=True,
        )

        semantic_scores = {
            str(match.id): float(match.score)
            for match in response.points
            if str(match.id) != note_id
        }

        # Build candidate pool from semantic search plus lexical/topic heuristics.
        source_terms = self._extract_match_terms(note_payload)
        source_title_terms = self._extract_match_terms({"title": note_payload.get("title")})
        source_key_idea_terms = self._extract_match_terms(
            {"key_ideas": note_payload.get("key_ideas") or [], "checklist": note_payload.get("checklist") or []}
        )
        source_tags = self._normalize_string_list(note_payload.get("tags") or [])
        candidates: List[Dict[str, Any]] = []
        for match_id, payload in all_notes_by_id.items():
            if match_id == note_id:
                continue

            candidate_terms = self._extract_match_terms(payload)
            candidate_title_terms = self._extract_match_terms({"title": payload.get("title")})
            candidate_key_idea_terms = self._extract_match_terms(
                {"key_ideas": payload.get("key_ideas") or [], "checklist": payload.get("checklist") or []}
            )
            candidate_tags = self._normalize_string_list(payload.get("tags") or [])

            overlap_score = self._token_overlap_score(
                source_terms=source_terms,
                candidate_terms=candidate_terms,
            )
            title_overlap_score = self._token_overlap_score(
                source_terms=source_title_terms,
                candidate_terms=candidate_title_terms,
            )
            key_idea_overlap_score = self._token_overlap_score(
                source_terms=source_key_idea_terms,
                candidate_terms=candidate_key_idea_terms,
            )
            tag_overlap_score = self._list_overlap_score(source_tags, candidate_tags)
            phrase_overlap_score = self._phrase_overlap_score(note_payload, payload)
            semantic_score = semantic_scores.get(match_id, 0.0)
            heuristic_score = self._combine_heuristic_scores(
                overlap_score=overlap_score,
                title_overlap_score=title_overlap_score,
                key_idea_overlap_score=key_idea_overlap_score,
                tag_overlap_score=tag_overlap_score,
                phrase_overlap_score=phrase_overlap_score,
            )
            blended_score = self._combine_candidate_scores(
                semantic_score=semantic_score,
                heuristic_score=heuristic_score,
            )

            if (
                semantic_score < MIN_SEMANTIC_SCORE
                and heuristic_score < MIN_OVERLAP_SCORE
            ):
                continue

            candidates.append(
                {
                    "note_id": match_id,
                    "score": semantic_score,
                    "overlap_score": overlap_score,
                    "title_overlap_score": title_overlap_score,
                    "key_idea_overlap_score": key_idea_overlap_score,
                    "tag_overlap_score": tag_overlap_score,
                    "phrase_overlap_score": phrase_overlap_score,
                    "heuristic_score": heuristic_score,
                    "blended_score": blended_score,
                    "title": str(payload.get("title") or "Untitled note"),
                    "summary": str(payload.get("summary") or ""),
                    "key_ideas": payload.get("key_ideas") or [],
                    "tags": payload.get("tags") or [],
                }
            )

        if not candidates:
            return []

        candidates.sort(
            key=lambda item: (
                item["blended_score"],
                item["heuristic_score"],
                item["score"],
                item["tag_overlap_score"],
                item["key_idea_overlap_score"],
                item["overlap_score"],
            ),
            reverse=True,
        )

        # Let LLM choose the most topically related notes from the semantically filtered pool
        related_ids = self._llm_select_related_note_ids(
            source_note_id=note_id,
            source_note=note_payload,
            candidates=candidates,
            max_links=desired_links,
        )

        # Safety fallback if LLM returns nothing/invalid
        if not related_ids:
            related_ids = [item["note_id"] for item in candidates]

        related_ids = self._ensure_min_links(
            related_ids=related_ids,
            candidates=candidates,
            minimum=self._minimum_link_count(desired_links),
            maximum=desired_links,
        )

        # Ensure uniqueness and ordering are preserved
        deduped = self._dedupe_and_limit(related_ids, limit=desired_links)

        logger.debug(
            f"[link_manager] found {len(deduped)} related notes for note_id={note_id} "
            f"(semantic_floor={MIN_SEMANTIC_SCORE}, overlap_floor={MIN_OVERLAP_SCORE}, llm_rerank=True)"
        )

        return deduped

    def _llm_select_related_note_ids(
        self,
        source_note_id: str,
        source_note: Dict[str, Any],
        candidates: List[Dict[str, Any]],
        max_links: int,
    ) -> List[str]:
        """Use LLM to choose most topically related notes from candidate list."""
        source_title = str(source_note.get("title") or "Untitled note")
        source_summary = str(source_note.get("summary") or "")
        source_tags = source_note.get("tags") or []
        source_key_ideas = source_note.get("key_ideas") or []

        candidate_lines: List[str] = []
        for candidate in candidates:
            candidate_lines.append(
                "- note_id={note_id}; semantic_score={score:.3f}; heuristic_score={heuristic:.3f}; title_overlap={title_overlap:.3f}; key_idea_overlap={key_overlap:.3f}; tag_overlap={tag_overlap:.3f}; phrase_overlap={phrase_overlap:.3f}; blended_score={blended:.3f}; title={title}; tags={tags}; key_ideas={key_ideas}; summary={summary}".format(
                    note_id=candidate["note_id"],
                    score=float(candidate.get("score", 0.0)),
                    heuristic=float(candidate.get("heuristic_score", 0.0)),
                    title_overlap=float(candidate.get("title_overlap_score", 0.0)),
                    key_overlap=float(candidate.get("key_idea_overlap_score", 0.0)),
                    tag_overlap=float(candidate.get("tag_overlap_score", 0.0)),
                    phrase_overlap=float(candidate.get("phrase_overlap_score", 0.0)),
                    blended=float(candidate.get("blended_score", 0.0)),
                    title=str(candidate.get("title") or "Untitled note").replace("\n", " "),
                    tags=", ".join(str(tag) for tag in (candidate.get("tags") or [])) or "none",
                    key_ideas=" | ".join(str(item).replace("\n", " ") for item in (candidate.get("key_ideas") or [])[:3]) or "none",
                    summary=str(candidate.get("summary") or "").replace("\n", " ")[:300],
                )
            )

        user_prompt = (
            f"Source note_id: {source_note_id}\n"
            f"Source title: {source_title}\n"
            f"Source tags: {', '.join(str(tag) for tag in source_tags) if source_tags else 'none'}\n"
            f"Source key ideas: {' | '.join(str(item) for item in source_key_ideas[:5]) if source_key_ideas else 'none'}\n"
            f"Source summary: {source_summary[:500]}\n\n"
            f"Choose up to {max_links} notes that are most related by topic, and prefer returning a compact set of the strongest matches rather than filling the limit. "
            f"Prefer conceptual overlap, similar subject domain, shared terminology, matching key ideas, and overlapping tags or action items.\n\n"
            "Candidates:\n"
            + "\n".join(candidate_lines)
            + "\n\n"
            "Return ONLY valid JSON in this exact shape: "
            '{"selected_note_ids": ["note_id_1", "note_id_2"]}'
        )

        try:
            result = self._invoke_llm_json(
                system_prompt=(
                    "You are a note-linking assistant. Select only genuinely related notes by topic. "
                    "Output strict JSON only."
                ),
                user_prompt=user_prompt,
            )
            selected = result.get("selected_note_ids", []) if isinstance(result, dict) else []
            if not isinstance(selected, list):
                raise ValueError("selected_note_ids must be a list")

            allowed_ids = {item["note_id"] for item in candidates}
            normalized: List[str] = []
            for note_id in selected:
                note_id_str = str(note_id).strip()
                if not note_id_str or note_id_str not in allowed_ids:
                    continue
                if note_id_str in normalized:
                    continue
                normalized.append(note_id_str)
                if len(normalized) >= max_links:
                    break

            return normalized
        except Exception as exc:
            logger.warning(f"[link_manager] LLM re-ranking failed, falling back to similarity order: {exc}")
            return []

    def _invoke_llm_json(self, system_prompt: str, user_prompt: str) -> Any:
        """Invoke Ollama and parse first JSON value from response."""
        response = self._links_llm.invoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]
        )
        raw = response.content if isinstance(response.content, str) else str(response.content)
        return self._parse_first_json_value(raw)

    def _parse_first_json_value(self, raw: str) -> Any:
        """Extract first JSON object/array from model response."""
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\\s*", "", cleaned)
            cleaned = re.sub(r"\\s*```$", "", cleaned)

        decoder = json.JSONDecoder()
        candidate_positions = [index for index, char in enumerate(cleaned) if char in "[{"]
        for start_index in candidate_positions:
            try:
                value, _ = decoder.raw_decode(cleaned[start_index:])
                return value
            except json.JSONDecodeError:
                continue

        raise ValueError(f"No JSON value found in LLM response: {raw!r}")

    def _target_link_count(self, total_notes: int) -> int:
        if total_notes <= 1:
            return 0
        configured_limit = max(1, settings.NOTES_RELATED_LIMIT)
        return min(configured_limit, total_notes - 1)

    def _minimum_link_count(self, target_links: int) -> int:
        if target_links <= 1:
            return target_links
        return max(1, target_links - 1)

    def _build_query_text(self, note_payload: Dict[str, Any]) -> str:
        parts: List[str] = []
        for key in ["title", "summary", "content"]:
            value = str(note_payload.get(key) or "").strip()
            if value:
                parts.append(value[:800] if key == "content" else value)

        key_ideas = note_payload.get("key_ideas") or []
        if key_ideas:
            parts.append(" ".join(str(item).strip() for item in key_ideas if str(item).strip()))

        checklist = note_payload.get("checklist") or []
        if checklist:
            parts.append(" ".join(str(item).strip() for item in checklist if str(item).strip()))

        tags = note_payload.get("tags") or []
        if tags:
            parts.append("tags: " + ", ".join(str(tag).strip() for tag in tags if str(tag).strip()))

        return "\n".join(part for part in parts if part).strip()

    def _extract_match_terms(self, note_payload: Dict[str, Any]) -> Set[str]:
        raw_parts: List[str] = [
            str(note_payload.get("title") or ""),
            str(note_payload.get("summary") or ""),
            " ".join(str(item) for item in (note_payload.get("key_ideas") or [])),
            " ".join(str(item) for item in (note_payload.get("checklist") or [])),
            " ".join(str(item) for item in (note_payload.get("tags") or [])),
        ]
        text = " ".join(part for part in raw_parts if part).lower()
        return {
            token
            for token in re.findall(r"[a-z0-9][a-z0-9_-]{2,}", text)
            if token not in {"this", "that", "with", "from", "into", "about", "your", "have", "will", "them", "they"}
        }

    def _token_overlap_score(self, source_terms: Set[str], candidate_terms: Set[str]) -> float:
        if not source_terms or not candidate_terms:
            return 0.0
        intersection = len(source_terms & candidate_terms)
        union = len(source_terms | candidate_terms)
        if union == 0:
            return 0.0
        return intersection / union

    def _list_overlap_score(self, source_items: List[str], candidate_items: List[str]) -> float:
        source_set = {item for item in source_items if item}
        candidate_set = {item for item in candidate_items if item}
        if not source_set or not candidate_set:
            return 0.0
        intersection = len(source_set & candidate_set)
        denominator = max(len(source_set), len(candidate_set), 1)
        return intersection / denominator

    def _phrase_overlap_score(self, source_note: Dict[str, Any], candidate_note: Dict[str, Any]) -> float:
        source_phrases = self._extract_ranked_phrases(source_note)
        candidate_phrases = self._extract_ranked_phrases(candidate_note)
        if not source_phrases or not candidate_phrases:
            return 0.0

        shared = source_phrases & candidate_phrases
        if not shared:
            return 0.0

        return min(1.0, len(shared) / max(3, min(len(source_phrases), len(candidate_phrases))))

    def _extract_ranked_phrases(self, note_payload: Dict[str, Any]) -> Set[str]:
        text_parts = [
            str(note_payload.get("title") or ""),
            str(note_payload.get("summary") or ""),
            " ".join(str(item) for item in (note_payload.get("key_ideas") or [])),
            " ".join(str(item) for item in (note_payload.get("checklist") or [])),
        ]
        text = " ".join(part for part in text_parts if part).lower()
        phrases = {
            phrase.strip()
            for phrase in re.findall(r"\b[a-z0-9]{3,}(?:\s+[a-z0-9]{3,}){1,3}\b", text)
            if len(phrase.strip()) >= 8
        }
        return phrases

    def _normalize_string_list(self, values: List[Any]) -> List[str]:
        normalized: List[str] = []
        for value in values:
            item = str(value).strip().lower()
            if item:
                normalized.append(item)
        return normalized

    def _combine_heuristic_scores(
        self,
        overlap_score: float,
        title_overlap_score: float,
        key_idea_overlap_score: float,
        tag_overlap_score: float,
        phrase_overlap_score: float,
    ) -> float:
        return min(
            1.0,
            (overlap_score * 0.30)
            + (title_overlap_score * 0.20)
            + (key_idea_overlap_score * 0.20)
            + (tag_overlap_score * 0.20)
            + (phrase_overlap_score * 0.10),
        )

    def _combine_candidate_scores(self, semantic_score: float, heuristic_score: float) -> float:
        if semantic_score <= 0:
            return heuristic_score

        # Non-linear blend reduces the chance that one weak metric dominates by itself.
        return min(1.0, (semantic_score * 0.60) + (heuristic_score * 0.40) + (math.sqrt(semantic_score * heuristic_score) * 0.10))

    def _ensure_min_links(
        self,
        related_ids: List[str],
        candidates: List[Dict[str, Any]],
        minimum: int,
        maximum: int,
    ) -> List[str]:
        ordered = self._dedupe_and_limit(related_ids, limit=maximum)
        if len(ordered) >= minimum:
            return ordered

        for candidate in candidates:
            candidate_id = candidate["note_id"]
            if candidate_id in ordered:
                continue
            ordered.append(candidate_id)
            if len(ordered) >= maximum:
                break

        return ordered

    def _dedupe_and_limit(self, note_ids: List[str], limit: int | None = None) -> List[str]:
        final_limit = (
            limit
            if limit is not None
            else max(1, settings.NOTES_RELATED_LIMIT)
        )
        if final_limit <= 0:
            return []
        deduped: List[str] = []
        seen: Set[str] = set()
        for note_id in note_ids:
            if note_id in seen:
                continue
            seen.add(note_id)
            deduped.append(note_id)
            if len(deduped) >= final_limit:
                break
        return deduped

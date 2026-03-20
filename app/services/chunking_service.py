"""Text chunking service for processing long texts."""

import logging
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)


class TextChunkingService:
    """Service for chunking text into smaller pieces for RAG."""

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        separator: str = "\n\n",
    ):
        """Initialize the text chunking service.

        Args:
            chunk_size: Target size of each chunk in characters
            chunk_overlap: Number of characters to overlap between chunks
            separator: Primary separator for splitting text
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separator = separator

        if chunk_overlap >= chunk_size:
            logger.warning(
                f"Overlap ({chunk_overlap}) >= chunk_size ({chunk_size}). "
                "Setting overlap to 10% of chunk_size"
            )
            self.chunk_overlap = max(1, chunk_size // 10)

    def chunk_text(
        self, text: str, metadata: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """Split text into chunks with overlap.

        Args:
            text: Text to chunk
            metadata: Optional metadata to include with each chunk

        Returns:
            List of chunks with their metadata
        """
        if not text or len(text) == 0:
            logger.warning("Empty text provided to chunk_text")
            return []

        chunks = []
        chunk_id = 0

        # Try splitting by primary separator first
        parts = text.split(self.separator)

        current_chunk = ""
        chunk_start_idx = 0

        for part in parts:
            # If adding this part would exceed chunk_size, save current chunk
            if (
                len(current_chunk) + len(part) + len(self.separator)
                > self.chunk_size
                and current_chunk
            ):
                # Save the current chunk
                chunk_obj = self._create_chunk_object(
                    chunk_id=chunk_id,
                    content=current_chunk.strip(),
                    start_index=chunk_start_idx,
                    metadata=metadata,
                )
                if chunk_obj["content"]:  # Only add non-empty chunks
                    chunks.append(chunk_obj)
                    chunk_id += 1

                # Calculate overlap
                overlap_text = current_chunk[-self.chunk_overlap :] if current_chunk else ""
                current_chunk = overlap_text

                # Update start index accounting for overlap
                chunk_start_idx = max(0, chunk_start_idx + len(current_chunk) - len(overlap_text))

            # Add part to current chunk
            if current_chunk:
                current_chunk += self.separator + part
            else:
                current_chunk = part

        # Don't forget the last chunk
        if current_chunk.strip():
            chunk_obj = self._create_chunk_object(
                chunk_id=chunk_id,
                content=current_chunk.strip(),
                start_index=chunk_start_idx,
                metadata=metadata,
            )
            if chunk_obj["content"]:
                chunks.append(chunk_obj)

        logger.info(
            f"Text chunked into {len(chunks)} chunks "
            f"(avg size: {sum(len(c['content']) for c in chunks) // max(1, len(chunks)):.0f} chars)"
        )

        return chunks

    def chunk_transcript_with_timestamps(
        self, segments: List[Dict[str, Any]], chunk_size: int = 5
    ) -> List[Dict[str, Any]]:
        """Chunk transcript segments, grouping segments by character count.

        Args:
            segments: List of transcript segments with start/end times
            chunk_size: Number of transcript segments to group per chunk

        Returns:
            List of combined chunks with timing information
        """
        if not segments:
            logger.warning("Empty segments provided")
            return []

        chunks = []
        chunk_id = 0

        i = 0
        while i < len(segments):
            # Group segments
            segment_group = segments[i : i + chunk_size]

            # Combine text
            combined_text = " ".join([seg.get("text", "") for seg in segment_group])

            if combined_text.strip():
                chunk_obj = {
                    "chunk_id": f"seg_{chunk_id}",
                    "content": combined_text.strip(),
                    "start_time": segment_group[0].get("start", 0),
                    "end_time": segment_group[-1].get("end", 0),
                    "start_segment": i,
                    "end_segment": min(i + chunk_size - 1, len(segments) - 1),
                    "segment_count": len(segment_group),
                }
                chunks.append(chunk_obj)
                chunk_id += 1

            i += chunk_size

        logger.info(f"Transcript chunked into {len(chunks)} chunks with timestamps")
        return chunks

    def _create_chunk_object(
        self,
        chunk_id: int,
        content: str,
        start_index: int,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Create a chunk object with metadata.

        Args:
            chunk_id: ID of the chunk
            content: Text content
            start_index: Starting index in original text
            metadata: Additional metadata

        Returns:
            Chunk object dictionary
        """
        chunk_obj = {
            "chunk_id": f"chunk_{chunk_id}",
            "content": content,
            "length": len(content),
            "start_index": start_index,
            "end_index": start_index + len(content),
        }

        if metadata:
            chunk_obj.update(metadata)

        return chunk_obj

    def adaptive_chunk(
        self, text: str, target_chunks: int = 10
    ) -> List[Dict[str, Any]]:
        """Adaptively chunk text to target number of chunks.

        Args:
            text: Text to chunk
            target_chunks: Target number of chunks

        Returns:
            List of chunks
        """
        if target_chunks < 1:
            target_chunks = 1

        # Calculate chunk size based on target chunks
        estimated_chunk_size = max(100, len(text) // target_chunks)

        # Adjust chunk size if needed
        original_chunk_size = self.chunk_size
        self.chunk_size = estimated_chunk_size

        chunks = self.chunk_text(text)

        # Restore original chunk size
        self.chunk_size = original_chunk_size

        logger.info(
            f"Adaptive chunking: {len(chunks)} chunks "
            f"(target: {target_chunks})"
        )

        return chunks

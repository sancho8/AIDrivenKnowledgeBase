"""Qdrant vector database service."""

import logging
import uuid
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.http import models
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class QdrantService:
    """Service for storing and retrieving vectors in Qdrant database."""

    def __init__(
        self,
        host: str = "localhost",
        port: int = 6333,
        db_path: Optional[str] = None,
        use_memory: bool = False,
        collection_name: str = "knowledge_base",
        embedding_model: str = "all-MiniLM-L6-v2",
        vector_size: int = 384,
    ):
        """Initialize Qdrant service.

        Args:
            host: Qdrant server host
            port: Qdrant server port
            db_path: Path for persistent local storage (alternative to host:port)
            use_memory: Use in-memory storage (for testing)
            collection_name: Name of the collection
            embedding_model: Name of the sentence-transformers model
            vector_size: Size of embedding vectors
        """
        self.collection_name = collection_name
        self.vector_size = vector_size

        # Initialize client
        try:
            if use_memory:
                logger.info("Initializing Qdrant with in-memory storage")
                self.client = QdrantClient(":memory:")
            elif db_path:
                logger.info(f"Initializing Qdrant with persistent storage: {db_path}")
                Path(db_path).mkdir(parents=True, exist_ok=True)
                self.client = QdrantClient(path=db_path)
            else:
                logger.info(f"Connecting to Qdrant server at {host}:{port}")
                self.client = QdrantClient(host=host, port=port)

            # Test connection
            self._test_connection()

        except Exception as e:
            logger.error(f"Failed to initialize Qdrant client: {str(e)}")
            raise

        # Initialize embedding model
        try:
            logger.info(f"Loading embedding model: {embedding_model}")
            self.embedding_model = SentenceTransformer(embedding_model)
            logger.info("Embedding model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load embedding model: {str(e)}")
            raise

        # Initialize collection if it doesn't exist
        self._ensure_collection_exists()

    def _test_connection(self) -> bool:
        """Test connection to Qdrant."""
        try:
            self.client.get_collections()
            logger.info("Successfully connected to Qdrant")
            return True
        except Exception as e:
            logger.error(f"Failed to connect to Qdrant: {str(e)}")
            raise

    def _ensure_collection_exists(self):
        """Create collection if it doesn't exist."""
        try:
            collections = self.client.get_collections()
            existing_collections = [col.name for col in collections.collections]

            if self.collection_name not in existing_collections:
                logger.info(
                    f"Creating collection: {self.collection_name} "
                    f"(vector size: {self.vector_size})"
                )
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(
                        size=self.vector_size,
                        distance=models.Distance.COSINE,
                    ),
                )
                logger.info(f"Collection created: {self.collection_name}")
            else:
                logger.info(f"Collection already exists: {self.collection_name}")

        except Exception as e:
            logger.error(f"Failed to ensure collection exists: {str(e)}")
            raise

    def encode_text(self, texts: List[str]) -> List[List[float]]:
        """Encode texts to embeddings.

        Args:
            texts: List of texts to encode

        Returns:
            List of embedding vectors
        """
        try:
            embeddings = self.embedding_model.encode(
                texts,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            return embeddings.tolist()
        except Exception as e:
            logger.error(f"Failed to encode texts: {str(e)}")
            raise

    def store_chunks(
        self,
        chunks: List[Dict[str, Any]],
        task_id: str,
        batch_size: int = 32,
    ) -> List[str]:
        """Store text chunks with their embeddings in Qdrant.

        Args:
            chunks: List of chunks with 'content' and optional other fields
            task_id: ID of the transcription task
            batch_size: Batch size for encoding

        Returns:
            List of vector IDs stored in Qdrant

        Raises:
            Exception: If storage fails
        """
        try:
            logger.info(f"Storing {len(chunks)} chunks in Qdrant")

            # Extract texts
            texts = [chunk["content"] for chunk in chunks]

            # Encode all texts
            embeddings = self.encode_text(texts)

            # Prepare points for Qdrant
            points = []
            vector_ids = []

            for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
                point_id = str(uuid.uuid4())
                vector_ids.append(point_id)

                payload = {
                    "task_id": task_id,
                    "chunk_id": chunk.get("chunk_id", f"chunk_{i}"),
                    "content": chunk["content"],
                    "length": chunk.get("length", len(chunk["content"])),
                    "start_time": chunk.get("start_time"),
                    "end_time": chunk.get("end_time"),
                    "chunk_index": i,
                }

                # Add any additional metadata from the chunk
                for key, value in chunk.items():
                    if key not in ["content", "chunk_id", "length", "start_time", "end_time"]:
                        payload[key] = value

                point = models.PointStruct(
                    id=point_id,
                    vector=embedding,
                    payload=payload,
                )
                points.append(point)

            # Upload points to Qdrant
            self.client.upsert(
                collection_name=self.collection_name,
                points=points,
            )

            logger.info(f"Successfully stored {len(vector_ids)} vectors in Qdrant")
            return vector_ids

        except Exception as e:
            logger.error(f"Failed to store chunks: {str(e)}")
            raise

    def search(
        self,
        query: str,
        limit: int = 5,
        score_threshold: float = 0.5,
    ) -> List[Dict[str, Any]]:
        """Search for similar chunks using semantic similarity.

        Args:
            query: Search query
            limit: Maximum number of results
            score_threshold: Minimum similarity score

        Returns:
            List of similar chunks with scores
        """
        try:
            # Encode query
            query_embedding = self.encode_text([query])[0]

            # Search in Qdrant
            response = self.client.query_points(
                collection_name=self.collection_name,
                query=query_embedding,
                limit=limit,
                score_threshold=score_threshold,
                with_payload=True,
            )

            # If strict threshold yields no results, retry without threshold as fallback
            if not response.points:
                response = self.client.query_points(
                    collection_name=self.collection_name,
                    query=query_embedding,
                    limit=limit,
                    with_payload=True,
                )

            # Format results
            formatted_results = []
            for match in response.points:
                formatted_results.append(
                    {
                        "vector_id": str(match.id),
                        "score": match.score,
                        "content": match.payload.get("content", ""),
                        "chunk_id": match.payload.get("chunk_id", ""),
                        "task_id": match.payload.get("task_id", ""),
                        "start_time": match.payload.get("start_time"),
                        "end_time": match.payload.get("end_time"),
                    }
                )

            logger.info(
                f"Search returned {len(formatted_results)} results "
                f"(scope=all_chunks, threshold={score_threshold})"
            )
            return formatted_results

        except Exception as e:
            logger.error(f"Search failed: {str(e)}")
            raise

    def get_by_task_id(self, task_id: str, limit: int = 100) -> List[Dict[str, Any]]:
        """Get all chunks for a specific task.

        Args:
            task_id: ID of the transcription task
            limit: Maximum number of results

        Returns:
            List of chunks for the task
        """
        try:
            results, _ = self.client.scroll(
                collection_name=self.collection_name,
                limit=limit,
                scroll_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="task_id",
                            match=models.MatchValue(value=task_id),
                        )
                    ]
                ),
                with_payload=True,
            )

            filtered_results = []
            for point in results:
                filtered_results.append(
                    {
                        "vector_id": str(point.id),
                        "chunk_id": point.payload.get("chunk_id", ""),
                        "content": point.payload.get("content", ""),
                        "start_time": point.payload.get("start_time"),
                        "end_time": point.payload.get("end_time"),
                        "chunk_index": point.payload.get("chunk_index"),
                    }
                )

            logger.info(f"Retrieved {len(filtered_results)} chunks for task {task_id}")
            return filtered_results

        except Exception as e:
            logger.error(f"Failed to get chunks by task ID: {str(e)}")
            return []

    def get_recent_chunks(self, limit: int = 20) -> List[Dict[str, Any]]:
        """Get the most recently stored chunks across all tasks.

        Args:
            limit: Maximum number of chunks to return

        Returns:
            List of chunk payloads
        """
        try:
            results, _ = self.client.scroll(
                collection_name=self.collection_name,
                limit=limit,
                with_payload=True,
            )

            return [
                {
                    "vector_id": str(point.id),
                    "chunk_id": point.payload.get("chunk_id", ""),
                    "task_id": point.payload.get("task_id", ""),
                    "content": point.payload.get("content", ""),
                    "start_time": point.payload.get("start_time"),
                    "end_time": point.payload.get("end_time"),
                    "chunk_index": point.payload.get("chunk_index"),
                }
                for point in results
            ]
        except Exception as e:
            logger.error(f"Failed to get recent chunks: {str(e)}")
            return []

    def delete_by_task_id(self, task_id: str) -> bool:
        """Delete all chunks for a specific task.

        Args:
            task_id: ID of the transcription task

        Returns:
            True if deletion was successful
        """
        try:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="task_id",
                                match=models.MatchValue(value=task_id),
                            )
                        ]
                    )
                ),
            )
            logger.info(f"Deleted all chunks for task {task_id}")
            return True

        except Exception as e:
            logger.error(f"Failed to delete chunks by task ID: {str(e)}")
            return False

    def health_check(self) -> bool:
        """Check if Qdrant is healthy and accessible.

        Returns:
            True if healthy, False otherwise
        """
        try:
            self.client.get_collections()
            return True
        except Exception as e:
            logger.error(f"Qdrant health check failed: {str(e)}")
            return False

    def get_collection_info(self) -> Dict[str, Any]:
        """Get information about the collection.

        Returns:
            Collection information
        """
        try:
            collection_info = self.client.get_collection(self.collection_name)
            config_value = getattr(collection_info, "config", None)
            if hasattr(config_value, "model_dump"):
                config_value = config_value.model_dump()

            return {
                "name": self.collection_name,
                "status": getattr(collection_info, "status", None),
                "points_count": getattr(collection_info, "points_count", 0),
                "vectors_count": getattr(collection_info, "vectors_count", 0),
                "indexed_vectors_count": getattr(collection_info, "indexed_vectors_count", 0),
                "segments_count": getattr(collection_info, "segments_count", 0),
                "config": config_value,
            }
        except Exception as e:
            logger.error(f"Failed to get collection info: {str(e)}")
            return {}

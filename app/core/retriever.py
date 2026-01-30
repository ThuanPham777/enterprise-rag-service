"""Retriever Service."""
from typing import Optional
from dataclasses import dataclass

from app.core.embeddings import embeddings, qdrant
from app.core.config import COLLECTION_NAME, DEFAULT_TOP_K


@dataclass
class UserContext:
    """User context for access control."""
    department_ids: list[str] = None
    position_level: int = 0
    role_ids: list[str] = None

    def __post_init__(self):
        self.department_ids = self.department_ids or []
        self.role_ids = self.role_ids or []


def retrieve_chunks(
    query: str,
    user_context: Optional[UserContext] = None,
    top_k: int = DEFAULT_TOP_K,
) -> list[dict]:
    """
    Retrieve relevant chunks with access control filtering.

    Returns list of dicts with: content, document_id, score, metadata
    """
    # Embed query
    query_vector = embeddings.embed_query(query)

    # Build access filter
    filter_conditions = []

    if user_context:
        # Department filter
        if user_context.department_ids:
            filter_conditions.append({
                "key": "department_ids",
                "match": {"any": user_context.department_ids}
            })

        # Position level filter
        if user_context.position_level > 0:
            filter_conditions.append({
                "key": "position_level",
                "range": {"lte": user_context.position_level}
            })

        # Role filter
        if user_context.role_ids:
            filter_conditions.append({
                "key": "role_ids",
                "match": {"any": user_context.role_ids}
            })

    # Search
    search_filter = {"should": filter_conditions} if filter_conditions else None

    results = qdrant.search(
        collection_name=COLLECTION_NAME,
        query_vector=query_vector,
        limit=top_k,
        query_filter=search_filter,
        with_payload=True,
    )

    # Format results
    chunks = []
    for point in results:
        chunks.append({
            "content": point.payload.get("content", ""),
            "document_id": point.payload.get("document_id"),
            "score": point.score,
            "chunk_index": point.payload.get("chunk_index"),
            "metadata": {
                "file_type": point.payload.get("file_type"),
                "ingested_at": point.payload.get("ingested_at"),
            }
        })

    return chunks

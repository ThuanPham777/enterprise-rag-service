"""Ingest API - Document ingestion endpoints."""
import os
import logging
from datetime import datetime
from typing import Optional
from enum import Enum

from fastapi import APIRouter, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field

from app.core.embeddings import embeddings, qdrant, ensure_collection
from app.core.config import COLLECTION_NAME, DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP
from app.core.chunking import ChunkerFactory
from app.core.preprocessing import TextPreprocessor
from app.loaders import load_document, get_supported_extensions

logger = logging.getLogger(__name__)
router = APIRouter()


# =================================
# Enums & Models
# =================================

class FileType(str, Enum):
    PDF = "PDF"
    DOCX = "DOCX"
    XLSX = "XLSX"
    PPTX = "PPTX"
    MARKDOWN = "MARKDOWN"
    HTML = "HTML"
    CSV = "CSV"
    TXT = "TXT"


class ChunkingStrategy(str, Enum):
    RECURSIVE = "recursive"
    SEMANTIC = "semantic"
    SENTENCE = "sentence"


class DocumentMetadata(BaseModel):
    department_ids: list[str] = []
    position_level: Optional[int] = None
    role_ids: list[str] = []


class IngestRequest(BaseModel):
    document_id: str
    file_path: str
    file_type: FileType
    metadata: DocumentMetadata = DocumentMetadata()
    chunk_size: int = Field(DEFAULT_CHUNK_SIZE, ge=100, le=4000)
    chunk_overlap: int = Field(DEFAULT_CHUNK_OVERLAP, ge=0, le=500)
    chunking_strategy: ChunkingStrategy = ChunkingStrategy.SEMANTIC


class IngestResponse(BaseModel):
    status: str
    document_id: str


# =================================
# Processing
# =================================

async def process_document(request: IngestRequest):
    """Background task to process and ingest document."""
    try:
        logger.info(f"Processing document: {request.document_id}")

        # 1. Load document
        doc = load_document(request.file_path)

        # 2. Preprocess
        preprocessor = TextPreprocessor()
        result = preprocessor.preprocess(doc.content)

        # 3. Chunk
        chunker = ChunkerFactory.create(
            strategy=request.chunking_strategy.value,
            chunk_size=request.chunk_size,
            chunk_overlap=request.chunk_overlap,
        )
        chunks = chunker.chunk(result.text)

        if not chunks:
            logger.error(f"No chunks for document: {request.document_id}")
            return

        # 4. Embed
        chunk_texts = [c.content for c in chunks]
        vectors = embeddings.embed_documents(chunk_texts)

        # 5. Store in Qdrant
        points = []
        for i, (chunk, vector) in enumerate(zip(chunks, vectors)):
            points.append({
                "id": f"{request.document_id}_{i}",
                "vector": vector,
                "payload": {
                    "document_id": request.document_id,
                    "chunk_index": i,
                    "content": chunk.content,
                    "department_ids": request.metadata.department_ids,
                    "position_level": request.metadata.position_level,
                    "role_ids": request.metadata.role_ids,
                    "file_type": request.file_type.value,
                    "ingested_at": datetime.utcnow().isoformat(),
                },
            })

        qdrant.upload_points(collection_name=COLLECTION_NAME, points=points)
        logger.info(f"Ingested {request.document_id} with {len(chunks)} chunks")

    except Exception as e:
        logger.error(f"Failed to process {request.document_id}: {e}", exc_info=True)


# =================================
# Endpoints
# =================================

@router.post("/ingest", response_model=IngestResponse)
async def ingest_document(request: IngestRequest, background_tasks: BackgroundTasks):
    """Ingest document (async)."""
    ensure_collection()

    if not os.path.exists(request.file_path):
        raise HTTPException(404, f"File not found: {request.file_path}")

    background_tasks.add_task(process_document, request)
    return IngestResponse(status="accepted", document_id=request.document_id)


@router.post("/ingest/sync", response_model=IngestResponse)
async def ingest_document_sync(request: IngestRequest):
    """Ingest document (sync - wait for completion)."""
    ensure_collection()

    if not os.path.exists(request.file_path):
        raise HTTPException(404, f"File not found: {request.file_path}")

    await process_document(request)
    return IngestResponse(status="completed", document_id=request.document_id)


@router.get("/ingest/{document_id}/status")
async def get_document_status(document_id: str):
    """Check document ingestion status."""
    result = qdrant.scroll(
        collection_name=COLLECTION_NAME,
        scroll_filter={"must": [{"key": "document_id", "match": {"value": document_id}}]},
        limit=1,
        with_payload=True,
    )
    points, _ = result

    if not points:
        return {"document_id": document_id, "exists": False, "chunk_count": 0}

    count = qdrant.count(
        collection_name=COLLECTION_NAME,
        count_filter={"must": [{"key": "document_id", "match": {"value": document_id}}]},
    )

    return {"document_id": document_id, "exists": True, "chunk_count": count.count}


@router.delete("/ingest/{document_id}")
async def delete_document(document_id: str):
    """Delete document from vector store."""
    count = qdrant.count(
        collection_name=COLLECTION_NAME,
        count_filter={"must": [{"key": "document_id", "match": {"value": document_id}}]},
    )

    qdrant.delete(
        collection_name=COLLECTION_NAME,
        points_selector={
            "filter": {"must": [{"key": "document_id", "match": {"value": document_id}}]}
        },
    )

    return {"status": "deleted", "document_id": document_id, "chunks_deleted": count.count}


@router.get("/ingest/formats")
async def get_supported_formats():
    """Get supported document formats."""
    return {
        "supported_types": [t.value for t in FileType],
        "supported_extensions": get_supported_extensions(),
        "chunking_strategies": [s.value for s in ChunkingStrategy],
    }

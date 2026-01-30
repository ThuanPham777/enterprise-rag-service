"""Query API - Search and QA endpoints."""
import logging
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.core.retriever import retrieve_chunks, UserContext
from app.core.llm import generate_answer
from app.core.config import DEFAULT_TOP_K

logger = logging.getLogger(__name__)
router = APIRouter()


# =================================
# Models
# =================================

class UserContextRequest(BaseModel):
    user_id: Optional[str] = None
    department_ids: list[str] = []
    position_level: int = 0
    role_ids: list[str] = []


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    user_context: UserContextRequest
    top_k: int = Field(DEFAULT_TOP_K, ge=1, le=20)


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]


# =================================
# Endpoints
# =================================

@router.post("/query", response_model=QueryResponse)
async def query_knowledge_base(request: QueryRequest):
    """Query knowledge base with RAG."""
    try:
        # Build user context
        user_ctx = UserContext(
            department_ids=request.user_context.department_ids,
            position_level=request.user_context.position_level,
            role_ids=request.user_context.role_ids,
        )

        # Retrieve chunks
        chunks = retrieve_chunks(
            query=request.question,
            user_context=user_ctx,
            top_k=request.top_k,
        )

        if not chunks:
            return QueryResponse(
                answer="Không tìm thấy tài liệu liên quan.",
                sources=[],
            )

        # Generate answer
        context_texts = [c["content"] for c in chunks]
        answer = generate_answer(request.question, context_texts)

        return QueryResponse(answer=answer, sources=chunks)

    except Exception as e:
        logger.error(f"Query failed: {e}", exc_info=True)
        raise HTTPException(500, str(e))


@router.post("/search")
async def search_documents(request: QueryRequest):
    """Search documents without generating answer."""
    try:
        user_ctx = UserContext(
            department_ids=request.user_context.department_ids,
            position_level=request.user_context.position_level,
            role_ids=request.user_context.role_ids,
        )

        chunks = retrieve_chunks(
            query=request.question,
            user_context=user_ctx,
            top_k=request.top_k,
        )

        return {"results": chunks}

    except Exception as e:
        logger.error(f"Search failed: {e}", exc_info=True)
        raise HTTPException(500, str(e))

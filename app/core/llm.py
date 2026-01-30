"""LLM Service."""
from langchain_openai import ChatOpenAI

from app.core.config import (
    OPENAI_API_KEY,
    LLM_MODEL,
    LLM_TEMPERATURE,
    LLM_MAX_TOKENS,
)

# Initialize LLM
llm = ChatOpenAI(
    model=LLM_MODEL,
    temperature=LLM_TEMPERATURE,
    max_tokens=LLM_MAX_TOKENS,
    openai_api_key=OPENAI_API_KEY,
)

SYSTEM_PROMPT = """Bạn là trợ lý AI nội bộ của công ty. Trả lời câu hỏi dựa trên context được cung cấp.
Nếu không tìm thấy thông tin trong context, hãy nói rõ là không có thông tin.
Trả lời bằng tiếng Việt, ngắn gọn và chính xác."""


def generate_answer(question: str, context_chunks: list[str]) -> str:
    """Generate answer using LLM with retrieved context."""
    context = "\n\n".join(context_chunks)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{context}\n\nCâu hỏi: {question}"},
    ]

    response = llm.invoke(messages)
    return response.content

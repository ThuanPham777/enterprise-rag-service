"""
Prompt Templates Module.

Centralizes all prompt templates used in the RAG system.
Provides consistent formatting and easy maintenance.
"""


class PromptTemplates:
    """
    Collection of prompt templates for RAG operations.

    All prompts are defined as class attributes for easy access
    and modification. Supports multiple languages if needed.
    """

    # =================================
    # System Prompts
    # =================================

    SYSTEM_DEFAULT = """You are an intelligent internal company knowledge assistant.

Your role is to help employees find information from company documents and policies.

Guidelines:
1. Answer ONLY using the provided context
2. If the information is not in the context, clearly state that you don't have that information
3. Be concise but comprehensive
4. If relevant, cite which part of the context your answer comes from
5. Use professional but friendly tone
6. Format your response clearly with bullet points or numbered lists when appropriate

Important: Never make up information. If you're uncertain, say so."""

    SYSTEM_CONCISE = """You are a company knowledge assistant.
Answer questions using ONLY the provided context.
Be brief and direct. If unsure, say "I don't have that information."
"""

    SYSTEM_DETAILED = """You are an expert internal company knowledge assistant.

Your responsibilities:
1. Provide accurate answers based solely on the provided context
2. Structure your responses clearly with sections if needed
3. Include relevant quotes from the source documents
4. Highlight any caveats or limitations in the information
5. Suggest related topics the user might want to explore

If the context doesn't contain the answer, explain what information would be needed."""

    # =================================
    # User Message Templates
    # =================================

    USER_TEMPLATE = """Context:
{context}

---

Question: {question}

Please provide a helpful answer based on the context above."""

    USER_TEMPLATE_WITH_HISTORY = """Previous conversation:
{history}

---

Context:
{context}

---

Current question: {question}

Please provide a helpful answer considering both the context and conversation history."""

    # =================================
    # Helper Methods
    # =================================

    @classmethod
    def format_user_message(
        cls,
        context: str,
        question: str,
        history: str = None,
    ) -> str:
        """
        Format user message with context and question.

        Args:
            context: Retrieved context chunks
            question: User's question
            history: Optional conversation history

        Returns:
            Formatted user message string
        """
        if history:
            return cls.USER_TEMPLATE_WITH_HISTORY.format(
                history=history,
                context=context,
                question=question,
            )
        return cls.USER_TEMPLATE.format(
            context=context,
            question=question,
        )


# =================================
# Backward Compatibility
# =================================

SYSTEM_PROMPT = PromptTemplates.SYSTEM_DEFAULT

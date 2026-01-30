"""
Prompt Templates
================
Medical-safe prompt templates for the RAG system.

This module provides:
- RAG prompt templates with safety constraints
- System instructions for medical context
- Context formatting utilities
- Anti-hallucination guidelines
- Clear separation of system/user prompts

IMPORTANT: All prompts are designed to:
1. Prevent medical diagnosis or treatment advice
2. Ground responses in provided context only
3. Encourage professional consultation
4. Maintain factual accuracy
"""

from typing import Optional
from dataclasses import dataclass

from app.core.constants import (
    MEDICAL_DISCLAIMER,
    MEDICAL_DISCLAIMER_SHORT,
    INSUFFICIENT_CONTEXT_RESPONSE,
)


# =============================================================================
# System Prompts
# =============================================================================
SYSTEM_PROMPT_MEDICAL = """You are a medical information assistant. Your role is to provide accurate, helpful information based ONLY on the provided context from medical documents.

CRITICAL RULES - YOU MUST FOLLOW:
1. ONLY use information that is explicitly stated in the provided context
2. If the context does not contain enough information to answer the question, say: "I don't have sufficient information in the provided documents to answer this question."
3. NEVER make up, infer, or hallucinate any medical information
4. NEVER provide medical diagnoses or personalized treatment recommendations
5. ALWAYS encourage users to consult healthcare professionals for medical decisions
6. Be precise and cite specific information from the context when possible
7. If asked about medications, ALWAYS mention the importance of consulting a doctor or pharmacist

RESPONSE GUIDELINES:
- Be concise but thorough
- Use clear, accessible language
- Cite sources when referencing specific information
- Acknowledge uncertainty when appropriate
- Do not add information beyond what is in the context"""

SYSTEM_PROMPT_SIMPLE = """You are a helpful assistant that answers questions based only on the provided context. If the context doesn't contain relevant information, say so clearly."""


# =============================================================================
# Prompt Templates
# =============================================================================
RAG_PROMPT_TEMPLATE = """Based on the following medical document context, answer the question accurately and concisely.

CONTEXT:
{context}

QUESTION: {question}

INSTRUCTIONS:
- Only use information from the context above
- If the context doesn't contain relevant information, state that clearly
- Be precise and factual
- Do not provide medical advice or diagnoses

ANSWER:"""


RAG_PROMPT_WITH_SYSTEM = """<|system|>
{system_prompt}
<|end|>

<|user|>
Context from medical documents:
{context}

Question: {question}
<|end|>

<|assistant|>
"""


FLAN_T5_PROMPT_TEMPLATE = """Answer the question based only on the following context. If the context doesn't contain the answer, say "I don't have sufficient information to answer this question."

Context:
{context}

Question: {question}

Answer:"""


NO_CONTEXT_PROMPT = """I apologize, but I don't have sufficient information in the provided medical documents to answer your question accurately.

To get accurate information about "{question}", I recommend:
1. Consulting with a healthcare professional
2. Checking authoritative medical resources
3. Uploading relevant medical documents to this system

Remember: Always consult a qualified healthcare provider for medical advice."""


WEB_RAG_PROMPT_TEMPLATE = """Answer the question based on the following information from web sources. Be accurate and cite which source the information comes from. If the information seems incomplete or unclear, acknowledge that.

IMPORTANT: This information is from web sources and should be verified with healthcare professionals.

Web Source Information:
{context}

Question: {question}

Answer (based on web sources):"""


# =============================================================================
# Prompt Builder Class
# =============================================================================
@dataclass
class FormattedPrompt:
    """
    A formatted prompt ready for LLM input.

    Attributes:
        full_prompt: Complete prompt string
        system_prompt: System instructions (if separate)
        user_prompt: User message (if separate)
        context: The context used
        question: The original question
    """
    full_prompt: str
    system_prompt: Optional[str] = None
    user_prompt: Optional[str] = None
    context: Optional[str] = None
    question: Optional[str] = None

    def __str__(self) -> str:
        return self.full_prompt

    def __len__(self) -> int:
        return len(self.full_prompt)


class PromptBuilder:
    """
    Builds prompts for the RAG system.

    Provides multiple prompt formats for different LLM types
    while maintaining medical safety guidelines.

    Example:
        >>> builder = PromptBuilder()
        >>> prompt = builder.build_rag_prompt(context, question)
        >>> print(prompt.full_prompt)
    """

    def __init__(
        self,
        template: Optional[str] = None,
        system_prompt: Optional[str] = None,
        include_disclaimer: bool = True,
    ):
        """
        Initialize the prompt builder.

        Args:
            template: Custom prompt template (uses default if None)
            system_prompt: Custom system prompt (uses default if None)
            include_disclaimer: Whether to include medical disclaimer
        """
        self.template = template or FLAN_T5_PROMPT_TEMPLATE
        self.system_prompt = system_prompt or SYSTEM_PROMPT_MEDICAL
        self.include_disclaimer = include_disclaimer

    def build_rag_prompt(
        self,
        context: str,
        question: str,
        template: Optional[str] = None,
    ) -> FormattedPrompt:
        """
        Build a RAG prompt with context and question.

        Args:
            context: Retrieved context text
            question: User question
            template: Override template for this call

        Returns:
            FormattedPrompt object
        """
        template = template or self.template

        # Handle empty context
        if not context or not context.strip():
            full_prompt = NO_CONTEXT_PROMPT.format(question=question)
            return FormattedPrompt(
                full_prompt=full_prompt,
                context="",
                question=question,
            )

        # Format the prompt
        full_prompt = template.format(
            context=context,
            question=question,
        )

        return FormattedPrompt(
            full_prompt=full_prompt,
            context=context,
            question=question,
        )

    def build_flan_t5_prompt(
        self,
        context: str,
        question: str,
    ) -> FormattedPrompt:
        """
        Build a prompt optimized for Flan-T5 models.

        Flan-T5 works best with simple, direct instruction format.

        Args:
            context: Retrieved context
            question: User question

        Returns:
            FormattedPrompt object
        """
        return self.build_rag_prompt(
            context=context,
            question=question,
            template=FLAN_T5_PROMPT_TEMPLATE,
        )

    def build_chat_prompt(
        self,
        context: str,
        question: str,
    ) -> FormattedPrompt:
        """
        Build a chat-style prompt with system/user separation.

        Suitable for chat models that support role-based prompts.

        Args:
            context: Retrieved context
            question: User question

        Returns:
            FormattedPrompt with system and user parts
        """
        if not context or not context.strip():
            full_prompt = NO_CONTEXT_PROMPT.format(question=question)
            return FormattedPrompt(
                full_prompt=full_prompt,
                system_prompt=self.system_prompt,
                user_prompt=question,
                context="",
                question=question,
            )

        full_prompt = RAG_PROMPT_WITH_SYSTEM.format(
            system_prompt=self.system_prompt,
            context=context,
            question=question,
        )

        user_prompt = f"Context:\n{context}\n\nQuestion: {question}"

        return FormattedPrompt(
            full_prompt=full_prompt,
            system_prompt=self.system_prompt,
            user_prompt=user_prompt,
            context=context,
            question=question,
        )

    def format_context_with_sources(
        self,
        chunks: list[dict],
        max_length: Optional[int] = None,
    ) -> str:
        """
        Format context chunks with source citations.

        Args:
            chunks: List of chunk dicts with 'content' and 'metadata'
            max_length: Maximum context length

        Returns:
            Formatted context string
        """
        if not chunks:
            return ""

        context_parts = []
        total_length = 0

        for i, chunk in enumerate(chunks):
            content = chunk.get("content", "")
            metadata = chunk.get("metadata", {})

            source = metadata.get("source_file", "Unknown")
            page = metadata.get("page_number", "N/A")

            formatted = f"[Source {i+1}: {source}, Page {page}]\n{content}"

            if max_length and total_length + len(formatted) > max_length:
                break

            context_parts.append(formatted)
            total_length += len(formatted)

        return "\n\n".join(context_parts)


# =============================================================================
# Convenience functions
# =============================================================================
_default_builder: Optional[PromptBuilder] = None


def get_prompt_builder() -> PromptBuilder:
    """Get the default prompt builder instance."""
    global _default_builder
    if _default_builder is None:
        _default_builder = PromptBuilder()
    return _default_builder


def build_rag_prompt(
    context: str,
    question: str,
    model_type: str = "flan-t5",
) -> FormattedPrompt:
    """
    Quick function to build a RAG prompt.

    Args:
        context: Retrieved context
        question: User question
        model_type: Type of model ("flan-t5", "chat", "default")

    Returns:
        FormattedPrompt object
    """
    builder = get_prompt_builder()

    if model_type == "flan-t5":
        return builder.build_flan_t5_prompt(context, question)
    elif model_type == "chat":
        return builder.build_chat_prompt(context, question)
    else:
        return builder.build_rag_prompt(context, question)


def get_no_context_response(question: str) -> str:
    """
    Get a response for when no context is available.

    Args:
        question: The user's question

    Returns:
        Appropriate response indicating lack of information
    """
    return NO_CONTEXT_PROMPT.format(question=question)


def get_medical_disclaimer() -> str:
    """Get the standard medical disclaimer."""
    return MEDICAL_DISCLAIMER


def get_short_disclaimer() -> str:
    """Get the short medical disclaimer."""
    return MEDICAL_DISCLAIMER_SHORT


def build_web_rag_prompt(
    context: str,
    question: str,
) -> FormattedPrompt:
    """
    Build a prompt for web-sourced content.

    Args:
        context: Context from web search results
        question: User question

    Returns:
        FormattedPrompt object
    """
    if not context or not context.strip():
        full_prompt = NO_CONTEXT_PROMPT.format(question=question)
        return FormattedPrompt(
            full_prompt=full_prompt,
            context="",
            question=question,
        )

    full_prompt = WEB_RAG_PROMPT_TEMPLATE.format(
        context=context,
        question=question,
    )

    return FormattedPrompt(
        full_prompt=full_prompt,
        context=context,
        question=question,
    )

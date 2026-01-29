"""
Generation Module
=================
LLM interaction and response generation.

This module provides:
- PromptBuilder: Medical-safe prompt templates
- LLMGenerator: HuggingFace Flan-T5 wrapper
- ResponseBuilder: Response formatting with citations
"""

from app.generation.prompts import (
    PromptBuilder,
    FormattedPrompt,
    build_rag_prompt,
    get_no_context_response,
    get_medical_disclaimer,
    get_prompt_builder,
)
from app.generation.llm import (
    LLMGenerator,
    GenerationConfig,
    GenerationResult,
    get_llm_generator,
    generate_response,
    generate_rag_response,
)
from app.generation.response_builder import (
    ResponseBuilder,
    RAGResponse,
    Source,
    get_response_builder,
    build_response,
)

__all__ = [
    # Prompts
    "PromptBuilder",
    "FormattedPrompt",
    "build_rag_prompt",
    "get_no_context_response",
    "get_medical_disclaimer",
    "get_prompt_builder",
    # LLM
    "LLMGenerator",
    "GenerationConfig",
    "GenerationResult",
    "get_llm_generator",
    "generate_response",
    "generate_rag_response",
    # Response Builder
    "ResponseBuilder",
    "RAGResponse",
    "Source",
    "get_response_builder",
    "build_response",
]

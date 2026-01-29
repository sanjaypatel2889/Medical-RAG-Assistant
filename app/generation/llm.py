"""
LLM Generator
=============
Manages LLM for response generation in the RAG system.

This module provides:
- HuggingFace Flan-T5 model wrapper
- Lazy model loading (singleton)
- Configurable generation parameters
- CPU-safe inference
- Generation with latency tracking

Default model: google/flan-t5-base (CPU-compatible)
"""

import time
from typing import Optional
from functools import lru_cache
from dataclasses import dataclass

import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer, AutoTokenizer, AutoModelForSeq2SeqLM

from app.core.config import settings
from app.core.exceptions import (
    GenerationError,
    LLMLoadError,
    LLMGenerationError,
    ContextTooLongError,
)
from app.utils.logger import logger, rag_logger


@dataclass
class GenerationConfig:
    """
    Configuration for text generation.

    Attributes:
        max_new_tokens: Maximum tokens to generate
        temperature: Sampling temperature (0.0-1.0)
        do_sample: Whether to use sampling
        top_p: Nucleus sampling threshold
        top_k: Top-k sampling threshold
        repetition_penalty: Penalty for repeating tokens
        num_beams: Number of beams for beam search
    """
    max_new_tokens: int = 256
    temperature: float = 0.3
    do_sample: bool = False
    top_p: float = 0.95
    top_k: int = 50
    repetition_penalty: float = 1.1
    num_beams: int = 1

    def to_dict(self) -> dict:
        """Convert to dictionary for generation kwargs."""
        return {
            "max_new_tokens": self.max_new_tokens,
            "temperature": self.temperature if self.do_sample else 1.0,
            "do_sample": self.do_sample,
            "top_p": self.top_p if self.do_sample else 1.0,
            "top_k": self.top_k if self.do_sample else 0,
            "repetition_penalty": self.repetition_penalty,
            "num_beams": self.num_beams,
        }


@dataclass
class GenerationResult:
    """
    Result of text generation.

    Attributes:
        text: Generated text
        prompt: Input prompt
        generation_time_ms: Time taken for generation
        num_input_tokens: Number of input tokens
        num_output_tokens: Number of output tokens
    """
    text: str
    prompt: str
    generation_time_ms: float
    num_input_tokens: int = 0
    num_output_tokens: int = 0

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "text": self.text,
            "generation_time_ms": self.generation_time_ms,
            "num_input_tokens": self.num_input_tokens,
            "num_output_tokens": self.num_output_tokens,
        }


class LLMGenerator:
    """
    Generates text using HuggingFace Flan-T5 model.

    Uses lazy loading and singleton pattern for efficiency.
    Optimized for CPU inference.

    Example:
        >>> llm = LLMGenerator()
        >>> result = llm.generate("What is diabetes?")
        >>> print(result.text)
    """

    _instance: Optional["LLMGenerator"] = None
    _model: Optional[T5ForConditionalGeneration] = None
    _tokenizer: Optional[T5Tokenizer] = None

    def __new__(cls, *args, **kwargs):
        """Singleton pattern."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        generation_config: Optional[GenerationConfig] = None,
    ):
        """
        Initialize the LLM generator.

        Args:
            model_name: HuggingFace model name (default from config)
            device: Device for inference (default from config)
            generation_config: Generation parameters (uses defaults if None)
        """
        if hasattr(self, "_initialized") and self._initialized:
            return

        self.model_name = model_name or settings.llm_model_name
        self.device = device or settings.device
        self.generation_config = generation_config or GenerationConfig(
            max_new_tokens=settings.llm_max_new_tokens,
            temperature=settings.llm_temperature,
            do_sample=settings.llm_do_sample,
        )

        self._initialized = True
        self._model_loaded = False

        logger.debug(
            f"LLMGenerator initialized | Model: {self.model_name} | "
            f"Device: {self.device}"
        )

    def _load_model(self) -> tuple[T5ForConditionalGeneration, T5Tokenizer]:
        """
        Load the model and tokenizer lazily.

        Returns:
            Tuple of (model, tokenizer)

        Raises:
            LLMLoadError: If model loading fails
        """
        if LLMGenerator._model is not None and LLMGenerator._tokenizer is not None:
            return LLMGenerator._model, LLMGenerator._tokenizer

        try:
            logger.info(f"Loading LLM model: {self.model_name}")
            start_time = time.perf_counter()

            # Load tokenizer
            tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                legacy=False,
            )

            # Load model
            model = AutoModelForSeq2SeqLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float32,  # Use float32 for CPU
            )

            # Move to device
            model = model.to(self.device)

            # Set to eval mode
            model.eval()

            elapsed_ms = (time.perf_counter() - start_time) * 1000
            logger.info(
                f"LLM loaded successfully | Model: {self.model_name} | "
                f"Time: {elapsed_ms:.0f}ms"
            )

            LLMGenerator._model = model
            LLMGenerator._tokenizer = tokenizer
            self._model_loaded = True

            return model, tokenizer

        except Exception as e:
            raise LLMLoadError(self.model_name, str(e))

    @property
    def model(self) -> T5ForConditionalGeneration:
        """Get the loaded model."""
        model, _ = self._load_model()
        return model

    @property
    def tokenizer(self) -> T5Tokenizer:
        """Get the loaded tokenizer."""
        _, tokenizer = self._load_model()
        return tokenizer

    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._model_loaded

    def generate(
        self,
        prompt: str,
        config: Optional[GenerationConfig] = None,
    ) -> GenerationResult:
        """
        Generate text from a prompt.

        Args:
            prompt: Input prompt
            config: Override generation config

        Returns:
            GenerationResult with generated text and metadata

        Raises:
            LLMGenerationError: If generation fails
            ContextTooLongError: If prompt exceeds model limits
        """
        if not prompt or not prompt.strip():
            raise LLMGenerationError(
                self.model_name,
                reason="Empty prompt provided",
                prompt_length=0,
            )

        config = config or self.generation_config

        try:
            start_time = time.perf_counter()

            # Tokenize input
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=512,  # T5 limit
            )

            input_ids = inputs["input_ids"].to(self.device)
            attention_mask = inputs["attention_mask"].to(self.device)

            num_input_tokens = input_ids.shape[1]

            # Check input length
            if num_input_tokens >= 512:
                logger.warning(f"Input truncated to 512 tokens from {num_input_tokens}")

            # Generate
            with torch.no_grad():
                outputs = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    **config.to_dict(),
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )

            # Decode output
            generated_text = self.tokenizer.decode(
                outputs[0],
                skip_special_tokens=True,
            )

            num_output_tokens = outputs.shape[1]
            generation_time_ms = (time.perf_counter() - start_time) * 1000

            # Log generation
            rag_logger.log_generation(
                context_length=len(prompt),
                response_length=len(generated_text),
                generation_time_ms=generation_time_ms,
            )

            logger.debug(
                f"Generation complete | Input: {num_input_tokens} tokens | "
                f"Output: {num_output_tokens} tokens | "
                f"Time: {generation_time_ms:.0f}ms"
            )

            return GenerationResult(
                text=generated_text.strip(),
                prompt=prompt,
                generation_time_ms=generation_time_ms,
                num_input_tokens=num_input_tokens,
                num_output_tokens=num_output_tokens,
            )

        except LLMGenerationError:
            raise
        except Exception as e:
            raise LLMGenerationError(
                self.model_name,
                reason=str(e),
                prompt_length=len(prompt),
            )

    def generate_from_context(
        self,
        context: str,
        question: str,
        config: Optional[GenerationConfig] = None,
    ) -> GenerationResult:
        """
        Generate response from context and question.

        Uses a simple RAG prompt format suitable for Flan-T5.

        Args:
            context: Retrieved context
            question: User question
            config: Override generation config

        Returns:
            GenerationResult with generated answer
        """
        from app.generation.prompts import build_rag_prompt

        prompt = build_rag_prompt(context, question, model_type="flan-t5")
        return self.generate(str(prompt), config=config)

    def clear_cache(self) -> None:
        """Clear model from memory."""
        LLMGenerator._model = None
        LLMGenerator._tokenizer = None
        self._model_loaded = False

        # Clear GPU memory if applicable
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        logger.info("LLM model cache cleared")


# =============================================================================
# Singleton accessor
# =============================================================================
@lru_cache(maxsize=1)
def get_llm_generator(
    model_name: Optional[str] = None,
    device: Optional[str] = None,
) -> LLMGenerator:
    """
    Get the singleton LLM generator instance.

    Args:
        model_name: HuggingFace model name
        device: Device for inference

    Returns:
        LLMGenerator instance
    """
    return LLMGenerator(model_name=model_name, device=device)


# =============================================================================
# Convenience functions
# =============================================================================
def generate_response(
    prompt: str,
    max_tokens: Optional[int] = None,
) -> str:
    """
    Quick function to generate a response.

    Args:
        prompt: Input prompt
        max_tokens: Maximum tokens to generate

    Returns:
        Generated text
    """
    llm = get_llm_generator()

    config = None
    if max_tokens:
        config = GenerationConfig(max_new_tokens=max_tokens)

    result = llm.generate(prompt, config=config)
    return result.text


def generate_rag_response(
    context: str,
    question: str,
) -> str:
    """
    Quick function to generate a RAG response.

    Args:
        context: Retrieved context
        question: User question

    Returns:
        Generated answer
    """
    llm = get_llm_generator()
    result = llm.generate_from_context(context, question)
    return result.text

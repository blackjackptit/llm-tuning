"""API-based LLM providers for inference and fine-tuning."""

import json
import os
from abc import ABC, abstractmethod
from typing import Optional


class BaseLLMProvider(ABC):
    """Base class for LLM API providers."""

    @abstractmethod
    def chat(self, messages: list[dict], **kwargs) -> str:
        """Send chat completion request."""
        pass

    @abstractmethod
    def fine_tune(self, training_file: str, **kwargs) -> str:
        """Start a fine-tuning job."""
        pass

    def hotel_assistant(self, query: str, **kwargs) -> str:
        """Convenience method for hotel assistant queries."""
        messages = [
            {"role": "system", "content": "You are a helpful hotel receptionist. Provide friendly, professional assistance to guests with their requests about rooms, amenities, services, and any other hotel-related inquiries."},
            {"role": "user", "content": query}
        ]
        return self.chat(messages, **kwargs)


class OpenAIProvider(BaseLLMProvider):
    """OpenAI API provider."""

    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4o-mini"):
        """Initialize OpenAI provider.

        Args:
            api_key: OpenAI API key (defaults to OPENAI_API_KEY env var)
            model: Model to use for inference
        """
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("Please install openai: pip install openai")

        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAI API key required. Set OPENAI_API_KEY or pass api_key.")

        self.client = OpenAI(api_key=self.api_key)
        self.model = model

    def chat(self, messages: list[dict], **kwargs) -> str:
        """Send chat completion request."""
        response = self.client.chat.completions.create(
            model=kwargs.get("model", self.model),
            messages=messages,
            max_tokens=kwargs.get("max_tokens", 256),
            temperature=kwargs.get("temperature", 0.7),
        )
        return response.choices[0].message.content

    def fine_tune(
        self,
        training_file: str,
        model: str = "gpt-4o-mini-2024-07-18",
        suffix: Optional[str] = None,
        epochs: int = 3,
    ) -> dict:
        """Start a fine-tuning job.

        Args:
            training_file: Path to training JSONL file
            model: Base model to fine-tune
            suffix: Custom suffix for fine-tuned model name
            epochs: Number of training epochs

        Returns:
            Fine-tuning job details
        """
        # Upload training file
        with open(training_file, "rb") as f:
            file_response = self.client.files.create(file=f, purpose="fine-tune")

        # Create fine-tuning job
        job = self.client.fine_tuning.jobs.create(
            training_file=file_response.id,
            model=model,
            suffix=suffix,
            hyperparameters={"n_epochs": epochs}
        )

        return {
            "job_id": job.id,
            "status": job.status,
            "model": job.model,
            "file_id": file_response.id,
        }

    def get_fine_tune_status(self, job_id: str) -> dict:
        """Get fine-tuning job status."""
        job = self.client.fine_tuning.jobs.retrieve(job_id)
        return {
            "job_id": job.id,
            "status": job.status,
            "fine_tuned_model": job.fine_tuned_model,
            "trained_tokens": job.trained_tokens,
        }

    def list_fine_tuned_models(self) -> list:
        """List all fine-tuned models."""
        jobs = self.client.fine_tuning.jobs.list()
        return [
            {"model": j.fine_tuned_model, "status": j.status, "created": j.created_at}
            for j in jobs.data if j.fine_tuned_model
        ]


class GroqProvider(BaseLLMProvider):
    """Groq API provider (fast inference)."""

    def __init__(self, api_key: Optional[str] = None, model: str = "llama-3.1-8b-instant"):
        """Initialize Groq provider.

        Args:
            api_key: Groq API key (defaults to GROQ_API_KEY env var)
            model: Model to use
        """
        try:
            from groq import Groq
        except ImportError:
            raise ImportError("Please install groq: pip install groq")

        self.api_key = api_key or os.environ.get("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError("Groq API key required. Set GROQ_API_KEY or pass api_key.")

        self.client = Groq(api_key=self.api_key)
        self.model = model

    def chat(self, messages: list[dict], **kwargs) -> str:
        """Send chat completion request."""
        response = self.client.chat.completions.create(
            model=kwargs.get("model", self.model),
            messages=messages,
            max_tokens=kwargs.get("max_tokens", 256),
            temperature=kwargs.get("temperature", 0.7),
        )
        return response.choices[0].message.content

    def fine_tune(self, training_file: str, **kwargs) -> str:
        """Groq doesn't support fine-tuning yet."""
        raise NotImplementedError("Groq doesn't support fine-tuning. Use OpenAI or Together AI.")


class TogetherProvider(BaseLLMProvider):
    """Together AI provider (fine-tuning + inference)."""

    def __init__(self, api_key: Optional[str] = None, model: str = "meta-llama/Llama-3.2-1B-Instruct"):
        """Initialize Together AI provider.

        Args:
            api_key: Together API key (defaults to TOGETHER_API_KEY env var)
            model: Model to use
        """
        try:
            from together import Together
        except ImportError:
            raise ImportError("Please install together: pip install together")

        self.api_key = api_key or os.environ.get("TOGETHER_API_KEY")
        if not self.api_key:
            raise ValueError("Together API key required. Set TOGETHER_API_KEY or pass api_key.")

        self.client = Together(api_key=self.api_key)
        self.model = model

    def chat(self, messages: list[dict], **kwargs) -> str:
        """Send chat completion request."""
        response = self.client.chat.completions.create(
            model=kwargs.get("model", self.model),
            messages=messages,
            max_tokens=kwargs.get("max_tokens", 256),
            temperature=kwargs.get("temperature", 0.7),
        )
        return response.choices[0].message.content

    def fine_tune(
        self,
        training_file: str,
        model: str = "meta-llama/Llama-3.2-1B-Instruct",
        suffix: Optional[str] = None,
        epochs: int = 3,
    ) -> dict:
        """Start a fine-tuning job on Together AI.

        Args:
            training_file: Path to training JSONL file
            model: Base model to fine-tune
            suffix: Custom suffix for model name
            epochs: Number of epochs

        Returns:
            Fine-tuning job details
        """
        # Upload file
        file_response = self.client.files.upload(file=training_file)

        # Create fine-tuning job
        job = self.client.fine_tuning.create(
            training_file=file_response.id,
            model=model,
            n_epochs=epochs,
            suffix=suffix or "hotel-assistant",
        )

        return {
            "job_id": job.id,
            "status": job.status,
            "model": model,
        }

    def get_fine_tune_status(self, job_id: str) -> dict:
        """Get fine-tuning job status."""
        job = self.client.fine_tuning.retrieve(job_id)
        return {
            "job_id": job.id,
            "status": job.status,
            "output_name": getattr(job, "output_name", None),
        }


class AnthropicProvider(BaseLLMProvider):
    """Anthropic Claude provider."""

    def __init__(self, api_key: Optional[str] = None, model: str = "claude-3-haiku-20240307"):
        """Initialize Anthropic provider.

        Args:
            api_key: Anthropic API key (defaults to ANTHROPIC_API_KEY env var)
            model: Model to use
        """
        try:
            from anthropic import Anthropic
        except ImportError:
            raise ImportError("Please install anthropic: pip install anthropic")

        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError("Anthropic API key required. Set ANTHROPIC_API_KEY or pass api_key.")

        self.client = Anthropic(api_key=self.api_key)
        self.model = model

    def chat(self, messages: list[dict], **kwargs) -> str:
        """Send chat completion request."""
        # Extract system message if present
        system = None
        chat_messages = []
        for msg in messages:
            if msg["role"] == "system":
                system = msg["content"]
            else:
                chat_messages.append(msg)

        response = self.client.messages.create(
            model=kwargs.get("model", self.model),
            max_tokens=kwargs.get("max_tokens", 256),
            system=system,
            messages=chat_messages,
        )
        return response.content[0].text

    def fine_tune(self, training_file: str, **kwargs) -> str:
        """Anthropic doesn't support public fine-tuning."""
        raise NotImplementedError("Anthropic doesn't offer public fine-tuning. Contact sales for enterprise options.")


class GoogleProvider(BaseLLMProvider):
    """Google Gemini provider."""

    def __init__(self, api_key: Optional[str] = None, model: str = "gemini-1.5-flash"):
        """Initialize Google provider.

        Args:
            api_key: Google API key (defaults to GOOGLE_API_KEY env var)
            model: Model to use
        """
        try:
            import google.generativeai as genai
        except ImportError:
            raise ImportError("Please install google-generativeai: pip install google-generativeai")

        self.api_key = api_key or os.environ.get("GOOGLE_API_KEY")
        if not self.api_key:
            raise ValueError("Google API key required. Set GOOGLE_API_KEY or pass api_key.")

        genai.configure(api_key=self.api_key)
        self.model = genai.GenerativeModel(model)
        self.model_name = model

    def chat(self, messages: list[dict], **kwargs) -> str:
        """Send chat completion request."""
        # Convert to Gemini format
        history = []
        current_message = None

        for msg in messages:
            if msg["role"] == "system":
                # Prepend system message to first user message
                continue
            elif msg["role"] == "user":
                current_message = msg["content"]
            elif msg["role"] == "assistant":
                if current_message:
                    history.append({"role": "user", "parts": [current_message]})
                    history.append({"role": "model", "parts": [msg["content"]]})
                    current_message = None

        chat = self.model.start_chat(history=history)

        if current_message:
            response = chat.send_message(current_message)
            return response.text

        return ""

    def fine_tune(self, training_file: str, **kwargs) -> str:
        """Google offers tuning through Vertex AI."""
        raise NotImplementedError("Use Google Vertex AI for fine-tuning. See: https://cloud.google.com/vertex-ai/docs/generative-ai/models/tune-models")


def get_provider(provider_name: str, **kwargs) -> BaseLLMProvider:
    """Get LLM provider by name.

    Args:
        provider_name: One of 'openai', 'groq', 'together', 'anthropic', 'google'
        **kwargs: Provider-specific arguments

    Returns:
        LLM provider instance
    """
    providers = {
        "openai": OpenAIProvider,
        "groq": GroqProvider,
        "together": TogetherProvider,
        "anthropic": AnthropicProvider,
        "google": GoogleProvider,
    }

    if provider_name not in providers:
        raise ValueError(f"Unknown provider: {provider_name}. Available: {list(providers.keys())}")

    return providers[provider_name](**kwargs)

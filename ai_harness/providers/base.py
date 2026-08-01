"""
Base provider interface and registry.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any
import time
import logging

from ..models import ProviderConfig, ProviderType

logger = logging.getLogger("ai_harness.providers")


class AIProvider(ABC):
    """Abstract base class for AI providers."""

    def __init__(self, config: ProviderConfig):
        self.config = config
        self._request_count = 0
        self._token_count = 0

    @property
    @abstractmethod
    def name(self) -> str:
        pass

    @abstractmethod
    def complete(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Send a completion request.

        Returns dict with keys:
            - text: generated text
            - tokens_used: total tokens
            - prompt_tokens: prompt tokens
            - completion_tokens: completion tokens
            - model: model used
            - finish_reason: why generation stopped
            - latency_ms: request latency
            - raw_response: original response object
        """
        pass

    @abstractmethod
    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """Send a chat completion request."""
        pass

    def estimate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        """Estimate cost in USD. Override per provider."""
        return 0.0

    def _track_request(self, tokens: int, latency_ms: float):
        self._request_count += 1
        self._token_count += tokens
        logger.debug(f"[{self.name}] Request #{self._request_count}: {tokens} tokens in {latency_ms:.0f}ms")


class ProviderRegistry:
    """Registry for AI provider implementations."""

    _providers: Dict[str, type] = {}

    @classmethod
    def register(cls, name: str, provider_class: type):
        cls._providers[name] = provider_class
        logger.info(f"Registered provider: {name}")

    @classmethod
    def get(cls, name: str) -> Optional[type]:
        return cls._providers.get(name)

    @classmethod
    def list(cls) -> List[str]:
        return list(cls._providers.keys())

    @classmethod
    def create(cls, config: ProviderConfig) -> AIProvider:
        provider_class = cls._providers.get(config.name)
        if not provider_class:
            raise ValueError(f"Unknown provider: {config.name}. Available: {cls.list()}")
        return provider_class(config)

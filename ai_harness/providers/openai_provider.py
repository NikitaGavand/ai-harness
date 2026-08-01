"""
OpenAI / Azure OpenAI provider implementation.
"""

import os
import time
from typing import Dict, List, Optional, Any

from .base import AIProvider, ProviderRegistry
from ..models import ProviderConfig, ProviderType


class OpenAIProvider(AIProvider):
    """OpenAI GPT provider."""

    PRICING = {
        "gpt-4o": {"input": 2.50, "output": 10.00},           # per 1M tokens
        "gpt-4o-mini": {"input": 0.15, "output": 0.60},
        "gpt-4-turbo": {"input": 10.00, "output": 30.00},
        "gpt-3.5-turbo": {"input": 0.50, "output": 1.50},
    }

    def __init__(self, config: ProviderConfig):
        super().__init__(config)
        self._client = None
        try:
            import openai
            api_key = config.api_key or os.getenv("OPENAI_API_KEY")
            if config.type == ProviderType.AZURE_OPENAI:
                self._client = openai.AzureOpenAI(
                    api_key=api_key,
                    api_version="2024-06-01",
                    azure_endpoint=config.base_url or os.getenv("AZURE_OPENAI_ENDPOINT", ""),
                )
            else:
                self._client = openai.OpenAI(
                    api_key=api_key,
                    base_url=config.base_url,
                    timeout=config.timeout,
                    max_retries=config.retry_count,
                )
        except ImportError:
            raise ImportError("Install 'openai' package: pip install openai")

    @property
    def name(self) -> str:
        return self.config.name

    def complete(self, prompt, system_prompt=None, temperature=0.7, max_tokens=None, **kwargs):
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return self.chat(messages, temperature, max_tokens, **kwargs)

    def chat(self, messages, temperature=0.7, max_tokens=None, **kwargs):
        start = time.time()
        model = kwargs.get("model", self.config.default_model)

        response = self._client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            **{k: v for k, v in kwargs.items() if k != "model"}
        )

        latency_ms = (time.time() - start) * 1000
        usage = response.usage
        prompt_tokens = usage.prompt_tokens if usage else 0
        completion_tokens = usage.completion_tokens if usage else 0
        total_tokens = usage.total_tokens if usage else prompt_tokens + completion_tokens

        self._track_request(total_tokens, latency_ms)

        return {
            "text": response.choices[0].message.content,
            "tokens_used": total_tokens,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "model": model,
            "finish_reason": response.choices[0].finish_reason,
            "latency_ms": latency_ms,
            "raw_response": response,
        }

    def estimate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        model = self.config.default_model
        pricing = self.PRICING.get(model, {"input": 0.0, "output": 0.0})
        return (
            (prompt_tokens / 1_000_000) * pricing["input"] +
            (completion_tokens / 1_000_000) * pricing["output"]
        )


class AnthropicProvider(AIProvider):
    """Anthropic Claude provider."""

    PRICING = {
        "claude-3-5-sonnet-20241022": {"input": 3.00, "output": 15.00},
        "claude-3-opus-20240229": {"input": 15.00, "output": 75.00},
        "claude-3-haiku-20240307": {"input": 0.25, "output": 1.25},
    }

    def __init__(self, config: ProviderConfig):
        super().__init__(config)
        self._client = None
        try:
            import anthropic
            self._client = anthropic.Anthropic(
                api_key=config.api_key or os.getenv("ANTHROPIC_API_KEY"),
                base_url=config.base_url,
                timeout=config.timeout,
                max_retries=config.retry_count,
            )
        except ImportError:
            raise ImportError("Install 'anthropic' package: pip install anthropic")

    @property
    def name(self) -> str:
        return self.config.name

    def complete(self, prompt, system_prompt=None, temperature=0.7, max_tokens=None, **kwargs):
        start = time.time()
        model = kwargs.get("model", self.config.default_model)

        response = self._client.messages.create(
            model=model,
            max_tokens=max_tokens or 4096,
            temperature=temperature,
            system=system_prompt or "",
            messages=[{"role": "user", "content": prompt}],
        )

        latency_ms = (time.time() - start) * 1000
        usage = response.usage
        input_tokens = usage.input_tokens if usage else 0
        output_tokens = usage.output_tokens if usage else 0
        total = input_tokens + output_tokens

        self._track_request(total, latency_ms)

        return {
            "text": response.content[0].text if response.content else "",
            "tokens_used": total,
            "prompt_tokens": input_tokens,
            "completion_tokens": output_tokens,
            "model": model,
            "finish_reason": response.stop_reason,
            "latency_ms": latency_ms,
            "raw_response": response,
        }

    def chat(self, messages, temperature=0.7, max_tokens=None, **kwargs):
        # Convert messages to Anthropic format
        system = ""
        anthropic_messages = []
        for m in messages:
            if m["role"] == "system":
                system = m["content"]
            else:
                anthropic_messages.append(m)

        start = time.time()
        model = kwargs.get("model", self.config.default_model)

        response = self._client.messages.create(
            model=model,
            max_tokens=max_tokens or 4096,
            temperature=temperature,
            system=system,
            messages=anthropic_messages,
        )

        latency_ms = (time.time() - start) * 1000
        usage = response.usage
        total = (usage.input_tokens + usage.output_tokens) if usage else 0
        self._track_request(total, latency_ms)

        return {
            "text": response.content[0].text if response.content else "",
            "tokens_used": total,
            "prompt_tokens": usage.input_tokens if usage else 0,
            "completion_tokens": usage.output_tokens if usage else 0,
            "model": model,
            "finish_reason": response.stop_reason,
            "latency_ms": latency_ms,
            "raw_response": response,
        }

    def estimate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        model = self.config.default_model
        pricing = self.PRICING.get(model, {"input": 0.0, "output": 0.0})
        return (
            (prompt_tokens / 1_000_000) * pricing["input"] +
            (completion_tokens / 1_000_000) * pricing["output"]
        )


# Register providers
ProviderRegistry.register("openai", OpenAIProvider)
ProviderRegistry.register("azure_openai", OpenAIProvider)
ProviderRegistry.register("anthropic", AnthropicProvider)

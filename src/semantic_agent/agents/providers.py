"""Choose the provider for a model named in the manifest."""

from __future__ import annotations

from typing import TYPE_CHECKING

from semantic_agent.agents.anthropic_provider import AnthropicProvider
from semantic_agent.agents.openai_provider import OpenAIProvider

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from semantic_agent.agents.provider import Provider
    from semantic_agent.workspace import ModelConfig


def provider_for(config: ModelConfig) -> Provider:
    """Return the provider that reaches the model described by ``config``.

    Nothing is sent and no key is looked up until a conversation starts.
    """

    if config.provider == "anthropic":
        return AnthropicProvider(config)
    return OpenAIProvider(config)

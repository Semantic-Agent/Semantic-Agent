"""Choose the provider for a model named in the manifest."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from semantic_agent.agents.anthropic_provider import AnthropicProvider
from semantic_agent.agents.chatgpt_provider import ChatGPTProvider
from semantic_agent.agents.claude_code_provider import ClaudeCode
from semantic_agent.agents.codex_provider import Codex
from semantic_agent.agents.openai_provider import OpenAIProvider
from semantic_agent.agents.program_provider import ProgramProvider
from semantic_agent.settings import describe_model

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Callable

    from semantic_agent.agents.provider import Provider
    from semantic_agent.settings import ModelConfig


# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)


def provider_for(config: ModelConfig, *, report: Callable[[str], None] | None = None) -> Provider:
    """Return the provider that reaches the model described by ``config``.

    ``report`` shows the person a line of text. Only the ChatGPT plan
    provider uses it: to say which account's plan a conversation will use.

    Nothing is sent, no key is looked up and no program is started until a
    message is sent in a conversation.
    """

    log.debug("the model: %s (provider '%s')", describe_model(config), config.provider)
    if config.provider == "anthropic":
        return AnthropicProvider(config)
    if config.provider == "chatgpt":
        return ChatGPTProvider(config.model, report)
    if config.provider == "claude-code":
        return ProgramProvider(ClaudeCode(), config.model)
    if config.provider == "codex":
        return ProgramProvider(Codex(), config.model)
    return OpenAIProvider(config)

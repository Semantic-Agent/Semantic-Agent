"""Choose the provider for a model named in the manifest.

Two functions: ``provider_for`` returns the provider that reaches a model,
and ``names_offered`` the other models that can be had the same way.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from semantic_agent.agents import program_provider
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
    # "openai" and "openai-compatible": one class reaches both, each in its
    # own protocol (see openai_provider.py).
    return OpenAIProvider(config)


def names_offered(config: ModelConfig) -> list[str]:
    """Return the names of models that can be had the way ``config`` is reached.

    Whoever offers the models is asked:

    * a program that is installed: Codex prints its catalogue, and Claude
      Code has four short names;
    * Anthropic's API, if there is a key to ask with;
    * a server at an address of its own ("openai-compatible"), and OpenAI
      itself if there is a key.

    The list is empty if it cannot be had: a program that is not installed,
    no key, a server that is not running or does not answer the question.
    (A ChatGPT plan has a list of its own, see ``plan_models`` in
    ``chatgpt_provider.py``.)

    Nothing is sent to a model. To Anthropic and to a server one small
    request is sent, which costs nothing.
    """

    if config.provider == "anthropic":
        return AnthropicProvider(config).offered()
    if config.provider in ("openai", "openai-compatible"):
        return OpenAIProvider(config).offered()

    program: ClaudeCode | Codex
    if config.provider == "claude-code":
        program = ClaudeCode()
    elif config.provider == "codex":
        program = Codex()
    else:
        return []
    # (Called through the module, so that the tests' replacement is the one used.)
    path = program_provider.find_program(program.name)
    if path is None:
        return []
    return [taken for taken, _shown in program.offered(path)]

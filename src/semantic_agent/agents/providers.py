"""Choose the provider for a model named in the manifest.

Four functions: ``provider_for`` returns the provider that reaches a model,
``names_offered`` the other models that can be had the same way,
``missing_key`` the name of the variable that should hold a model's key and
holds none, and ``what_models_need`` a line for each model that says whether
what it needs is there: a key, a sign-in, or a program.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from semantic_agent import chatgpt_auth
from semantic_agent.agents import program_provider
from semantic_agent.agents.anthropic_provider import AnthropicProvider
from semantic_agent.agents.chatgpt_provider import ChatGPTProvider
from semantic_agent.agents.claude_code_provider import ClaudeCode
from semantic_agent.agents.codex_provider import Codex
from semantic_agent.agents.openai_provider import OpenAIProvider
from semantic_agent.agents.program_provider import ProgramProvider
from semantic_agent.agents.provider import ProviderError, key_in
from semantic_agent.debug import DETAIL
from semantic_agent.settings import PROGRAMS, describe_model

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

    ``report`` shows the person a line of text. Two providers use it: the
    ChatGPT plan's, to say which account's plan a conversation will use;
    and a program's, to say that a key in the shell is not handed to the
    program.

    Nothing is sent, no key is looked up and no program is started until a
    message is sent in a conversation.
    """

    log.debug("the model: %s (provider '%s')", describe_model(config), config.provider)
    if config.provider == "anthropic":
        return AnthropicProvider(config)
    if config.provider == "chatgpt":
        return ChatGPTProvider(config.model, report)
    if config.provider == "claude-code":
        return ProgramProvider(ClaudeCode(), config.model, config.effort, report)
    if config.provider == "codex":
        return ProgramProvider(Codex(), config.model, config.effort, report)
    # "openai" and "openai-compatible": one class reaches both, each in its
    # own protocol (see openai_provider.py).
    return OpenAIProvider(config)


def missing_key(config: ModelConfig) -> str | None:
    """Return the name of the variable that should hold the model's key and holds none.

    ``None`` if the key is there, or the model needs none: a server that is
    sent no key, a model of a ChatGPT plan, a model reached through a
    program. Nothing is sent to find this out, and the key itself is never
    returned: only the name of its variable.

    A chat starts though its model's key is missing, and says so with this
    name; the first message then fails with the provider's own words.
    """

    if config.provider == "anthropic":
        return AnthropicProvider(config).missing_key()
    if config.provider in ("openai", "openai-compatible"):
        return OpenAIProvider(config).missing_key()
    return None


def what_models_need(models: dict[str, ModelConfig]) -> dict[str, str]:
    """Return, for each model by name, a line that says whether what it needs is there.

    What a model needs to be reached is a key in the shell, a sign-in, or a
    program on this machine. The listing of ``config`` shows the line
    under each model, so that a missing key is seen before a request
    fails. Nothing is sent to find this out. A line names a variable and
    never holds a key.
    """

    lines = {name: _what_it_needs(config) for name, config in models.items()}
    for name, line in lines.items():
        log.log(DETAIL, "what the model '%s' needs: %s", name, line)
    return lines


def _what_it_needs(config: ModelConfig) -> str:
    """Say whether what one model needs to be reached is there. See ``what_models_need``."""

    if config.provider == "chatgpt":
        # Whether somebody is signed in is read from this machine; nothing
        # is asked of OpenAI.
        if chatgpt_auth.signed_in() is not None:
            return "sign-in: signed in"
        return "sign-in: not signed in"

    if config.provider in PROGRAMS:
        # (Called through the module, so that the tests' replacement is the one used.)
        if program_provider.find_program(PROGRAMS[config.provider]) is not None:
            return "program: found"
        return "program: not found on this machine"

    # Claude, a model at OpenAI, or a server at an address of its own.
    if config.api_key_env is None and config.base_url is not None:
        return "key: none is sent"
    usual = "ANTHROPIC_API_KEY" if config.provider == "anthropic" else "OPENAI_API_KEY"
    variable = config.api_key_env or usual
    try:
        key = key_in(variable)
    except ProviderError as error:
        # A key that cannot be sent: the line says what is wrong with it,
        # in the words a request would fail with. It names the variable.
        return f"key: {error}"
    if key:
        return f"key: {variable} is set"
    if missing_key(config) is None:
        # Only Claude comes here: the variable is not set, and the library
        # found a token or a sign-in made with Anthropic's own program.
        return f"key: {variable} is not set in this shell; another sign-in with Anthropic is used"
    return f"key: {variable} is not set in this shell"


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

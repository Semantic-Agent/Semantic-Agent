"""Agents: a language model working with the tools until a task is done.

An agent is a small description (which tools it may use, what its result
looks like, how that result is checked), and one shared loop carries every
agent out. The idea and the reasons behind it are in
``semantic-agent-agents-design.md``.

The files in this folder:

* ``provider.py``  the interface to a model: Provider, Conversation, Reply
* ``scripted.py``  a model whose replies are fixed in advance, for tests
* ``anthropic_provider.py``  Claude, through Anthropic's API
* ``openai_provider.py``     OpenAI itself, and servers such as vLLM that speak its protocol
* ``chatgpt_provider.py``    a ChatGPT plan, after signing in
* ``program_provider.py``    a model reached through a program on this machine
* ``claude_code_provider.py``  the ``claude`` program (Claude Code)
* ``codex_provider.py``      the ``codex`` program
* ``program_tools.py``       the MCP server such a program is given: a door to our loop
* ``providers.py``  chooses the provider for a model named in the manifest
* ``context.py``   what a model is told: instructions, and a briefing on the workspace
* ``catalog.py``   the agents that exist
* ``record.py``    the record of a run, kept in the workspace's ``runs/`` folder
* ``loop.py``      the loop: ``take_turn`` and ``run_agent``
* ``history.py``   rebuilds a conversation from its record, to reopen it or change model
* ``chat.py``      a chat: a person and the assistant, turn by turn

Other parts of the program import from here, for example::

    from semantic_agent.agents import AGENTS, run_agent

    run = run_agent(AGENTS["explorer"], "Which pizzas are spicy?", provider, registry, workspace)
    print(run.outcome, run.result)
"""

from semantic_agent.agents.catalog import AGENTS, Agent, Result, missing_tools
from semantic_agent.agents.context import briefing, instructions_for, outline
from semantic_agent.agents.history import answers_owed, history_of
from semantic_agent.agents.loop import (
    FINISH,
    GIVE_UP,
    Limits,
    Turn,
    run_agent,
    take_turn,
)
from semantic_agent.agents.provider import (
    Conversation,
    Exchange,
    Provider,
    ProviderError,
    Reply,
    ToolAnswer,
    ToolCall,
    ToolSpec,
    Usage,
)
from semantic_agent.agents.providers import provider_for
from semantic_agent.agents.record import Run, RunError, RunStore, StepRecord

# The names other parts of the program are meant to import from this package.
__all__ = [
    "AGENTS",
    "FINISH",
    "GIVE_UP",
    "Agent",
    "Conversation",
    "Exchange",
    "Limits",
    "Provider",
    "ProviderError",
    "Reply",
    "Result",
    "Run",
    "RunError",
    "RunStore",
    "StepRecord",
    "ToolAnswer",
    "ToolCall",
    "ToolSpec",
    "Turn",
    "Usage",
    "answers_owed",
    "briefing",
    "history_of",
    "instructions_for",
    "missing_tools",
    "outline",
    "provider_for",
    "run_agent",
    "take_turn",
]

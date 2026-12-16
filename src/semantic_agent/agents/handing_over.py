"""One job, and the agent that takes it over if the first one passes it on.

The ``matcher`` reads two ontologies and keeps its pairs once, at the end.
If it sees that the job is too large for that, it can hand it over to the
``large-matcher``, which works a part at a time (``Agent.hands_over_to`` in
``catalog.py``). It does so with the tool ``hand_over``, which ends its run
as ``finish`` does (``loop.py``).

``run_the_job`` starts the first run, and the second if there is a
hand-over. The result of the last run is the result of the job.

What holds for the second run:

* it has the same task, word for word, and the note of the first agent;
* it runs with the same model and effort, and with the usual limits of its
  own agent: what was given for the first run was meant for that;
* nobody is asked again. Whoever started the job was told beforehand that it
  can be handed over, and what that may take (``what_it_may_hand_over``), and
  can forbid it for a run (``--no-hand-over``).

Each run has its own record, and each record names the other.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from semantic_agent.agents.catalog import AGENTS, missing_tools, tools_given_to
from semantic_agent.agents.describe import (
    AgentError,
    limits_of_the_run,
    time_in_words,
    what_it_may_ask,
    who_else_judges,
)
from semantic_agent.agents.loop import run_agent

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Callable

    from semantic_agent.agents.catalog import Agent
    from semantic_agent.agents.loop import Limits
    from semantic_agent.agents.provider import Provider
    from semantic_agent.agents.record import Run, StepRecord
    from semantic_agent.settings import AgentsConfig, ModelConfig
    from semantic_agent.switches import Switches
    from semantic_agent.tools import ToolRegistry
    from semantic_agent.workspace import Workspace

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)


def who_takes_over(agent: Agent, registry: ToolRegistry, switches: Switches) -> Agent | None:
    """Return the agent that ``agent`` can hand its job over to here; None if there is none.

    That is the one it names, if the project's switches leave it on and its
    tools are built.
    """

    if not agent.hands_over_to:
        return None
    other = AGENTS[agent.hands_over_to]
    if not switches.agent_is_on(other.name):
        log.debug("%s cannot hand over: the agent %s is switched off", agent.name, other.name)
        return None
    return None if missing_tools(other, registry) else other


def what_it_may_hand_over(other: Agent | None, settings: AgentsConfig) -> str:
    """Say before a run that the job may be handed over, and what that may take; "" if not."""

    if other is None:
        return ""
    limits = limits_of_the_run(other, settings, None, None)
    asks = what_it_may_ask(other, settings)
    return (
        f"It may hand the job over to the {other.name}: at most {limits.max_steps} steps and "
        f"{time_in_words(limits.max_seconds)} more. {asks}".rstrip()
    )


def must_hand_over(agent: Agent, named: str) -> None:
    """Refuse to forbid the hand-over of an agent that never hands over.

    ``named`` is the option or argument that would forbid it.

    Raises:
        AgentError: if the agent does not hand over.
    """

    if not agent.hands_over_to:
        msg = f"{named} is for the matcher only: '{agent.name}' hands no job over"
        raise AgentError(msg)


def who_else_judges_the_job(
    agent: Agent,
    takes_over: Agent | None,
    registry: ToolRegistry,
    switches: Switches,
    workspace: Workspace,
    model: tuple[str, ModelConfig],
) -> str:
    """Name the model that a job asks for judgments, if it is another than ``model``; else "".

    The agent that may take the job over is counted in: it runs with the same
    model, and nobody is asked again before it starts.
    """

    tools = [tool.name for tool in tools_given_to(agent, registry, switches).all()]
    if takes_over is not None:
        tools += [tool.name for tool in tools_given_to(takes_over, registry, switches).all()]
    return who_else_judges(workspace, model, tools)


def run_the_job(
    agent: Agent,
    goal: str,
    new_provider: Callable[[], Provider],
    registry: ToolRegistry,
    workspace: Workspace,
    *,
    limits: Limits,
    switches: Switches,
    on_step: Callable[[StepRecord], None] | None = None,
    show: Callable[[str], None] | None = None,
    notes: bool = True,
    takes_over: Agent | None = None,
    model: tuple[str, ModelConfig] | None = None,
) -> Run:
    """Run an agent on a goal, and the one that takes over if it hands the job over.

    ``new_provider`` makes the way to the model, for each run anew.
    ``takes_over`` is the agent it may hand over to (``who_takes_over``);
    None: it may not, and is not told of it. ``show`` is given the lines that
    say that the job was handed over. ``notes`` is for the first run; the
    other keeps its notes as usual. ``model`` is the model of both runs, its
    name and what it is: it makes their judgments too, unless the settings
    name another for that.

    Returns:
        The record of the last run: the one whose result is that of the job.
    """

    first = run_agent(
        agent,
        goal,
        new_provider(),
        registry,
        workspace,
        limits=limits,
        on_step=on_step,
        switches=switches,
        notes=notes,
        takes_over=takes_over,
        model=model,
    )
    if first.outcome != "handed over" or takes_over is None:
        return first

    its_limits = limits_of_the_run(takes_over, workspace.settings.agents, None, None)
    if show is not None:
        show("")
        show(f"The {agent.name} hands the job over to the {takes_over.name}: {first.problem}")
        show(
            f"Running {takes_over.name} with the same model: at most {its_limits.max_steps} steps "
            f"and {time_in_words(its_limits.max_seconds)}. The first run was {first.id}."
        )
        show("")
    return run_agent(
        takes_over,
        goal,
        new_provider(),
        registry,
        workspace,
        limits=its_limits,
        on_step=on_step,
        switches=switches,
        handed_over_by=first,
        model=model,
    )

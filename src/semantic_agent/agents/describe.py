"""What is said about the agents and about a run: the texts, written once.

Three terminal commands and three tools say the same things:

=====================  ===============  ==============================
What                   Command          Tool
=====================  ===============  ==============================
the agents             ``agent list``   ``list_agents``
one agent              ``agent show``   ``show_agent``
running a specialist   ``agent run``    ``run_agent``
=====================  ===============  ==============================

A command prints for a person at the terminal, also outside any project; a
tool answers a model in a chat. So that the two cannot come to say
different things, every text is written here, and both call these
functions (``cli_agent.py``, ``tools/agent_tools.py``). A project can switch
tools and agents off (see ``switches.py``); a function that is given the
project's switches says so in its text:

* ``agents_as_text``    the list of agents
* ``agent_as_text``     what a model is told when it runs as one agent
* ``agent_called``      find an agent by its name
* ``agent_to_run``      the same, for an agent that is to be run on a goal
* ``agent_must_be_on``  refuse an agent that the project's switches turn off
* ``model_to_run``      the model a run uses, with the effort it was given for this run
* ``limits_of_the_run`` how many steps and seconds a run may take
* ``what_it_may_ask``   that a run asks a model for judgments too, said before it begins
* ``model_that_judges`` the model a run or a chat asks for judgments
* ``who_else_judges``   the line that names it, if it is another than the run's own
* ``model_in_words``    that model as a run names it before anything is sent
* ``step_as_lines``     one step of a run, as it is shown while the run goes on
* ``outcome_as_lines``  how a run ended: its result and what it used
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING

from semantic_agent.agents.catalog import AGENTS, is_built, missing_tools
from semantic_agent.agents.context import instructions_for
from semantic_agent.agents.loop import FINISH, GIVE_UP, HAND_OVER, Limits
from semantic_agent.errors import SemanticAgentError

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Iterable

    from semantic_agent.agents.catalog import Agent
    from semantic_agent.agents.record import Run, StepRecord
    from semantic_agent.settings import AgentsConfig, ModelConfig
    from semantic_agent.switches import Switches
    from semantic_agent.tools import ToolRegistry
    from semantic_agent.workspace import Workspace


log = logging.getLogger(__name__)


class AgentError(SemanticAgentError):
    """An agent was named that does not exist, or that cannot be run."""


# What is said of an agent whose tools are all there, and which is itself
# still to be written (``is_built`` in catalog.py).
_NOT_BUILT = (
    "It is not built yet: its tools are there; what it hands in, and the check of that, "
    "are not written."
)


def agents_as_text(registry: ToolRegistry, switches: Switches | None = None) -> str:
    """List the agents: their name, whether they can run yet, and what they do.

    ``switches`` are those of the project, where there is one: an agent
    that they turn off is listed as "switched off".
    """

    width = max(len(name) for name in AGENTS)
    lines = []
    for name, agent in AGENTS.items():
        missing = missing_tools(agent, registry)
        if switches is not None and not switches.agent_is_on(name):
            state = "switched off"
        elif missing:
            state = f"waits for {len(missing)} tools"
        elif not is_built(agent):
            state = "not built yet"
        elif agent.chat_only:
            state = "ready, in chat"
        else:
            state = "ready"
        lines.append(f"{name:<{width}}  {state:<19}  {agent.description}")
    return "\n".join(lines)


def agent_as_text(
    agent: Agent,
    registry: ToolRegistry,
    briefing: str | None = None,
    switches: Switches | None = None,
) -> str:
    """Write what a model is told when it runs as this agent.

    That is its instructions, the tools it may use, and the shape of the
    result it hands in. ``briefing`` is what it is told about the project
    in front of its goal; it is added at the end if it is given.
    ``switches`` are those of the project, where there is one: a tool that
    they turn off is marked, because the agent is not given it there.
    """

    missing = missing_tools(agent, registry)

    lines = [f"{agent.name}: {agent.description}", "", "Tools:"]
    if switches is not None and not switches.agent_is_on(agent.name):
        lines.insert(1, "It is switched off in this project.")
    if not missing and not is_built(agent):
        lines.insert(1, _NOT_BUILT)
    for tool_name in agent.tools:
        if tool_name in missing:
            mark = "  (not built yet)"
        elif switches is not None and not switches.tool_is_on(tool_name):
            mark = "  (switched off in this project)"
        else:
            mark = ""
        lines.append(f"  {tool_name}{mark}")
    if agent.chat_only:
        # An agent for chats hands in no result: the conversation is what it gives.
        instructions = instructions_for(agent.name, ending="chat")
    else:
        instructions = instructions_for(agent.name, notes=agent.takes_notes)
        lines.append(f"  {FINISH}  (hands in the result)")
        lines.append(f"  {GIVE_UP}  (ends without a result)")
        if agent.hands_over_to:
            lines.append(f"  {HAND_OVER}  (passes the job on to the {agent.hands_over_to})")
        lines.append("")
        lines.append("Result (the arguments of finish):")
        lines.append(json.dumps(agent.result.model_json_schema(), indent=2, ensure_ascii=False))
    lines += ["", "Instructions:", "", instructions]

    if briefing is not None:
        lines += ["", "Briefing on the workspace (sent in front of the goal):", "", briefing]
    return "\n".join(lines)


def agent_called(name: str) -> Agent:
    """Return the agent called ``name``.

    Raises:
        AgentError: if there is none of that name. The error names those there are.
    """

    agent = AGENTS.get(name)
    if agent is None:
        msg = f"there is no agent called '{name}'; agents: " + ", ".join(AGENTS)
        raise AgentError(msg)
    return agent


def agent_must_be_on(agent: Agent, switches: Switches) -> None:
    """Make sure that the project's switches leave ``agent`` on.

    Everything that starts an agent asks here first: a chat, the -p mode,
    ``agent run`` and the tool ``run_agent``.

    Raises:
        AgentError: if the agent is switched off. The error names the file
            that says so, and what to do.
    """

    if switches.agent_is_on(agent.name):
        return
    where = switches.where_off("agents", agent.name)
    # A refusal says which rule refused: here, which file.
    log.debug("not started: the agent %s is switched off in %s", agent.name, where)
    raise AgentError(
        f"agent '{agent.name}' is switched off in {where}. Turn its line to \"on\" there, "
        "or use another profile; 'semantic-agent switches' shows what is on and off",
        for_a_model=(
            f"the agent '{agent.name}' is switched off in this project; "
            "only the user can switch it on"
        ),
    )


def model_to_run(
    workspace: Workspace, model: str | None, effort: str | None, *, word: str
) -> tuple[str, ModelConfig]:
    """Return the model a piece of work uses: its name, and what it is, as it is used.

    ``model`` names one of the project's models, as ``NAME`` or as
    ``NAME:MODEL-ID`` (see ``Workspace.model``), or is None for the one the
    settings name for agents. ``effort`` is how hard the model is to think
    this time, or None for the level of its own table. ``word`` is how the
    caller names the effort in a message: ``--effort`` for a command,
    ``effort`` for a tool, or the line of the settings it came from.

    The same for a run of an agent (``agent run``, ``run_agent``), for a
    chat started with an effort, and for a judgment (``the_judge`` in
    ``tools/alignment_tools.py``).

    Raises:
        ManifestError: if the project has no model of that name, or has
            several and none is chosen.
        AgentError: if the model has no such setting, or does not take
            that level.
    """

    name, config = workspace.model(model)
    return name, with_effort(name, config, effort, word=word)


def with_effort(name: str, config: ModelConfig, effort: str | None, *, word: str) -> ModelConfig:
    """Return the model ``config``, called ``name``, as it is with another effort.

    ``effort`` and ``word`` are those of ``model_to_run``. Without an effort
    the model is returned as it is.

    Raises:
        AgentError: if the model has no such setting, or does not take
            that level.
    """

    if effort is None:
        return config

    # The levels this model takes (see ``ModelConfig.efforts``).
    levels = config.efforts
    if not levels:
        msg = f"{word} cannot be set for a model of a ChatGPT plan; the model '{name}' is one"
        log.debug("not started: %s", msg)
        raise AgentError(msg)
    if effort not in levels:
        msg = f"{word} is one of: {', '.join(levels)}; '{effort}' is not a level of '{name}'"
        log.debug("not started: %s", msg)
        raise AgentError(msg)

    log.debug(
        "the model '%s' is used with effort %s this time, in place of %s",
        name,
        effort,
        config.effort or "its own default",
    )
    # (`model_copy(update=...)` makes a copy with one value replaced.)
    return config.model_copy(update={"effort": effort})


def model_that_judges(
    workspace: Workspace, in_use: tuple[str, ModelConfig] | None
) -> tuple[str, ModelConfig]:
    """Return the model that is asked for judgments, where the call itself names none.

    It is the one the settings name for judgments (``judge_model``); else
    ``in_use``, the model of the run or the chat that asks, with the effort
    it was given there; else, where no run asks, the model of agents.

    So what ``--model`` names for a run gets its judgments too. A person who
    runs an agent on a server of their own does not send a question to
    another service without having written that into the settings.

    Raises:
        ManifestError: if the project has no model of the name in the
            settings, or has several and none is chosen.
    """

    named = workspace.settings.agents.judge_model
    if named is None and in_use is not None:
        return in_use
    return workspace.model(named)


# The tools that ask a model for judgments. An agent that has none of them
# asks nobody but its own model.
_ASK_FOR_JUDGMENTS = frozenset(
    {
        "judge_candidates",
        "judge_pairs",
        "judge_subsumption",
        "judge_new_concept",
        "propose_subsumptions",
        "match_ontologies",
    }
)


def who_else_judges(
    workspace: Workspace, in_use: tuple[str, ModelConfig], tools: Iterable[str]
) -> str:
    """Name the model that is asked for judgments, if it is another than ``in_use``.

    ``in_use`` is the model of the run or the chat, and ``tools`` are the
    names of the tools it has. The line is shown before anything is sent: it
    says where else the project's data goes. "" if none of the tools asks
    for a judgment, or if the same model is asked.
    """

    from semantic_agent.workspace import ManifestError

    if _ASK_FOR_JUDGMENTS.isdisjoint(tools):
        return ""
    try:
        name, config = model_that_judges(workspace, in_use)
    except ManifestError as error:
        # The settings name a model that is not declared. Whoever asks for a
        # judgment is told so; a run that asks for none goes on as before.
        log.debug("the model that would judge cannot be named: %s", error)
        return ""
    _, its_own = in_use
    # (The name alone does not tell: two tables can lead to one model, and
    # "claude:MODEL-ID" is another model under the same name.)
    if (config.provider, config.base_url, config.model) == (
        its_own.provider,
        its_own.base_url,
        its_own.model,
    ):
        return ""
    in_words = model_in_words(name, config, workspace.settings.agents.judge_effort)
    log.debug("judgments go to another model than the run's own: %s", in_words)
    return f"Second opinions: {in_words}."


def model_in_words(name: str, config: ModelConfig, effort: str | None) -> str:
    """Name the model of a run before anything is sent: ``'claude' (claude-..., at Anthropic)``.

    ``effort`` is the effort the run was given, if it was given one: then
    it is named too, ``..., effort high``.
    """

    text = f"'{name}' ({config.model}, at {config.location})"
    if effort is not None:
        text += f", effort {effort}"
    return text


def limits_of_the_run(
    agent: Agent, settings: AgentsConfig, max_steps: int | None, max_seconds: float | None
) -> Limits:
    """Return how many steps and seconds a run of ``agent`` may take.

    What this run was given comes first; then what is usual for the agent,
    if it has limits of its own (``Agent.usual_limits``); then the settings.
    """

    steps, seconds = agent.usual_limits or (settings.max_steps, settings.max_seconds)
    return Limits(max_steps=max_steps or steps, max_seconds=max_seconds or seconds)


def time_in_words(seconds: float) -> str:
    """Write a time as a person says it: ``6 hours``, ``90 minutes``, ``45 seconds``."""

    for length, word in ((3600, "hour"), (60, "minute")):
        # (Only where nothing is left over: 5400 seconds are 90 minutes.)
        if seconds >= length and seconds % length == 0:
            count = int(seconds // length)
            return f"{count} {word}" if count == 1 else f"{count} {word}s"
    return f"{seconds:g} seconds"


def must_take_notes(agent: Agent, named: str) -> None:
    """Refuse to switch off the notes of an agent that keeps none.

    ``named`` is the option or argument that would do it.

    Raises:
        AgentError: if the agent takes no notes.
    """

    if not agent.takes_notes:
        msg = f"{named} is for the large-matcher only: '{agent.name}' keeps no notes"
        raise AgentError(msg)


def what_it_may_ask(agent: Agent, settings: AgentsConfig) -> str:
    """Say before a run that the agent asks a second model too, and how often; "" if it does not.

    It is said where the user sees what the run may cost: its own steps are
    not all of it.
    """

    if "match_ontologies" not in agent.tools:
        return ""
    return (
        f"Beside its own steps it asks the model for judgments, at most "
        f"{settings.max_judgments} new requests in each call of a matching tool."
    )


def agent_to_run(name: str, registry: ToolRegistry, switches: Switches | None = None) -> Agent:
    """Return the agent called ``name``, if it can be run on a goal.

    ``switches`` are those of the project the agent is to run in.

    Raises:
        AgentError: if there is no such agent, if it is the agent of a chat
            (which is talked with, and hands in no result), if the project
            switches it off, if it waits for tools that are not built yet, or
            if it is not built yet itself.
    """

    agent = agent_called(name)
    if agent.chat_only:
        # A person starts a chat with a command. A model that reads this is
        # itself the agent of a chat, and is told to name a specialist.
        raise AgentError(
            f"agent '{agent.name}' talks with you instead; start it with 'semantic-agent chat'",
            for_a_model=(
                f"'{agent.name}' is the agent of a chat, which you are; "
                "name a specialist, see list_agents"
            ),
        )
    if switches is not None:
        agent_must_be_on(agent, switches)
    missing = missing_tools(agent, registry)
    if missing:
        msg = f"agent '{agent.name}' cannot run yet; it waits for these tools: {', '.join(missing)}"
        raise AgentError(msg)
    if not is_built(agent):
        msg = f"agent '{agent.name}' cannot run yet. {_NOT_BUILT}"
        raise AgentError(msg)
    return agent


def step_as_lines(number: int, step: StepRecord) -> list[str]:
    """Write one step of a run as it is shown while the run goes on: a line or two."""

    lines = []
    if step.reply:
        lines.append(f"{number:>3}  says: {_one_line(step.reply, 100)}")
    for call in step.calls:
        arguments = _one_line(json.dumps(call.arguments, ensure_ascii=False), 70)
        if call.ok is None:
            mark = ""  # finish or give_up: checked afterwards
        else:
            mark = "  ok" if call.ok else "  failed"
        lines.append(f"{number:>3}  {call.name} {arguments}{mark}")
        if call.fault:
            # A bug in the program: the run goes on, and the traceback is shown.
            lines.append("     a fault of the program; its traceback:")
            lines.append("       " + call.fault.replace("\n", "\n       "))
    if not step.reply and not step.calls:
        lines.append(f"{number:>3}  (no words and no tool calls; stop: {step.stop})")
    return lines


def outcome_as_lines(run: Run, to_read_it_again: str) -> list[str]:
    """Write how a run ended, its result, what it used, and how to read it again.

    ``to_read_it_again`` is what follows "To read it again: " in the last
    line: a command for a person, a tool for a model.
    """

    if run.outcome == "finished":
        lines = ["Finished."]
    elif run.outcome == "handed over":
        lines = [f"Handed over to the {run.handed_over_to}. {run.problem}"]
    else:
        lines = [f"Ended: {run.outcome}. {run.problem}".rstrip()]

    # The result, one field after the other.
    for key, value in (run.result or {}).items():
        if isinstance(value, list):
            lines.append(f"{key}:")
            lines += [f"  - {item}" for item in value]
        else:
            lines.append(f"{key}: {value}")
    # What the program counted about the run, after what the agent said.
    lines += run.notes
    if run.files:
        lines.append("Its files: " + ", ".join(run.files))
    if run.handed_over_by:
        lines.append(f"It took the job over from run {run.handed_over_by}.")

    input_tokens, output_tokens, cached_tokens = run.tokens()
    lines.append("")
    lines.append(
        f"Run {run.id}: {len(run.steps)} steps; tokens: {input_tokens} in "
        f"({cached_tokens} of them cached), {output_tokens} out."
    )
    lines.append(f"To read it again: {to_read_it_again}")
    return lines


def _one_line(text: str, limit: int) -> str:
    """Squeeze ``text`` onto one line and shorten it to ``limit`` characters."""

    squeezed = " ".join(text.split())
    return squeezed if len(squeezed) <= limit else squeezed[: limit - 1] + "…"

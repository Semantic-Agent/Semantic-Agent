"""Tools about the agents: which there are, what one is told, and running a specialist.

An agent is a language model that works with tools until a task is done
(see the ``agents/`` folder). The assistant of a chat is one; the others
are specialists, each for one kind of task. Three tools:

* ``list_agents``  the agents, and whether each can run yet
* ``show_agent``   what a model is told when it runs as one agent
* ``run_agent``    run a specialist on a goal, and give back how it ended

The first two only look. ``run_agent`` sends the project's data to a model
and costs money, or uses the user's plan: that reaches outside the project,
so its effect is "outside". For the assistant it is run only after the
user's yes in a chat, and not at all where nobody can be asked (see
``levels.py``). A specialist's own run is such a place, so one specialist
cannot start another.

The texts are those of the commands ``semantic-agent agent list``, ``agent
show`` and ``agent run``. They are written once, in ``agents/describe.py``,
and the commands and these tools both call them. (The three commands do not
run their tools, as other commands do: they also work outside a project,
and ``agent run`` ends with its own exit status.)

The ``agents`` package itself uses the tools (the loop runs them), so it is
imported inside the functions here, not at the top of the file: at the top
the two packages would each wait for the other.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import Field

from semantic_agent.tools.registry import Arguments, Question, Tool, ToolContext

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from semantic_agent.agents.catalog import Agent
    from semantic_agent.agents.loop import Limits
    from semantic_agent.agents.record import StepRecord
    from semantic_agent.settings import ModelConfig
    from semantic_agent.switches import Switches

# ---------------------------------------------------------------------------
# list_agents and show_agent
# ---------------------------------------------------------------------------


class ListAgentsArguments(Arguments):
    """``list_agents`` takes no arguments."""


def list_agents(context: ToolContext, arguments: ListAgentsArguments) -> str:
    """List the agents: their name, whether they can run yet, and what they do.

    An agent that the project's switches turn off is listed as "switched
    off" (see ``switches.py``).
    """

    from semantic_agent.agents.describe import agents_as_text
    from semantic_agent.switches import switches_of
    from semantic_agent.tools import default_registry

    return agents_as_text(default_registry(), switches_of(context.workspace))


class ShowAgentArguments(Arguments):
    agent: str = Field(description="The name of an agent, such as explorer. See list_agents.")
    briefing: bool = Field(
        default=False,
        description=(
            "Also give the briefing on the project that goes in front of the agent's goal."
        ),
    )


def show_agent(context: ToolContext, arguments: ShowAgentArguments) -> str:
    """Write what a model is told when it runs as this agent.

    Raises:
        AgentError: if there is no agent of that name.
    """

    from semantic_agent.agents.context import briefing
    from semantic_agent.agents.describe import agent_as_text, agent_called
    from semantic_agent.switches import switches_of
    from semantic_agent.tools import default_registry

    agent = agent_called(arguments.agent)
    text = briefing(context.workspace) if arguments.briefing else None
    # A tool that the project switches off is marked: the agent is not given it here.
    return agent_as_text(agent, default_registry(), text, switches_of(context.workspace))


# ---------------------------------------------------------------------------
# run_agent
# ---------------------------------------------------------------------------


class RunAgentArguments(Arguments):
    agent: str = Field(description="The name of a specialist, such as explorer. See list_agents.")
    goal: str = Field(
        description=(
            "What the specialist should do, in plain words. It reads nothing of your "
            "conversation: say here everything it needs to know."
        )
    )
    model: str | None = Field(
        default=None,
        description=(
            "The name of one of the project's models, or NAME:MODEL-ID for another model "
            "that is reached the same way. Leave out for the model the "
            "settings name for agents."
        ),
    )
    effort: str | None = Field(
        default=None,
        description=(
            "How hard the model thinks, for this run: one of the levels the model takes, "
            "such as low, medium or high. Leave out for the level of the model's table."
        ),
    )
    max_steps: int | None = Field(
        default=None,
        ge=1,
        description="At most this many steps. Leave out for the usual limit.",
    )
    max_seconds: float | None = Field(
        default=None,
        ge=1,
        description="At most this many seconds. Leave out for the usual limit.",
    )
    no_notes: bool = Field(
        default=False,
        description=(
            "For the large-matcher: true to keep no notes in this run, and not to check at the "
            "end what is missing."
        ),
    )
    no_hand_over: bool = Field(
        default=False,
        description=(
            "For the matcher: true to forbid it to hand the job over to the large-matcher, as it "
            "does where it finds the ontologies too large for itself."
        ),
    )


def run_agent_tool(context: ToolContext, arguments: RunAgentArguments) -> str:
    """Run a specialist on a goal with a real model, and give back how it ended.

    While it runs, each step is shown to whoever is watching, as ``agent
    run`` prints it. The run is kept in the project's runs folder, with a
    record of its own.

    Returns:
        How the run ended, its result, what it used, and how to read it
        again. That is the text also when the specialist did not finish
        with a result: the tool has done what it was asked, it ran the agent.

    Raises:
        AgentError, ManifestError: if the agent cannot be run, or the
            project has no such model.
        KeyboardInterrupt: for a model, if the person stopped the run with
            Ctrl-C. The specialist's record says "stopped", and the turn in
            which the assistant called this tool is stopped too.
    """

    from semantic_agent.agents import providers
    from semantic_agent.agents.catalog import switches_in_words
    from semantic_agent.agents.describe import model_in_words, outcome_as_lines, step_as_lines
    from semantic_agent.agents.handing_over import run_the_job, who_else_judges_the_job
    from semantic_agent.tools import default_registry

    workspace = context.workspace
    agent, model_name, config, limits, switches, takes_over = _what_would_run(context, arguments)

    # Say where the project's data is about to be sent, before anything is sent.
    context.show_line(
        f"Running {agent.name} with model {model_in_words(model_name, config, arguments.effort)}."
    )
    in_use = (model_name, config)
    judges = who_else_judges_the_job(
        agent, takes_over, default_registry(), switches, workspace, in_use
    )
    if judges:
        context.show_line(judges)
    switched = switches_in_words(agent, default_registry(), switches)
    if switched:
        context.show_line(f"Switches: {switched}")
    context.show_line("")
    steps = 0

    def show_step(step: StepRecord) -> None:
        nonlocal steps  # the count lives in the function around this one
        steps += 1
        for line in step_as_lines(steps, step):
            context.show_line(line)

    def show(line: str) -> None:
        nonlocal steps
        steps = 0  # the steps of the run that takes over are counted from 1 again
        context.show_line(line)

    record = run_the_job(
        agent,
        arguments.goal,
        # (Looked up on the module, so that a test can put a scripted model there.)
        lambda: providers.provider_for(config, report=context.show_line),
        default_registry(),
        workspace,
        limits=limits,
        switches=switches,
        on_step=show_step,
        show=show,
        notes=not arguments.no_notes,
        takes_over=takes_over,
        model=in_use,
    )
    context.show_line("")

    if record.outcome == "stopped" and not context.read_by_a_person:
        # The person pressed Ctrl-C while the specialist worked. That stops
        # the assistant's turn as well: the loop takes it from here.
        raise KeyboardInterrupt

    again = context.words(
        for_a_person=f"semantic-agent run show {record.id}",
        for_a_model=f"show_run with run {record.id}",
    )
    return "\n".join(outcome_as_lines(record, again))


def _to_run(context: ToolContext, arguments: RunAgentArguments) -> Question:
    """Say what would be run, with which model and how long at most, as a question for the user.

    The user is shown the goal whole: it is everything the specialist is
    told, and with the model and the limits it is what they say yes to.

    Raises:
        AgentError, ManifestError: if the run cannot be started. Then the
            user is not asked, and the model reads the error.
    """

    from semantic_agent.agents.describe import model_in_words, what_it_may_ask
    from semantic_agent.agents.handing_over import what_it_may_hand_over, who_else_judges_the_job
    from semantic_agent.tools import default_registry

    agent, model_name, config, limits, switches, takes_over = _what_would_run(context, arguments)
    settings = context.workspace.settings.agents
    judges = who_else_judges_the_job(
        agent, takes_over, default_registry(), switches, context.workspace, (model_name, config)
    )
    more = [judges, what_it_may_ask(agent, settings), what_it_may_hand_over(takes_over, settings)]
    not_run = f"the agent '{agent.name}' was not run."
    return Question(
        shown=arguments.goal,
        line=(
            f"The assistant asks to run the agent '{agent.name}' with the model "
            f"{model_in_words(model_name, config, arguments.effort)}: up to "
            f"{limits.max_steps} steps and {limits.max_seconds:g} seconds."
            + "".join(f" {one}" for one in more if one)
        ),
        not_done=not_run,
        undecided=not_run,
        subject=agent.name,
    )


def _what_would_run(
    context: ToolContext, arguments: RunAgentArguments
) -> tuple[Agent, str, ModelConfig, Limits, Switches, Agent | None]:
    """Return the agent, the model with its name, and the limits of the run that is asked for.

    After them come the project's switches, as they were read to find out
    whether the agent is on: the run takes its tools by them. The last is the
    agent that the job may be handed over to; None if it may not.

    Everything that keeps a run from starting is found here, before the
    user is asked and before anything is sent.

    Raises:
        AgentError: if there is no such agent, if it cannot be run on a
            goal, or if the project's switches turn it off.
        SwitchesError: if a file of switches has a mistake, or the profile
            that is named is not there.
        ManifestError: if the project has no model of that name, or has
            several and none is chosen.
        AgentError: also if the model does not take the effort that is asked for.
    """

    from semantic_agent.agents.describe import (
        agent_to_run,
        limits_of_the_run,
        model_to_run,
        must_take_notes,
    )
    from semantic_agent.agents.handing_over import must_hand_over, who_takes_over
    from semantic_agent.switches import switches_of
    from semantic_agent.tools import default_registry

    workspace = context.workspace
    switches = switches_of(workspace)
    agent = agent_to_run(arguments.agent, default_registry(), switches)
    # The model, with the effort this run was given, if it was given one.
    model_name, config = model_to_run(workspace, arguments.model, arguments.effort, word="effort")
    settings = workspace.settings.agents
    if arguments.no_notes:
        must_take_notes(agent, "no_notes")
    takes_over = None
    if arguments.no_hand_over:
        must_hand_over(agent, "no_hand_over")
    else:
        takes_over = who_takes_over(agent, default_registry(), switches)
    limits = limits_of_the_run(agent, settings, arguments.max_steps, arguments.max_seconds)
    return agent, model_name, config, limits, switches, takes_over


# ---------------------------------------------------------------------------
# The tools of this file
# ---------------------------------------------------------------------------

TOOLS = [
    Tool(
        name="list_agents",
        group="agents",
        effect="read",
        command="agent list",
        description=(
            "List the agents of this program. The answer has one line for each: its "
            "name, whether it can run ('ready'), is the agent of a chat ('ready, in "
            "chat') or waits for tools that are not built yet, and what it does. A "
            "specialist that is ready can be run on a goal with run_agent."
        ),
        parameters=ListAgentsArguments,
        handler=list_agents,
    ),
    Tool(
        name="show_agent",
        group="agents",
        effect="read",
        command="agent show",
        description=(
            "Give what a model is told when it runs as one agent: the tools it may "
            "use, the shape of the result it hands in, and its instructions. With "
            "briefing set to true, also what it is told about the project in front "
            "of its goal. Use it before run_agent, to see what a specialist can do "
            "and what its result will hold."
        ),
        parameters=ShowAgentArguments,
        handler=show_agent,
    ),
    Tool(
        name="run_agent",
        group="agents",
        # The project's data goes to a model, and the run costs something.
        effect="outside",
        command="agent run",
        description=(
            "Ask to run a specialist on a goal. A specialist is another model that "
            "works by itself with its own tools until it hands in a result; it costs "
            "money or uses the user's plan, so the user is asked first, and it is done "
            "only if they say yes. The specialist reads nothing of your conversation: "
            "write into the goal everything it needs. You may name a model and limits "
            "on steps and seconds; left out, the settings decide. The user is shown "
            "the goal, the model and the limits. The answer says how the run ended "
            "('Finished.' or 'Ended: ...'), its result field by field, how many steps "
            "and tokens it used, and its id, with which show_run gives every step. "
            "Use it for a task a specialist is made for, when the user wants it; see "
            "list_agents for which there are."
        ),
        parameters=RunAgentArguments,
        handler=run_agent_tool,
        question=_to_run,
    ),
]

"""The ``semantic-agent agent ...`` and ``semantic-agent run ...`` commands.

An agent is a language model working with the tools until a task is done
(see the ``agents/`` folder). These commands show which agents exist, what
a model is told, and what past runs did::

    semantic-agent agent list            the agents, and whether they can run yet
    semantic-agent agent show NAME       what a model is told when it runs as this agent
    semantic-agent agent run NAME GOAL   run an agent on a goal, with a real model
    semantic-agent run list              the runs kept in the workspace
    semantic-agent run show ID           one run, step by step

The model is one of those declared in a models file; which one is said in
the table [agents] of a settings file, or with --model. Without any, agents
use Claude through Anthropic.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated

import typer

from semantic_agent.agents import (
    briefing,
    provider_for,
)
from semantic_agent.agents.catalog import switches_in_words
from semantic_agent.agents.describe import (
    agent_as_text,
    agent_called,
    agent_to_run,
    agents_as_text,
    limits_of_the_run,
    model_in_words,
    model_to_run,
    must_take_notes,
    outcome_as_lines,
    step_as_lines,
    time_in_words,
    what_it_may_ask,
)
from semantic_agent.agents.handing_over import (
    must_hand_over,
    run_the_job,
    what_it_may_hand_over,
    who_else_judges_the_job,
    who_takes_over,
)
from semantic_agent.cli_common import (
    ProfileOfTheRun,
    ProjectDir,
    fail,
    load_workspace,
    project_option,
    run_tool,
)
from semantic_agent.errors import SemanticAgentError
from semantic_agent.switches import switches_of
from semantic_agent.tools import default_registry

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from pathlib import Path

    from semantic_agent.agents import Agent, Run, StepRecord

# The two groups of sub-commands. `cli.py` attaches them to the main application.
agent_app = typer.Typer(
    help="List the agents, see what a model is told, and run one.", no_args_is_help=True
)
run_app = typer.Typer(help="List and read the records of agent runs.", no_args_is_help=True)


# ---------------------------------------------------------------------------
# "semantic-agent agent ..." commands
# ---------------------------------------------------------------------------


@agent_app.command("list")
def agent_list() -> None:
    """List the agents: their name, whether they can run yet, and what they do."""

    # The text is written once, for this command and for the tool
    # list_agents (see agents/describe.py).
    typer.echo(agents_as_text(default_registry()))


@agent_app.command("show")
def agent_show(
    name: Annotated[str, typer.Argument(help="The name of an agent, such as explorer.")],
    with_briefing: Annotated[
        bool,
        typer.Option(
            "--briefing",
            help="Also print the briefing on the workspace that goes in front of the goal.",
        ),
    ] = False,
    workspace: ProjectDir = None,
) -> None:
    """Print what a model is told when it runs as this agent.

    That is its instructions, the tools it may use, and the shape of the
    result it hands in. With --briefing, also what it is told about the
    workspace.
    """

    agent = _agent_called(name)
    text = None
    if with_briefing:
        ws = load_workspace(workspace)
        try:
            text = briefing(ws)
        except SemanticAgentError as error:
            fail(str(error))

    # The text is written once, for this command and for the tool
    # show_agent (see agents/describe.py).
    typer.echo(agent_as_text(agent, default_registry(), text))


@agent_app.command("run")
def agent_run(
    name: Annotated[str, typer.Argument(help="The name of an agent, such as explorer.")],
    goal: Annotated[str, typer.Argument(help="What the agent should do, in plain words.")],
    model: Annotated[
        str | None,
        typer.Option(
            "--model",
            help="One of the declared models, by name; or NAME:MODEL-ID for another "
            "model that is reached the same way, such as claude:claude-haiku-5-5.",
        ),
    ] = None,
    effort: Annotated[
        str | None,
        typer.Option(
            "--effort",
            metavar="LEVEL",
            help="How hard the model thinks, for this run: one of the levels the model "
            "takes, such as low, medium or high. Without it: the level of the model's table.",
        ),
    ] = None,
    max_steps: Annotated[
        int | None, typer.Option("--max-steps", min=1, help="At most this many steps.")
    ] = None,
    max_seconds: Annotated[
        float | None, typer.Option("--max-seconds", min=1, help="At most this many seconds.")
    ] = None,
    no_notes: Annotated[
        bool,
        typer.Option(
            "--no-notes",
            help="For the large-matcher: keep no notes in this run, and do not check at the "
            "end what is missing.",
        ),
    ] = False,
    no_hand_over: Annotated[
        bool,
        typer.Option(
            "--no-hand-over",
            help="For the matcher: do not let it hand the job over to the large-matcher. "
            "Without it, it does so where it finds the ontologies too large for itself.",
        ),
    ] = False,
    profile: ProfileOfTheRun = None,
    workspace: ProjectDir = None,
) -> None:
    """Run an agent on a goal, with a real model, and print each step as it happens.

    The run is kept in the workspace's runs/ folder; "run show ID" prints it
    again later. The exit code is 0 if the agent finished with a result
    that passed its check, and 1 otherwise.

    The matcher can hand a job that is too large for it over to the
    large-matcher, which then runs on the same goal with the same model; a
    line says so before the run. --no-hand-over forbids it.

    The agent has the tools that the project's switches leave on (see
    'semantic-agent switches'); --profile names a profile for this run only.
    """

    ws = load_workspace(workspace, profile=profile)
    try:
        # Which tools and agents the project leaves on (see switches.py).
        switches = switches_of(ws)
        # Which agents can be run, and the words for those that cannot, are
        # the same for this command and for the tool run_agent.
        agent = agent_to_run(name, default_registry(), switches)
        # The model, with the effort this run was given, if it was given
        # one. A level the model does not take is refused here.
        model_name, config = model_to_run(ws, model, effort, word="--effort")
        if no_notes:
            must_take_notes(agent, "--no-notes")
        if no_hand_over:
            must_hand_over(agent, "--no-hand-over")
        takes_over = None if no_hand_over else who_takes_over(agent, default_registry(), switches)
    except SemanticAgentError as error:
        fail(str(error))

    # Say where the workspace's data is about to be sent, before anything is sent.
    typer.echo(f"Running {agent.name} with model {model_in_words(model_name, config, effort)}.")
    in_use = (model_name, config)
    judges = who_else_judges_the_job(agent, takes_over, default_registry(), switches, ws, in_use)
    if judges:
        typer.echo(judges)
    limits = limits_of_the_run(agent, ws.settings.agents, max_steps, max_seconds)
    # What it may cost beside its own steps, and how long it may go on.
    asks = what_it_may_ask(agent, ws.settings.agents)
    if asks:
        typer.echo(
            f"At most {limits.max_steps} steps and {time_in_words(limits.max_seconds)}. {asks}"
        )
    hands_over = what_it_may_hand_over(takes_over, ws.settings.agents)
    if hands_over:
        typer.echo(f"{hands_over} --no-hand-over forbids it.")
    # Which profile is in use, and which of the agent's tools are off:
    # a run with a profile must not look like a run without one.
    switched = switches_in_words(agent, default_registry(), switches)
    if switched:
        typer.echo(f"Switches: {switched}")
    typer.echo("")

    counter = {"steps": 0}  # a dictionary, so that the function below can change it

    def show_step(step: StepRecord) -> None:
        counter["steps"] += 1
        _print_live_step(counter["steps"], step)

    def show(line: str) -> None:
        # The steps of the run that takes over are counted from 1 again.
        counter["steps"] = 0
        typer.echo(line)

    record = run_the_job(
        agent,
        goal,
        lambda: provider_for(config, report=typer.echo),
        default_registry(),
        ws,
        limits=limits,
        switches=switches,
        on_step=show_step,
        show=show,
        notes=not no_notes,
        takes_over=takes_over,
        model=in_use,
    )

    typer.echo("")
    _print_outcome(record, workspace)
    if record.outcome != "finished":
        raise typer.Exit(code=1)


# ---------------------------------------------------------------------------
# "semantic-agent run ..." commands
# ---------------------------------------------------------------------------


@run_app.command("list")
def run_list(workspace: ProjectDir = None) -> None:
    """List the runs kept in the workspace, oldest first."""

    ws = load_workspace(workspace)
    # The work is the tool's (see tools/run_tools.py).
    run_tool(ws, "list_runs")


@run_app.command("show")
def run_show(
    run_id: Annotated[str, typer.Argument(help="The id of a run, such as r-3f9a1c0b72.")],
    full: Annotated[
        bool, typer.Option("--full", help="Print long texts in full instead of shortened.")
    ] = False,
    workspace: ProjectDir = None,
) -> None:
    """Print one run: what the agent was asked, each step, and how it ended."""

    ws = load_workspace(workspace)
    # The work is the tool's (see tools/run_tools.py).
    run_tool(ws, "show_run", run=run_id, full=full)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _agent_called(name: str) -> Agent:
    """Return the agent called ``name``, or stop with a readable error."""

    try:
        return agent_called(name)
    except SemanticAgentError as error:
        fail(str(error))


def _print_live_step(number: int, step: StepRecord) -> None:
    """Print one step of a run as it happens, in a line or two."""

    for line in step_as_lines(number, step):
        typer.echo(line)


def _print_outcome(run: Run, project: Path | None) -> None:
    """Print how a run ended, its result, what it cost, and how to read it again."""

    # `project` is what --project named, if anything; the hint names it again.
    again = f"semantic-agent run show {run.id}{project_option(project)}"
    for line in outcome_as_lines(run, again):
        typer.echo(line)

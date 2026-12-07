"""The ``semantic-agent agent ...`` and ``semantic-agent run ...`` commands.

An agent is a language model working with the tools until a task is done
(see the ``agents/`` folder). These commands show which agents exist, what
a model is told, and what past runs did::

    semantic-agent agent list            the agents, and whether they can run yet
    semantic-agent agent show NAME       what a model is told when it runs as this agent
    semantic-agent agent run NAME GOAL   run an agent on a goal, with a real model
    semantic-agent run list              the runs kept in the workspace
    semantic-agent run show ID           one run, step by step

The model is chosen in the manifest's [models] and [agents] tables, or with
--model. Without any, agents use Claude through Anthropic.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Annotated

import typer

from semantic_agent.agents import (
    AGENTS,
    FINISH,
    GIVE_UP,
    Limits,
    RunError,
    RunStore,
    briefing,
    instructions_for,
    missing_tools,
    provider_for,
    run_agent,
)
from semantic_agent.cli_common import ProjectDir, fail, load_workspace, project_option
from semantic_agent.errors import SemanticAgentError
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

# How much of a long text `run show` prints, unless --full is given.
_SHORT = 400


# ---------------------------------------------------------------------------
# "semantic-agent agent ..." commands
# ---------------------------------------------------------------------------


@agent_app.command("list")
def agent_list() -> None:
    """List the agents: their name, whether they can run yet, and what they do."""

    registry = default_registry()
    width = max(len(name) for name in AGENTS)
    for name, agent in AGENTS.items():
        missing = missing_tools(agent, registry)
        if missing:
            state = f"waits for {len(missing)} tools"
        elif agent.chat_only:
            state = "ready, in chat"
        else:
            state = "ready"
        typer.echo(f"{name:<{width}}  {state:<19}  {agent.description}")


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
    registry = default_registry()
    missing = missing_tools(agent, registry)

    typer.echo(f"{agent.name}: {agent.description}")
    typer.echo("")
    typer.echo("Tools:")
    for tool_name in agent.tools:
        mark = "  (not built yet)" if tool_name in missing else ""
        typer.echo(f"  {tool_name}{mark}")
    if agent.chat_only:
        # An agent for chats hands in no result: the conversation is what it gives.
        instructions = instructions_for(agent.name, ending="chat")
    else:
        instructions = instructions_for(agent.name)
        typer.echo(f"  {FINISH}  (hands in the result)")
        typer.echo(f"  {GIVE_UP}  (ends without a result)")
        typer.echo("")
        typer.echo("Result (the arguments of finish):")
        typer.echo(json.dumps(agent.result.model_json_schema(), indent=2, ensure_ascii=False))
    typer.echo("")
    typer.echo("Instructions:")
    typer.echo("")
    typer.echo(instructions)

    if with_briefing:
        ws = load_workspace(workspace)
        try:
            text = briefing(ws)
        except SemanticAgentError as error:
            fail(str(error))
        typer.echo("")
        typer.echo("Briefing on the workspace (sent in front of the goal):")
        typer.echo("")
        typer.echo(text)


@agent_app.command("run")
def agent_run(
    name: Annotated[str, typer.Argument(help="The name of an agent, such as explorer.")],
    goal: Annotated[str, typer.Argument(help="What the agent should do, in plain words.")],
    model: Annotated[
        str | None,
        typer.Option("--model", help="One of the manifest's [models], by name."),
    ] = None,
    max_steps: Annotated[
        int | None, typer.Option("--max-steps", min=1, help="At most this many steps.")
    ] = None,
    max_seconds: Annotated[
        float | None, typer.Option("--max-seconds", min=1, help="At most this many seconds.")
    ] = None,
    workspace: ProjectDir = None,
) -> None:
    """Run an agent on a goal, with a real model, and print each step as it happens.

    The run is kept in the workspace's runs/ folder; "run show ID" prints it
    again later. The exit code is 0 if the agent finished with a result
    that passed its check, and 1 otherwise.
    """

    ws = load_workspace(workspace)
    agent = _agent_called(name)
    if agent.chat_only:
        fail(f"agent '{agent.name}' talks with you instead; start it with 'semantic-agent chat'")
    missing = missing_tools(agent, default_registry())
    if missing:
        fail(f"agent '{agent.name}' cannot run yet; it waits for these tools: {', '.join(missing)}")

    try:
        model_name, config = ws.model(model)
    except SemanticAgentError as error:
        fail(str(error))

    # Say where the workspace's data is about to be sent, before anything is sent.
    where = config.location
    typer.echo(f"Running {agent.name} with model '{model_name}' ({config.model}, at {where}).")
    typer.echo("")

    limits = Limits(
        max_steps=max_steps or ws.settings.agents.max_steps,
        max_seconds=max_seconds or ws.settings.agents.max_seconds,
    )
    counter = {"steps": 0}  # a dictionary, so that the function below can change it

    def show_step(step: StepRecord) -> None:
        counter["steps"] += 1
        _print_live_step(counter["steps"], step)

    record = run_agent(
        agent,
        goal,
        provider_for(config, report=typer.echo),
        default_registry(),
        ws,
        limits=limits,
        on_step=show_step,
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
    try:
        runs = RunStore(ws.runs_dir).all()
    except RunError as error:
        fail(str(error))

    for run in runs:
        started = run.started_at.strftime("%Y-%m-%d %H:%M")
        typer.echo(
            f"{run.id}  {started}  {run.agent:<9}  {run.outcome:<10}  "
            f"{len(run.steps):>2} steps  {_one_line(run.goal, 60)}"
        )
    if not runs:
        typer.echo("No runs.")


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
    try:
        run = RunStore(ws.runs_dir).get(run_id)
    except RunError as error:
        fail(str(error))

    _print_run_heading(run)
    for number, step in enumerate(run.steps, start=1):
        typer.echo("")
        _print_step(number, step, full)

    typer.echo("")
    typer.echo(f"Outcome: {run.outcome}")
    if run.problem:
        typer.echo(f"  {run.problem}")
    if run.result is not None:
        typer.echo(json.dumps(run.result, indent=2, ensure_ascii=False))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _agent_called(name: str) -> Agent:
    """Return the agent called ``name``, or stop with a readable error."""

    agent = AGENTS.get(name)
    if agent is None:
        fail(f"there is no agent called '{name}'; agents: " + ", ".join(AGENTS))
    return agent


def _print_live_step(number: int, step: StepRecord) -> None:
    """Print one step of a run as it happens, in a line or two."""

    if step.reply:
        typer.echo(f"{number:>3}  says: {_one_line(step.reply, 100)}")
    for call in step.calls:
        arguments = _one_line(json.dumps(call.arguments, ensure_ascii=False), 70)
        if call.ok is None:
            mark = ""  # finish or give_up: checked afterwards
        else:
            mark = "  ok" if call.ok else "  failed"
        typer.echo(f"{number:>3}  {call.name} {arguments}{mark}")
        if call.fault:
            # A bug in the program: the run goes on, and the traceback is shown.
            typer.echo("     a fault of the program; its traceback:")
            typer.echo("       " + call.fault.replace("\n", "\n       "))
    if not step.reply and not step.calls:
        typer.echo(f"{number:>3}  (no words and no tool calls; stop: {step.stop})")


def _print_outcome(run: Run, project: Path | None) -> None:
    """Print how a run ended, its result, what it cost, and how to read it again."""

    if run.outcome == "finished":
        typer.echo("Finished.")
    else:
        typer.echo(f"Ended: {run.outcome}. {run.problem}".rstrip())

    # The result, one field after the other.
    for key, value in (run.result or {}).items():
        if isinstance(value, list):
            typer.echo(f"{key}:")
            for item in value:
                typer.echo(f"  - {item}")
        else:
            typer.echo(f"{key}: {value}")

    input_tokens, output_tokens, cached_tokens = run.tokens()
    typer.echo("")
    typer.echo(
        f"Run {run.id}: {len(run.steps)} steps; tokens: {input_tokens} in "
        f"({cached_tokens} of them cached), {output_tokens} out."
    )
    # `project` is what --project named, if anything; the hint names it again.
    typer.echo(f"To read it again: semantic-agent run show {run.id}{project_option(project)}")


def _print_run_heading(run: Run) -> None:
    """Print the lines about a run as a whole."""

    input_tokens, output_tokens, cached_tokens = run.tokens()
    typer.echo(f"Run {run.id}  ({run.kind})")
    typer.echo(f"  agent:   {run.agent}")
    typer.echo(f"  model:   {run.model}")
    typer.echo(f"  goal:    {run.goal}")
    typer.echo(f"  started: {run.started_at.strftime('%Y-%m-%d %H:%M:%S')} UTC")
    typer.echo(
        f"  tokens:  {input_tokens} in ({cached_tokens} of them cached), {output_tokens} out"
    )


def _print_step(number: int, step: StepRecord, full: bool) -> None:
    """Print one step: what the model said, and each tool it called with the answer."""

    typer.echo(f"Step {number}  ({step.model}, {step.seconds:g} s, stop: {step.stop})")
    if step.sent:
        # What the model was sent in words. The end matters most: in a chat
        # it is what the person said, in a run it is the goal; what stands
        # in front of it is the briefing on the workspace.
        typer.echo("  sent: " + _shorten_start(step.sent, full).replace("\n", "\n        "))
    if step.reply:
        typer.echo("  says: " + _shorten(step.reply, full).replace("\n", "\n        "))
    for call in step.calls:
        arguments = json.dumps(call.arguments, ensure_ascii=False)
        typer.echo(f"  calls {call.name} {_shorten(arguments, full)}")
        if call.ok is None:
            continue  # finish or give_up, which nothing answered
        mark = "ok" if call.ok else "failed"
        answer = _shorten(call.answer, full).replace("\n", "\n      ")
        typer.echo(f"    -> {mark}: {answer}")
        if call.fault:
            # A bug in the program. Its traceback is never shortened: it is
            # what the bug is found by.
            typer.echo("       a fault of the program; its traceback:")
            typer.echo("         " + call.fault.replace("\n", "\n         "))


def _shorten(text: str, full: bool) -> str:
    """Return ``text``, cut to a readable length unless ``full`` is set."""

    if full or len(text) <= _SHORT:
        return text
    return text[:_SHORT] + f" ... ({len(text) - _SHORT} more characters; --full shows all)"


def _shorten_start(text: str, full: bool) -> str:
    """Return ``text``, with its beginning cut off unless ``full`` is set."""

    if full or len(text) <= _SHORT:
        return text
    return f"({len(text) - _SHORT} earlier characters; --full shows all) ... " + text[-_SHORT:]


def _one_line(text: str, limit: int) -> str:
    """Squeeze ``text`` onto one line and shorten it to ``limit`` characters."""

    squeezed = " ".join(text.split())
    return squeezed if len(squeezed) <= limit else squeezed[: limit - 1] + "…"

"""The ``semantic-agent switches`` command: which tools and agents are switched on.

A project can switch tools and agents off, and keep several such choices
as profiles; ``switches.py`` says what the files are and which of them
hold. This command shows them, writes them, and says which profile a
project uses::

    semantic-agent switches                    every tool and agent: on or off, and
                                               which file says so; the profiles there are
    semantic-agent switches --profile NAME     the same, as that profile would give it

    semantic-agent switches --create           write the project's switches.toml
    semantic-agent switches --create --profile NAME
                                               write the profile NAME of the project
        ... --system                           write it in the system workspace instead
        ... --force                            replace a file that is there

    semantic-agent switches --use NAME         the project uses the profile from now on
    semantic-agent switches --use-none         back to the project's own switches.toml

A file that ``--create`` writes lists every tool and every agent with the
switch it has now, so the new file by itself changes nothing: a line is
then turned to "off" by hand.

Shown alone, the command also works in a folder that is not in a project:
there it shows what the system's file says.

How the parts fit together: ``switches`` reads the options and calls one of
``_show``, ``_create`` and ``_use``. The texts and the files are the work
of ``switches.py``; nothing is decided here.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Annotated

import typer

from semantic_agent.agents.catalog import AGENTS
from semantic_agent.cli_common import ProjectDir, fail, load_workspace
from semantic_agent.errors import SemanticAgentError
from semantic_agent.switches import (
    SWITCHES_NAME,
    Switches,
    check_profile_name,
    switches_as_listing,
    switches_file_as_text,
    switches_of,
    system_profiles_dir,
    system_switches,
    use_profile,
    write_switches_file,
)
from semantic_agent.system import system_dir
from semantic_agent.tools import default_registry
from semantic_agent.workspace import find_project, manifest_path


def switches(
    create: Annotated[
        bool,
        typer.Option(
            "--create",
            help="Write a file of switches that lists every tool and agent as it is "
            "switched now: the project's switches.toml, or with --profile a profile.",
        ),
    ] = False,
    use: Annotated[
        str | None,
        typer.Option(
            "--use", metavar="NAME", help="Use the profile NAME in this project from now on."
        ),
    ] = None,
    use_none: Annotated[
        bool,
        typer.Option(
            "--use-none",
            help="Use no profile in this project: its own switches.toml holds again.",
        ),
    ] = False,
    profile: Annotated[
        str | None,
        typer.Option(
            "--profile",
            metavar="NAME",
            help="Alone: show what the profile NAME would give. With --create: write that profile.",
        ),
    ] = None,
    system: Annotated[
        bool,
        typer.Option(
            "--system",
            help="With --create: write the file in the system workspace, for all your projects.",
        ),
    ] = False,
    force: Annotated[
        bool,
        typer.Option("--force", help="With --create: replace the file if it exists."),
    ] = False,
    workspace: ProjectDir = None,
) -> None:
    """Show which tools and agents are switched on, and which file says so.

    A tool that is off is not given to any agent, and the MCP server does
    not offer it; your own commands still work. An agent that is off
    cannot be started. A profile is a file of switches with a name: one
    can be in use in a project (--use), or named for one run (--profile on
    chat, -p, 'agent run' and mcp).
    """

    # The options that do not go together, each said in its own words.
    asked_for = [create, use is not None, use_none]
    if sum(asked_for) > 1:
        fail("--create, --use and --use-none are three different things: give one of them")
    if system and not create:
        fail("--system goes with --create: it says where the new file is written")
    if force and not create:
        fail("--force goes with --create: it replaces a file that is there")
    if profile is not None and (use is not None or use_none):
        fail("--profile does not go with --use: to put a profile in use, write --use NAME")

    try:
        if create:
            _create(workspace, profile, in_system=system, force=force)
        elif use is not None or use_none:
            _use(workspace, use)
        else:
            _show(workspace, profile)
    except SemanticAgentError as error:
        # A file of switches with a mistake, a profile that is not there,
        # a file that is there already, a lock that is held.
        fail(str(error))


def _tools_and_agents() -> tuple[list[str], list[str]]:
    """Return the name of every tool, in the order of ``tool list``, and of every agent."""

    return [tool.name for tool in default_registry().all()], list(AGENTS)


def _show(folder: Path | None, profile: str | None) -> None:
    """Print every tool and agent, whether it is on, and which file says it is off."""

    tools, agents = _tools_and_agents()

    # Which project? The one --project names; without it, the one the
    # current folder belongs to, if any.
    here = Path.cwd()
    project = folder or find_project(here)

    if project is not None and manifest_path(project).exists():
        ws = load_workspace(project, profile=profile)
        typer.echo(
            switches_as_listing(switches_of(ws), tools, agents, workspace=ws, folder=project)
        )
        return

    # Anywhere else there is no project: the system's file alone.
    if profile is not None:
        fail(
            "--profile shows a profile as a project would have it, and "
            f"{(folder or here).resolve()} is not in a project. Run the command in one, "
            "or name one with --project FOLDER"
        )
    typer.echo(
        switches_as_listing(system_switches(), tools, agents, workspace=None, folder=folder or here)
    )


def _create(folder: Path | None, profile: str | None, *, in_system: bool, force: bool) -> None:
    """Write a file of switches that lists every tool and agent as it is switched now."""

    tools, agents = _tools_and_agents()
    if profile is not None:
        check_profile_name(profile)
    command = "semantic-agent switches --create"
    if profile is not None:
        command += f" --profile {profile}"

    now: Switches
    if in_system:
        # A file of the system workspace says what holds for all projects:
        # it is written from the system's own file, not from one project.
        command += " --system"
        now = system_switches()
        lock_on = system_dir()
        target = system_dir() / SWITCHES_NAME
        if profile is not None:
            target = system_profiles_dir() / f"{profile}.toml"
        as_it_is = "for all your projects"
    else:
        ws = load_workspace(folder)
        now = switches_of(ws)
        lock_on = ws.space
        target = ws.switches_file if profile is None else ws.profiles_dir / f"{profile}.toml"
        as_it_is = "in this project"

    text = switches_file_as_text(tools, agents, now, command=command, today=date.today())
    write_switches_file(target, text, lock_on=lock_on, force=force)

    tools_off = now.count_off("tools", tools)
    agents_off = now.count_off("agents", agents)
    typer.echo(f"Created {target}")
    typer.echo(
        f"Every tool and agent is in it, switched as it is {as_it_is} now: "
        f"{len(tools)} tools ({tools_off} off) and {len(agents)} agents ({agents_off} off)."
    )
    typer.echo('Open it in an editor and turn a line to "off" to switch a tool or an agent off.')
    if profile is not None:
        typer.echo(
            f"To use it in a project: semantic-agent switches --use {profile}. "
            f"For one run: --profile {profile} on chat, -p, 'agent run' and mcp."
        )
    elif not in_system and now.profile is not None:
        typer.echo(
            f"This project uses the profile '{now.profile}', which stands in this file's "
            "place: the file is read again after 'semantic-agent switches --use-none'."
        )


def _use(folder: Path | None, name: str | None) -> None:
    """Put the profile called ``name`` in use in the project; None means: no profile."""

    tools, agents = _tools_and_agents()
    ws = load_workspace(folder)
    before = ws.config.switches.profile
    if name is None and before is None:
        typer.echo("This project uses no profile: nothing to change.")
        return

    use_profile(ws, name)
    # Read the project again, to say what holds now.
    now = switches_of(ws.loaded_again())
    tools_off = now.count_off("tools", tools)
    agents_off = now.count_off("agents", agents)
    off = f"{tools_off} tool(s) and {agents_off} agent(s) are off"

    if name is not None:
        typer.echo(f"This project now uses the profile '{name}': {off}.")
        typer.echo(
            "It holds from the next chat or run on; a chat that is open keeps its tools. "
            "'semantic-agent switches --use-none' goes back to the project's own switches.toml."
        )
    else:
        typer.echo(
            f"This project uses no profile now (it was '{before}'). "
            f"Its own switches.toml holds again, if there is one: {off}."
        )

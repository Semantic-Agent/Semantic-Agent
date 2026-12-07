"""The ``semantic-agent tool ...`` commands.

A tool is something an agent can do (see the ``tools/`` folder). These
commands let a person see the tools and run one by hand, exactly as an agent
would::

    semantic-agent tool list                      list the tools
    semantic-agent tool show NAME                 what a model is told about one tool
    semantic-agent tool run NAME --args '{...}'   run one tool

The arguments of ``tool run`` are written as JSON, because that is how a
language model writes them.

``tool list`` and ``tool show`` also say two things about a tool that are
for a person, not for a model: the terminal command that does the same, and
the tool's level in each mode, which is whether an assistant may call it by
itself (see ``tools/levels.py``).
"""

from __future__ import annotations

import json
import re
from typing import Annotated

import typer

from semantic_agent.cli_common import ProjectDir, fail, load_workspace
from semantic_agent.tools import ToolContext, default_registry
from semantic_agent.tools.levels import MODES, level_of

# The group of sub-commands. `cli.py` attaches it to the main application.
tool_app = typer.Typer(
    help="List the tools agents can use, and run one by hand.",
    no_args_is_help=True,
)

ToolName = Annotated[str, typer.Argument(help="The name of a tool, such as search_entities.")]


@tool_app.command("list")
def tool_list() -> None:
    """List every tool: its name, group, effect, command, levels, and what it is for.

    The command is the terminal command that does the same as the tool. The
    three levels say whether an assistant may call the tool by itself, in
    manual, auto and -p mode: free, ask, judge or never.
    """

    # One row for each tool, under a first row that names the columns.
    rows = [["tool", "group", "effect", "command", *MODES, "what it is for"]]
    for tool in default_registry().all():
        # The beginning of the description, up to the first full stop or
        # colon, is enough for a list.
        summary = re.split(r"[.:]", tool.description)[0]
        levels = [level_of(tool, mode) for mode in MODES]
        # ("-" stands where no command does what the tool does.)
        rows.append([tool.name, tool.group, tool.effect, tool.command or "-", *levels, summary])

    # Line the columns up: each is as wide as its longest entry. The last
    # column, the description, is as long as it is.
    widths = [max(len(row[column]) for row in rows) for column in range(len(rows[0]) - 1)]
    for row in rows:
        # (`row[:-1]` is the row without its last entry, the description.)
        cells = [f"{cell:<{width}}" for cell, width in zip(row[:-1], widths, strict=True)]
        typer.echo("  ".join([*cells, row[-1]]))


@tool_app.command("show")
def tool_show(name: ToolName) -> None:
    """Print what a language model is told about one tool.

    That is its description and the JSON Schema of its arguments. Above
    them, for a person: the terminal command that does the same, and the
    tool's level in each mode.
    """

    tool = default_registry().find(name)
    if tool is None:
        fail(f"there is no tool called '{name}'; see 'semantic-agent tool list'")

    typer.echo(f"{tool.name}  (group: {tool.group}, effect: {tool.effect})")
    command = f"semantic-agent {tool.command}" if tool.command else "none"
    typer.echo(f"Command: {command}")
    levels = ", ".join(f"{mode} {level_of(tool, mode)}" for mode in MODES)
    typer.echo(f"Levels: {levels}")
    typer.echo("")
    typer.echo(tool.description)
    typer.echo("")
    typer.echo("Arguments:")
    typer.echo(json.dumps(tool.schema(), indent=2, ensure_ascii=False))


@tool_app.command("run")
def tool_run(
    name: ToolName,
    args: Annotated[
        str,
        typer.Option("--args", help='The arguments as JSON, such as \'{"ontology": "people"}\'.'),
    ] = "{}",
    workspace: ProjectDir = None,
) -> None:
    """Run one tool and print what it returns.

    The exit code is 1 if the tool could not do what was asked.
    """

    ws = load_workspace(workspace)

    # Read the arguments. They must be a JSON object: {"name": value, ...}.
    try:
        arguments = json.loads(args)
    except json.JSONDecodeError as error:
        fail(f"--args is not valid JSON: {error}")
    if not isinstance(arguments, dict):
        fail('--args must be a JSON object, such as \'{"ontology": "people"}\'')

    result = default_registry().run(ToolContext(workspace=ws), name, arguments)
    if not result.ok:
        fail(result.text)
    typer.echo(result.text)

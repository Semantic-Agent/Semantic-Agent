"""The ``semantic-agent tool ...`` commands.

A tool is something an agent can do (see the ``tools/`` folder). These
commands let a person see the tools and run one by hand, exactly as an agent
would::

    semantic-agent tool list                      list the tools
    semantic-agent tool show NAME                 what a model is told about one tool
    semantic-agent tool run NAME --args '{...}'   run one tool

The arguments of ``tool run`` are written as JSON, because that is how a
language model writes them.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Annotated

import typer

from semantic_agent.cli_common import WorkspaceDir, fail, load_workspace
from semantic_agent.tools import ToolContext, default_registry

# The group of sub-commands. `cli.py` attaches it to the main application.
tool_app = typer.Typer(
    help="List the tools agents can use, and run one by hand.",
    no_args_is_help=True,
)

ToolName = Annotated[str, typer.Argument(help="The name of a tool, such as search_entities.")]


@tool_app.command("list")
def tool_list() -> None:
    """List every tool: its name, group, effect, and what it is for."""

    tools = default_registry().all()

    # Line the columns up: each is as wide as its longest entry.
    name_width = max(len(tool.name) for tool in tools)
    group_width = max(len(tool.group) for tool in tools)
    for tool in tools:
        # The beginning of the description, up to the first full stop or
        # colon, is enough for a list.
        summary = re.split(r"[.:]", tool.description)[0]
        typer.echo(
            f"{tool.name:<{name_width}}  {tool.group:<{group_width}}  {tool.effect:<7}  {summary}"
        )


@tool_app.command("show")
def tool_show(name: ToolName) -> None:
    """Print what a language model is told about one tool.

    That is its description and the JSON Schema of its arguments.
    """

    tool = default_registry().find(name)
    if tool is None:
        fail(f"there is no tool called '{name}'; see 'semantic-agent tool list'")

    typer.echo(f"{tool.name}  (group: {tool.group}, effect: {tool.effect})")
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
    workspace: WorkspaceDir = Path("."),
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

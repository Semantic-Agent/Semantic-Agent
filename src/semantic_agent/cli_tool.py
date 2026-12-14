"""The ``semantic-agent tool ...`` commands.

A tool is something an agent can do (see the ``tools/`` folder). These
commands let a person see the tools and run one by hand, exactly as an agent
would::

    semantic-agent tool list                      list the tools
    semantic-agent tool show NAME                 what a model is told about one tool
    semantic-agent tool run NAME --args '{...}'   run one tool
    semantic-agent tool run NAME ARG=VALUE ...    the same, with the arguments as words

The arguments of ``tool run`` can be written in two ways. As JSON after
``--args``, because that is how a language model writes them. Or as words,
each ``ARG=VALUE``, which is easier to type::

    semantic-agent tool run show_run run=r-3f9a1c0b72 full=true

A word is read as the kind of value its argument takes (see
``_value_from_text``). Either way the tool gets the same arguments and
gives the same result: what a model would get.

``tool list`` and ``tool show`` also say two things about a tool that are
for a person, not for a model: the terminal command that does the same, and
the tool's level in each mode, which is whether an assistant may call it by
itself (see ``tools/levels.py``).

A project's settings can make a level stricter (the table ``[levels]``).
Run in a project, the two commands show the levels as they are there, and
mark each one that the project changed. Outside any project they show what
is built in.

A project can also switch a tool off (see ``switches.py``): no agent is
then given it. In such a project ``tool list`` has the word "off" in place
of the tool's three levels, and ``tool show`` names the file that says so.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import typer

from semantic_agent.cli_common import (
    ProjectDir,
    fail,
    load_workspace,
    printing_as_it_works,
    without_what_was_shown,
)
from semantic_agent.switches import Switches, SwitchesError, switches_of
from semantic_agent.tools import ToolContext, default_registry
from semantic_agent.tools.levels import MODES, changed_by_project, level_of
from semantic_agent.workspace import find_project

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Mapping

    from semantic_agent.tools import Tool

# The group of sub-commands. `cli.py` attaches it to the main application.
tool_app = typer.Typer(
    help="List the tools agents can use, and run one by hand.",
    no_args_is_help=True,
)

ToolName = Annotated[str, typer.Argument(help="The name of a tool, such as search_entities.")]


# What stands under the list of the tools when the project changed a level.
_MADE_STRICTER = "made stricter by this project's settings"


# What stands in 'tool list' in place of the levels of a tool that the
# project switches off, and the line under the list that explains it.
_OFF = "off"
_SWITCHED_OFF = (
    "off: switched off in this project, and given to no agent; see 'semantic-agent switches'"
)


def _what_the_project_says(folder: Path | None) -> tuple[Mapping[str, str] | None, Switches]:
    """Return the table ``[levels]`` of the project, and its switches.

    ``folder`` is what ``--project`` named. Without it, the project is the
    folder the command is run in, or the nearest folder above it that is a
    project. In no project at all there is no table (None), the levels are
    those built in, and nothing is switched off.

    A project whose settings or switches cannot be read stops the command
    with the file's error: what is shown must not be wrong without the
    person knowing.
    """

    if folder is None and find_project(Path.cwd()) is None:
        return None, Switches()
    ws = load_workspace(folder)
    try:
        return ws.config.levels, switches_of(ws)
    except SwitchesError as error:
        fail(str(error))


@tool_app.command("list")
def tool_list(workspace: ProjectDir = None) -> None:
    """List every tool: its name, group, effect, command, levels, and what it is for.

    The command is the terminal command that does the same as the tool. The
    three levels say whether an assistant may call the tool by itself, in
    manual, auto and -p mode: free, ask, judge or never.

    In a project, the levels are those of the project: a level that its
    settings made stricter (the table [levels]) is marked with *. A tool
    that the project switches off has "off" in place of its levels.
    """

    set_by_project, switches = _what_the_project_says(workspace)
    any_changed = False
    any_off = False

    # One row for each tool, under a first row that names the columns.
    rows = [["tool", "group", "effect", "command", *MODES, "what it is for"]]
    for tool in default_registry().all():
        # The beginning of the description, up to the first full stop or
        # colon, is enough for a list.
        summary = re.split(r"[.:]", tool.description)[0]
        levels = []
        for mode in MODES:
            level: str = level_of(tool, mode, set_by_project)
            if changed_by_project(tool, mode, set_by_project):
                level += "*"
                any_changed = True
            levels.append(level)
        if not switches.tool_is_on(tool.name):
            # No agent is given the tool here, whatever its level.
            levels = [_OFF for _mode in MODES]
            any_off = True
        # ("-" stands where no command does what the tool does.)
        rows.append([tool.name, tool.group, tool.effect, tool.command or "-", *levels, summary])

    # Line the columns up: each is as wide as its longest entry. The last
    # column, the description, is as long as it is.
    widths = [max(len(row[column]) for row in rows) for column in range(len(rows[0]) - 1)]
    for row in rows:
        # (`row[:-1]` is the row without its last entry, the description.)
        cells = [f"{cell:<{width}}" for cell, width in zip(row[:-1], widths, strict=True)]
        typer.echo("  ".join([*cells, row[-1]]))

    if any_changed or any_off:
        typer.echo("")
    if any_changed:
        typer.echo(f"* {_MADE_STRICTER}")
    if any_off:
        typer.echo(_SWITCHED_OFF)


@tool_app.command("show")
def tool_show(name: ToolName, workspace: ProjectDir = None) -> None:
    """Print what a language model is told about one tool.

    That is its description and the JSON Schema of its arguments. Above
    them, for a person: the terminal command that does the same, and the
    tool's level in each mode. In a project, the levels are those of the
    project, and the line says so if its settings made one stricter. If
    the project switches the tool off, a line names the file that says so.
    """

    tool = default_registry().find(name)
    if tool is None:
        fail(f"there is no tool called '{name}'; see 'semantic-agent tool list'")
    set_by_project, switches = _what_the_project_says(workspace)

    typer.echo(f"{tool.name}  (group: {tool.group}, effect: {tool.effect})")
    command = f"semantic-agent {tool.command}" if tool.command else "none"
    typer.echo(f"Command: {command}")
    levels = ", ".join(f"{mode} {level_of(tool, mode, set_by_project)}" for mode in MODES)
    if any(changed_by_project(tool, mode, set_by_project) for mode in MODES):
        built_in = ", ".join(level_of(tool, mode) for mode in MODES)
        levels += f"  ({_MADE_STRICTER}; built in: {built_in})"
    typer.echo(f"Levels: {levels}")
    if not switches.tool_is_on(tool.name):
        where = switches.where_off("tools", tool.name)
        typer.echo(
            f"Switched off in this project, by {where}: no agent is given it. "
            "Your own command and 'tool run' still work."
        )
    typer.echo("")
    typer.echo(tool.description)
    typer.echo("")
    typer.echo("Arguments:")
    # As a model is given them. What only a person sets is named apart,
    # with the command that takes it.
    typer.echo(json.dumps(tool.schema(), indent=2, ensure_ascii=False))
    for_a_person = tool.only_for_a_person()
    if for_a_person:
        typer.echo("")
        typer.echo(
            f"For a person only: {', '.join(for_a_person)}. A model is not shown them. "
            f"{_how_a_person_sets_them(tool)}"
        )


def _how_a_person_sets_them(tool: Tool) -> str:
    """Say how the arguments of ``tool`` that are for a person only are set.

    'tool run' gives a tool what a model would give it, so it does not
    take them: the tool's own command does.
    """

    return (
        f"You set them with the options of 'semantic-agent {tool.command}'; 'tool run' "
        f"gives {tool.name} what a model would give it, and does not take them."
    )


# For an argument that does not take text: what it takes, in words, and an
# example of how to write it. The names on the left are those of JSON Schema.
_KINDS_OF_VALUE = {
    "integer": ("a whole number", "5"),
    "number": ("a number", "0.5"),
    "boolean": ("true or false", "true"),
    "array": ("a list, written as JSON", '["a","b"]'),
    "object": ("a JSON object", '{"a":1}'),
}


@tool_app.command("run")
def tool_run(
    name: ToolName,
    words: Annotated[
        list[str] | None,
        typer.Argument(
            metavar="[ARG=VALUE]...",
            help="The tool's arguments as words, such as ontology=people text=author.",
        ),
    ] = None,
    args: Annotated[
        str | None,
        typer.Option(
            "--args",
            help='The tool\'s arguments as JSON, such as \'{"ontology": "people"}\'.',
        ),
    ] = None,
    workspace: ProjectDir = None,
) -> None:
    """Run one tool and print what it returns: what a model would get.

    Give the tool's arguments as words, each ARG=VALUE, or all of them as
    JSON after --args. 'semantic-agent tool show NAME' lists them.

    A tool that takes a while prints lines while it works, as its command
    does; what a model would get follows them.

    The exit code is 1 if the tool could not do what was asked.
    """

    ws = load_workspace(workspace)
    registry = default_registry()

    if words and args is not None:
        fail("give the arguments either as words (ARG=VALUE) or as JSON after --args, not both")

    # (A tool that does not exist: the registry says so below, with the
    # names of the tools.)
    tool = registry.find(name)

    arguments: dict[str, Any]
    if words:
        arguments = _arguments_from_words(tool, words) if tool is not None else {}
    else:
        # Read the arguments. They must be a JSON object: {"name": value, ...}.
        try:
            arguments = json.loads(args or "{}")
        except json.JSONDecodeError as error:
            fail(f"--args is not valid JSON: {error}")
        if not isinstance(arguments, dict):
            fail('--args must be a JSON object, such as \'{"ontology": "people"}\'')

    # A tool that takes a while shows lines while it works: the steps of a
    # specialist's run, the ontologies an endpoint loads. They are printed
    # as they come, so that nobody waits in front of nothing. A model is
    # not given them; what it gets is the text printed at the end.
    # The tool is run as a model's call is, so what only a person sets is
    # not taken here. It is said in a person's words, with the command
    # that does take it. (Written as JSON, it reaches this line unchecked.)
    if tool is not None:
        for held_back in tool.only_for_a_person():
            if held_back in arguments:
                fail(f"'{held_back}' is for a person only. {_how_a_person_sets_them(tool)}")

    context, shown = printing_as_it_works(ToolContext(workspace=ws))
    result = registry.run(context, name, arguments)
    if not result.ok:
        fail(result.text)
    text = without_what_was_shown(result.text, shown)
    # (A tool that showed nothing has its text printed as it is, even if
    # it is empty.)
    if text or not shown:
        typer.echo(text)


def _arguments_from_words(tool: Tool, words: list[str]) -> dict[str, Any]:
    """Turn words such as ``ontology=people limit=5`` into the arguments of ``tool``.

    Each word names one argument of the tool and gives its value. A word
    that does not, or that names an argument the tool does not have, stops
    the command with an error that says what the tool takes.
    """

    # What the tool takes, as a model is told it: for each argument its name
    # and the kind of value. `required` lists the ones that must be given.
    # (What only a person sets is not among them: see ``tool_run``.)
    schema = tool.schema()
    described: dict[str, dict[str, Any]] = schema.get("properties", {})
    takes = ", ".join(described)

    arguments: dict[str, Any] = {}
    for word in words:
        # "text=a=b" is the argument `text` with the value "a=b".
        name, equals_sign, value = word.partition("=")
        if not described:
            fail(f"{tool.name} takes no arguments, so '{word}' cannot be given to it")
        if not equals_sign:
            # A bare word. Show how it would be written for the first
            # argument that must be given, or else for the first one.
            first = (schema.get("required") or list(described))[0]
            fail(
                f"'{word}' does not say which argument it is. Write each argument as "
                f"ARG=VALUE, such as {first}={word}, or all of them as JSON after --args. "
                f"{tool.name} takes: {takes}"
            )
        if name in tool.only_for_a_person():
            fail(f"'{name}' is for a person only. {_how_a_person_sets_them(tool)}")
        if name not in described:
            fail(f"{tool.name} has no argument '{name}'. It takes: {takes}")
        if name in arguments:
            fail(f"the argument '{name}' is given twice")
        arguments[name] = _value_from_text(name, value, described[name])
    return arguments


def _value_from_text(name: str, text: str, described: dict[str, Any]) -> Any:
    """Read ``text``, typed as the value of the argument ``name``, as the kind of value it takes.

    ``described`` is what the tool's JSON Schema says about the argument.

    * An argument that takes text gets the text as it is: ``text=5`` is the
      text "5".
    * Any other argument (a number, true or false, a list) gets the text
      read as JSON: ``limit=5`` is the number 5, ``full=true`` is true, and
      ``'blocks=["b-1","b-2"]'`` is a list of two.

    Stops the command with a readable error if the text cannot be read so.
    """

    # The kinds of value the argument takes. One that may be left out is
    # described as several kinds, the last of them "null".
    if "type" in described:
        kinds = [described["type"]]
    else:
        kinds = [each.get("type") for each in described.get("anyOf", [])]

    if "string" in kinds:
        return text
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        what, example = _KINDS_OF_VALUE.get(kinds[0] if kinds else "", ("a value as JSON", "1"))
        fail(
            f"{name}={text}: '{text}' is not a value that '{name}' can take. "
            f"It takes {what}, such as {name}={example}"
        )

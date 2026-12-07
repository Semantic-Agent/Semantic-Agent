"""Tests for the map between tools and terminal commands.

Every tool says which terminal command does the same (``Tool.command``).
These tests hold that map to the program as it is, in both directions: a
tool may only name a command that exists, with an option that the command
has; and every command of the program is some tool's command, or stands on
one of two lists in ``tools/levels.py``.
"""

import typer

from semantic_agent.cli import app
from semantic_agent.tools import default_registry
from semantic_agent.tools.levels import COMMANDS_WITH_NO_TOOL_YET, COMMANDS_WITHOUT_A_TOOL

# The tools that no terminal command matches yet. Each is to get a command
# of its own; this list is then empty, and is deleted.
NO_COMMAND_YET = {"list_ontologies", "search_entities", "describe_entity", "class_tree"}

# The tools that are to have no terminal command. `show_cost` counts the
# tokens of the chat it is called in, and at the terminal there is no chat;
# in a chat the person has /cost.
NO_COMMAND = {"show_cost"}


def commands_of_the_program() -> dict[str, set[str]]:
    """Return every terminal command, as typed after "semantic-agent", with its options.

    Example: ``{"status": {"--project"}, "block get": {"--about", "--lines", ...}, ...}``
    """

    found: dict[str, set[str]] = {}

    def look_into(command: object, words: tuple[str, ...]) -> None:
        # A group, such as "block", holds commands of its own; a command does not.
        inner = getattr(command, "commands", None)
        if inner:
            for name, sub_command in inner.items():
                look_into(sub_command, (*words, name))
            return
        options: set[str] = set()
        for parameter in getattr(command, "params", []):
            options.update(name for name in parameter.opts if name.startswith("--"))
        found[" ".join(words)] = options

    # `get_command` gives the program's commands as Typer has put them together.
    look_into(typer.main.get_command(app), ())
    return found


def test_the_commands_of_the_program_can_be_listed() -> None:
    commands = commands_of_the_program()

    assert "status" in commands
    assert "--about" in commands["block get"]
    assert "block" not in commands  # a group is not itself a command


def test_every_tool_names_a_command_that_the_program_has() -> None:
    commands = commands_of_the_program()

    for tool in default_registry().all():
        if tool.name in NO_COMMAND_YET | NO_COMMAND:
            assert tool.command == "", tool.name
            continue
        # "block get --about" is the command "block get", used with --about.
        name, _, option = tool.command.partition(" --")
        assert name in commands, f"{tool.name} names '{tool.command}'"
        if option:
            assert f"--{option}" in commands[name], f"{tool.name} names '{tool.command}'"


def test_no_two_tools_name_the_same_command() -> None:
    named = [tool.command for tool in default_registry().all() if tool.command]

    assert len(named) == len(set(named))


def test_one_command_can_stand_for_several_tools_told_apart_by_an_option() -> None:
    registry = default_registry()

    ways_of_block_get = {
        tool.name: tool.command for tool in registry.all() if tool.command.startswith("block get")
    }

    assert ways_of_block_get == {
        "get_block_about": "block get --about",
        "get_block_mentions": "block get --mentions",
        "get_block_lines": "block get --lines",
        "get_block_query": "block get --query",
    }


def test_every_command_of_the_program_has_its_place() -> None:
    commands = set(commands_of_the_program())
    # "block get --about" is the command "block get".
    of_a_tool = {
        tool.command.partition(" --")[0] for tool in default_registry().all() if tool.command
    }
    without_a_tool = set(COMMANDS_WITHOUT_A_TOOL)
    no_tool_yet = set(COMMANDS_WITH_NO_TOOL_YET)

    # Every command is in one of the three places. A new command that is in
    # none of them is named here: give it a tool, or put it on a list.
    assert commands - of_a_tool - without_a_tool - no_tool_yet == set()
    # And in one only.
    assert of_a_tool & without_a_tool == set()
    assert of_a_tool & no_tool_yet == set()
    assert without_a_tool & no_tool_yet == set()
    # The lists name nothing that the program does not have.
    assert without_a_tool - commands == set()
    assert no_tool_yet - commands == set()


def test_how_many_commands_are_in_each_place_today() -> None:
    # The third number goes down as tools are written; then that list is deleted.
    of_a_tool = {
        tool.command.partition(" --")[0] for tool in default_registry().all() if tool.command
    }

    assert len(commands_of_the_program()) == 42
    assert len(of_a_tool) == 22
    assert len(COMMANDS_WITHOUT_A_TOOL) == 8
    assert len(COMMANDS_WITH_NO_TOOL_YET) == 12

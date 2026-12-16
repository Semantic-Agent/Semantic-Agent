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
from semantic_agent.tools.levels import COMMANDS_WITHOUT_A_TOOL

# The tools that are to have no terminal command. `show_cost` counts the
# tokens of the chat it is called in, and at the terminal there is no chat;
# in a chat the person has /cost. The two that read a file: at the terminal
# a person reads a file with their own programs, and in a chat they attach
# one with /file. The two that write a file and change one: at the
# terminal a person does that with their own programs. And the one that adds
# to the notes of a run, which is for the large matcher alone.
NO_COMMAND = {
    "show_cost",
    "read_file",
    "read_outside_file",
    "write_file",
    "edit_file",
    "add_note",
}


def commands_of_the_program() -> dict[str, set[str]]:
    """Return every terminal command, as typed after "semantic-agent", with its options.

    Example: ``{"status": {"--project"}, "block get": {"--about", "--lines", ...}, ...}``
    """

    found: dict[str, set[str]] = {}

    def options_of(command: object) -> set[str]:
        options: set[str] = set()
        for parameter in getattr(command, "params", []):
            options.update(name for name in parameter.opts if name.startswith("--"))
        return options

    def look_into(command: object, words: tuple[str, ...]) -> None:
        # A group, such as "block", holds commands of its own; a command does not.
        inner = getattr(command, "commands", None)
        if inner:
            # A group that does something when it is typed alone is a command
            # as well: "models" lists the models, and "models init" is its own.
            if words and getattr(command, "invoke_without_command", False):
                found[" ".join(words)] = options_of(command)
            for name, sub_command in inner.items():
                look_into(sub_command, (*words, name))
            return
        found[" ".join(words)] = options_of(command)

    # `get_command` gives the program's commands as Typer has put them together.
    look_into(typer.main.get_command(app), ())
    return found


def test_the_commands_of_the_program_can_be_listed() -> None:
    commands = commands_of_the_program()

    assert "status" in commands
    assert "--about" in commands["block get"]
    assert "block" not in commands  # a group is not itself a command...
    # ...unless it does something when typed alone.
    assert {"models", "models init"} <= set(commands)


def test_every_tool_names_a_command_that_the_program_has() -> None:
    commands = commands_of_the_program()

    for tool in default_registry().all():
        if tool.name in NO_COMMAND:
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

    # Every command is in one of the two places. A new command that is in
    # neither is named here: give it a tool, or put it on the list.
    assert commands - of_a_tool - without_a_tool == set()
    # And in one only.
    assert of_a_tool & without_a_tool == set()
    # The list names nothing that the program does not have.
    assert without_a_tool - commands == set()


def test_how_many_commands_are_in_each_place_today() -> None:
    # Every command that is to have a tool has one: the list of those that
    # waited for theirs was emptied on 9 December 2026, and deleted.
    of_a_tool = {
        tool.command.partition(" --")[0] for tool in default_registry().all() if tool.command
    }

    # (The three "alignment" commands came on 10 December 2026, each with its tool;
    # "switches" came the same day, a person's alone; then "alignment export",
    # with its tool. "models" and "models init" came on 11 December 2026,
    # without a tool. "alignment candidates" and "alignment match" came on
    # 12 December 2026, each with its tool, and "alignment judge" on 13
    # December, with its. "subsumption" came on 14 December, with its tool;
    # the same day it became "subsumption judge", beside "subsumption
    # candidates" and "subsumption propose", each with its tool; and then
    # "subsumption superclasses", with its. "alignment add" came on 16
    # December, with its tool; then "alignment remove", with its, and
    # "alignment delete", a person's alone; then "alignment parts" and
    # "alignment missing", each with its tool.)
    assert len(commands_of_the_program()) == 67
    assert len(of_a_tool) == 53
    assert len(COMMANDS_WITHOUT_A_TOOL) == 14
    assert len(of_a_tool) + len(COMMANDS_WITHOUT_A_TOOL) == 67

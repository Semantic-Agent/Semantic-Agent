"""The levels: whether an assistant may call a tool by itself.

A person can always run any action themselves, at the terminal. The levels
are about the assistant: for every tool, and for each of the three modes a
chat can be in, they say what the assistant may do with it.

The three modes:

* ``manual``  the person is at the keyboard, and is asked before an action
  that needs permission;
* ``auto``    the person is there but is not asked each time: the assistant
  decides itself whether such an action is safe to run;
* ``-p``      one question, one answer, and maybe nobody there: only what is
  plainly safe is run.

The four levels:

* ``free``   the assistant may call the tool by itself;
* ``ask``    it needs the person's permission: it asks, the person answers;
* ``judge``  the assistant decides whether it is safe to run: it gives its
  judgement and its reason with the call (see ``registry.py``);
* ``never``  the assistant may not run it; a person still can.

The level of a tool follows from what it touches, which is its ``effect``
(see ``registry.py``). So there is one small table here, ``LEVELS``, with a
row for each effect, and one function, ``level_of``, that looks a tool up
in it.

**Four tools ask in auto mode too.** Each is given a path outside the
project: a file is taken in from anywhere on the disk, read there, or
written there. A wrong path chosen by a model could bring a private file
into what is sent to a model service, or write over a file of the user's,
so that is never left to a model's judgement. They are named in
``ASKED_IN_AUTO_MODE_TOO``.

**A project can make a level stricter.** The table ``[levels]`` of a
project's settings names a tool and the level it is to have at least::

    [levels]
    write_block = "ask"      # the user is asked before a block is written
    sync_memory = "never"    # the assistant cannot bring the memory up to date

Only ``ask`` and ``never`` can be written there, so a setting never takes
a protection away: ``level_of`` returns the stricter of what is built in
and what the project says. Where nobody can be asked, which is the -p mode
(and what is treated like it: a specialist's run, the MCP server), a tool
that would ask is not run at all.

**The commands that have no tool.** Every tool names the terminal command
that does the same (``Tool.command``). The other way round, a terminal
command either is some tool's command, or it stands on the list
``COMMANDS_WITHOUT_A_TOOL`` here: it gets none, and an assistant can never
do it.

A test (``tests/test_tool_commands.py``) goes through every command of the
program and fails if one is in neither place, so a new command cannot be
added without deciding where it stands.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Mapping

    from semantic_agent.tools.registry import Effect, Tool

# `Literal[...]` means the value must be exactly one of the listed strings.
Mode = Literal["manual", "auto", "-p"]
Level = Literal["free", "ask", "judge", "never"]

# The modes, in the order they are shown.
MODES: tuple[Mode, ...] = ("manual", "auto", "-p")

# For each effect, the level in each mode.
#
# What only looks, writes working material or proposes is free everywhere:
# nothing of it changes an ontology, and what it makes can be left unused.
# What decides, or reaches outside the project, needs a yes in manual mode,
# is judged in auto mode, and is not run where nobody may be there to ask.
LEVELS: dict[Effect, dict[Mode, Level]] = {
    "read": {"manual": "free", "auto": "free", "-p": "free"},
    "write": {"manual": "free", "auto": "free", "-p": "free"},
    "propose": {"manual": "free", "auto": "free", "-p": "free"},
    "decide": {"manual": "ask", "auto": "judge", "-p": "never"},
    "outside": {"manual": "ask", "auto": "judge", "-p": "never"},
}


# The tools that reach outside the project and are asked about in auto mode
# as well, where the table above would say "judge": each takes a path
# outside the project folder.
ASKED_IN_AUTO_MODE_TOO = (
    "add_ontology",
    "export_ontology",
    "export_alignment",
    "read_outside_file",
)


# The levels from loose to strict. "judge" is looser than "ask": there the
# assistant decides by itself, and here the user does.
FROM_LOOSE_TO_STRICT: tuple[Level, ...] = ("free", "judge", "ask", "never")

# The levels a project's settings may give a tool. Neither can make a tool
# looser than it is built.
LEVELS_TO_SET: tuple[Level, ...] = ("ask", "never")


def level_of(tool: Tool, mode: Mode, set_by_project: Mapping[str, str] | None = None) -> Level:
    """Return the level of ``tool`` in ``mode``: free, ask, judge or never.

    ``set_by_project`` is the table ``[levels]`` of a project's settings:
    for the name of a tool, "ask" or "never" (``Workspace.config.levels``).
    Without it, the level is the one built in.

    Example: ``write_block`` is built free in every mode. In a project
    whose settings say ``write_block = "ask"`` it is "ask" in manual and
    auto mode, and "never" in -p mode.
    """

    built_in = LEVELS[tool.effect][mode]
    if mode == "auto" and tool.name in ASKED_IN_AUTO_MODE_TOO:
        built_in = "ask"
    if set_by_project is None or tool.name not in set_by_project:
        return built_in

    wanted = set_by_project[tool.name]
    if wanted == "never" or mode == "-p":
        # In -p mode nobody is there to ask, so a tool that would ask is
        # not run.
        return "never"
    # What is left is "ask", in a mode with the user there. It holds unless
    # the tool is built stricter still.
    if FROM_LOOSE_TO_STRICT.index(built_in) > FROM_LOOSE_TO_STRICT.index("ask"):
        return built_in
    return "ask"


def is_judged(tool: Tool, mode: Mode | None, set_by_project: Mapping[str, str] | None) -> bool:
    """Say whether the assistant runs ``tool`` at its own judgement in ``mode``.

    That is so for a tool of the level "judge", which only auto mode has.
    Such a tool takes the assistant's judgement with every call.
    """

    return mode is not None and level_of(tool, mode, set_by_project) == "judge"


def changed_by_project(tool: Tool, mode: Mode, set_by_project: Mapping[str, str] | None) -> bool:
    """Say whether the project's settings make ``tool`` stricter in ``mode`` than it is built."""

    return level_of(tool, mode, set_by_project) != level_of(tool, mode)


# The terminal commands that get no tool, each as it is typed after
# "semantic-agent". An assistant can do none of them, in any mode.
COMMANDS_WITHOUT_A_TOOL = (
    # A person's alone: making a project, starting a program, the sign-in.
    "init",
    # Taking an ontology out of a project is a person's alone too. (In a
    # chat they type "/remove NAME"; an assistant can only name the command.)
    "remove",
    # So is deleting a whole alignment. An assistant takes single pairs out
    # of its own with the tool remove_pairs.
    "alignment delete",
    "chat",
    "-p",  # the mode in which the assistant is given one task and works by itself
    "mcp",
    "chatgpt login",
    "chatgpt logout",
    # About the tools themselves: an assistant is told its tools, and calling
    # one is what it does anyway.
    "tool list",
    "tool show",
    "tool run",
    # Which tools and agents are switched on in a project is a person's
    # alone to see and to change: an assistant is given its tools, and is
    # not told what else there is (see switches.py).
    "switches",
    # The models and their files. An assistant is shown the models by its
    # tool show_config; writing a models file is a person's.
    "models",
    "models init",
)

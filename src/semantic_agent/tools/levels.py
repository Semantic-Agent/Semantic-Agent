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
* ``judge``  the assistant decides whether it is safe to run;
* ``never``  the assistant may not run it; a person still can.

The level of a tool follows from what it touches, which is its ``effect``
(see ``registry.py``). So there is one small table here, ``LEVELS``, with a
row for each effect, and one function, ``level_of``, that looks a tool up
in it.

Nothing asks, judges or refuses yet: today every tool only looks, writes
working material or proposes, and all of those are free in every mode. The
table is what ``semantic-agent tool list`` shows, and what the modes will
be built on.

**The commands that have no tool.** Every tool names the terminal command
that does the same (``Tool.command``). The other way round, a terminal
command either is some tool's command, or it stands on one of two lists
here:

* ``COMMANDS_WITHOUT_A_TOOL``    it gets none: an assistant can never do it;
* ``COMMANDS_WITH_NO_TOOL_YET``  it is to get one, and has none so far.

A test (``tests/test_tool_commands.py``) goes through every command of the
program and fails if one is in none of these places, so a new command
cannot be added without deciding where it stands.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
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


def level_of(tool: Tool, mode: Mode) -> Level:
    """Return the level of ``tool`` in ``mode``: free, ask, judge or never."""

    return LEVELS[tool.effect][mode]


# The terminal commands that get no tool, each as it is typed after
# "semantic-agent". An assistant can do none of them, in any mode.
COMMANDS_WITHOUT_A_TOOL = (
    # A person's alone: making a project, starting a program, the sign-in.
    "init",
    "chat",
    "mcp",
    "chatgpt login",
    "chatgpt logout",
    # About the tools themselves: an assistant is told its tools, and calling
    # one is what it does anyway.
    "tool list",
    "tool show",
    "tool run",
)

# The terminal commands that are to get a tool and have none yet. A command
# leaves this list when its tool is written; when the list is empty, it is
# deleted.
COMMANDS_WITH_NO_TOOL_YET = (
    # They only look.
    "status",
    "check",
    "config",
    "inspect",
    "proposal history",
    "run list",
    "run show",
    "endpoint status",
    "agent list",
    "agent show",
    # It brings the endpoint up to date: a copy that can be rebuilt.
    "memory sync",
    # They decide.
    "proposal accept",
    "proposal reject",
    "block verify",
    "block unverify",
    # They reach outside the project, or cost something.
    "endpoint up",
    "endpoint down",
    "agent run",
    "add",
    "export",
)

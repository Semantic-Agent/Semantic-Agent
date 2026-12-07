"""Tests for the levels: whether an assistant may call a tool by itself, in each mode.

The table of levels is in ``tools/levels.py``. These tests hold it to what
was agreed: the level follows from what a tool touches (its effect).
"""

from typing import get_args

from semantic_agent.tools import Arguments, Effect, Tool, ToolContext, default_registry
from semantic_agent.tools.levels import LEVELS, MODES, level_of


class NoArguments(Arguments):
    pass


def do_nothing(context: ToolContext, arguments: NoArguments) -> str:
    return "done"


def a_tool_with_the_effect(effect: Effect) -> Tool:
    """A made-up tool that says it has this effect. It exists in these tests only."""

    return Tool(
        name="example",
        group="examples",
        effect=effect,
        description="An example.",
        parameters=NoArguments,
        handler=do_nothing,
    )


def test_the_three_modes_are_manual_auto_and_p() -> None:
    assert MODES == ("manual", "auto", "-p")


def test_the_level_of_each_effect_in_each_mode_is_as_agreed() -> None:
    # One row for each effect: its level in manual, in auto and in -p mode.
    agreed: dict[Effect, tuple[str, str, str]] = {
        "read": ("free", "free", "free"),
        "write": ("free", "free", "free"),
        "propose": ("free", "free", "free"),
        "decide": ("ask", "judge", "never"),
        "outside": ("ask", "judge", "never"),
    }

    for effect, levels in agreed.items():
        assert tuple(LEVELS[effect][mode] for mode in MODES) == levels, effect


def test_every_effect_has_its_row_in_the_table() -> None:
    # `get_args` gives the words that `Effect` allows.
    assert set(LEVELS) == set(get_args(Effect))
    for effect in LEVELS:
        assert set(LEVELS[effect]) == set(MODES), effect


def test_a_tool_that_only_looks_is_free_in_every_mode() -> None:
    tool = a_tool_with_the_effect("read")

    assert [level_of(tool, mode) for mode in MODES] == ["free", "free", "free"]


def test_a_tool_that_decides_is_asked_for_judged_or_not_run() -> None:
    tool = a_tool_with_the_effect("decide")

    assert level_of(tool, "manual") == "ask"
    assert level_of(tool, "auto") == "judge"
    assert level_of(tool, "-p") == "never"


def test_every_tool_of_today_is_free_in_every_mode() -> None:
    # No tool decides or reaches outside the project yet.
    for tool in default_registry().all():
        for mode in MODES:
            assert level_of(tool, mode) == "free", f"{tool.name} in {mode} mode"

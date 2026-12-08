"""Tests for the levels: whether an assistant may call a tool by itself, in each mode.

The table of levels is in ``tools/levels.py``. These tests hold it to what
was agreed: the level follows from what a tool touches (its effect).
"""

from dataclasses import replace
from pathlib import Path
from typing import get_args

from semantic_agent.tools import (
    Arguments,
    Effect,
    Tool,
    ToolContext,
    ToolRegistry,
    ToolResult,
    default_registry,
)
from semantic_agent.tools.levels import LEVELS, MODES, level_of
from semantic_agent.workspace import Workspace, create_manifest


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


# ----- the level of a tool, applied when a model calls it ------------------------------------
#
# A tool's context says in which mode the assistant works. In -p mode nobody
# is there to ask, so a tool whose level is "never" is not run.


def a_project(folder: Path) -> ToolContext:
    """The context of a tool in an empty project, with no mode set."""

    create_manifest(folder)
    return ToolContext(workspace=Workspace.load(folder))


def test_in_p_mode_a_tool_that_decides_is_not_run_for_a_model(tmp_path: Path) -> None:
    context = a_project(tmp_path)
    decides = replace(a_tool_with_the_effect("decide"), command="proposal accept")
    registry = ToolRegistry([decides])

    refused = registry.run(replace(context, mode="-p"), "example", {})

    assert refused == ToolResult(
        ok=False,
        text=(
            "example is not run in -p mode: nobody is there to ask. "
            "A person can do it with 'semantic-agent proposal accept'"
        ),
    )


def test_a_refusal_in_p_mode_names_no_command_where_the_tool_has_none(tmp_path: Path) -> None:
    context = a_project(tmp_path)
    registry = ToolRegistry([a_tool_with_the_effect("outside")])

    refused = registry.run(replace(context, mode="-p"), "example", {})

    assert refused == ToolResult(
        ok=False, text="example is not run in -p mode: nobody is there to ask."
    )


def test_without_a_mode_no_level_is_applied(tmp_path: Path) -> None:
    # A tool run by hand, by an agent's run or over MCP has no mode yet.
    context = a_project(tmp_path)
    registry = ToolRegistry([a_tool_with_the_effect("decide")])

    assert registry.run(context, "example", {}) == ToolResult(ok=True, text="done")


def test_a_person_is_never_refused_by_a_level(tmp_path: Path) -> None:
    # A terminal command runs its tool for a person, whatever the mode says.
    context = a_project(tmp_path)
    registry = ToolRegistry([a_tool_with_the_effect("decide")])

    result = registry.run_for_a_person(replace(context, mode="-p"), "example", {})

    assert result == ToolResult(ok=True, text="done")


def test_in_p_mode_a_free_tool_runs(tmp_path: Path) -> None:
    context = a_project(tmp_path)
    registry = ToolRegistry([a_tool_with_the_effect("propose")])

    assert registry.run(replace(context, mode="-p"), "example", {}) == ToolResult(
        ok=True, text="done"
    )


def test_no_tool_of_today_is_refused_in_p_mode(tmp_path: Path) -> None:
    context = replace(a_project(tmp_path), mode="-p")

    for tool in default_registry().all():
        # (Without arguments most tools answer that one is missing; none
        # answers that it is not run in this mode.)
        result = default_registry().run(context, tool.name, {})
        assert "is not run in -p mode" not in result.text, tool.name

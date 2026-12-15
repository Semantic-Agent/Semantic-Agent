"""Tests for the levels: whether an assistant may call a tool by itself, in each mode.

The table of levels is in ``tools/levels.py``. These tests hold it to what
was agreed: the level follows from what a tool touches (its effect).
"""

from dataclasses import replace
from pathlib import Path
from typing import get_args

import pytest

from semantic_agent.tools import (
    Arguments,
    Effect,
    Question,
    Tool,
    ToolContext,
    ToolRegistry,
    ToolResult,
    default_registry,
)
from semantic_agent.tools.levels import ASKED_IN_AUTO_MODE_TOO, LEVELS, MODES, level_of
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


def test_the_tools_of_today_are_free_in_every_mode_but_the_twelve_that_ask() -> None:
    decide = {"accept_proposal", "reject_proposal", "verify_block", "unverify_block"}
    # Starting and stopping a server on this machine, writing an ontology
    # or an alignment as a file where the call says, reading a file from
    # anywhere into the project, running a specialist on a model, and
    # reading a file that lies outside the project. And, outside the
    # workspace: changing pieces of a file of the user's in the project folder.
    reach_outside = {"edit_file", "start_endpoint", "stop_endpoint", "run_agent"}
    # Four of those that reach outside are given a path outside the project
    # folder. A path is never left to a model's judgement: they ask in auto
    # mode too.
    take_a_path_outside = {
        "export_ontology",
        "add_ontology",
        "read_outside_file",
        "export_alignment",
    }
    assert take_a_path_outside == set(ASKED_IN_AUTO_MODE_TOO)

    for tool in default_registry().all():
        if tool.name in decide:
            assert tool.effect == "decide"
            assert [level_of(tool, mode) for mode in MODES] == ["ask", "judge", "never"]
        elif tool.name in reach_outside:
            assert tool.effect == "outside"
            assert [level_of(tool, mode) for mode in MODES] == ["ask", "judge", "never"]
        elif tool.name in take_a_path_outside:
            assert tool.effect == "outside"
            assert [level_of(tool, mode) for mode in MODES] == ["ask", "ask", "never"]
        else:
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


def test_a_run_that_is_treated_like_p_mode_says_so_in_its_own_words(tmp_path: Path) -> None:
    # A specialist's run and the MCP server are not the -p mode, and are
    # treated like it: nobody can be asked there either.
    context = replace(a_project(tmp_path), mode="-p", treated_like_p=True)
    decides = replace(a_tool_with_the_effect("decide"), command="proposal accept")

    refused = ToolRegistry([decides]).run(context, "example", {})

    assert refused == ToolResult(
        ok=False,
        text=(
            "example is not run here: user is not in the loop to authorize. "
            "User can do it with 'semantic-agent proposal accept'"
        ),
    )
    # A tool that has no command: the first sentence alone.
    alone = ToolRegistry([a_tool_with_the_effect("outside")]).run(context, "example", {})
    assert alone.text == "example is not run here: user is not in the loop to authorize."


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


def test_in_p_mode_only_the_tools_that_decide_or_reach_outside_are_refused(
    tmp_path: Path,
) -> None:
    context = replace(a_project(tmp_path), mode="-p")

    refused = {
        tool.name
        for tool in default_registry().all()
        # (Without arguments most tools answer that one is missing; these
        # answer that they are not run in this mode.)
        if "is not run in -p mode" in default_registry().run(context, tool.name, {}).text
    }

    assert refused == {
        "edit_file",
        "accept_proposal",
        "reject_proposal",
        "verify_block",
        "unverify_block",
        "start_endpoint",
        "stop_endpoint",
        "export_ontology",
        "add_ontology",
        "run_agent",
        "read_outside_file",
        "export_alignment",
    }


# ----- the level "ask": a tool that is run for a model only after the user's yes ----------------
#
# In manual mode a tool that decides has the level "ask". Before it runs,
# the user is shown what it would do and asked. Only a yes runs it.


def what_would_be_done(context: ToolContext, arguments: NoArguments) -> Question:
    """The question of the made-up tool: it would accept the proposal p-1."""

    return Question(
        shown="Proposal p-1 puts in one statement.",
        line="The assistant asks to accept p-1.",
        not_done="p-1 was not accepted, and is still open.",
        undecided="p-1 is still open.",
        subject="p-1",
    )


def a_tool_that_asks() -> ToolRegistry:
    """A registry with one made-up tool that decides, and says what it would do."""

    decides = replace(
        a_tool_with_the_effect("decide"), command="proposal accept", question=what_would_be_done
    )
    return ToolRegistry([decides])


class User:
    """Stands in for the user at the keyboard: answers each question with the next answer."""

    def __init__(self, *answers: str) -> None:
        self.answers = list(answers)
        self.asked: list[Question] = []

    def ask(self, question: Question) -> str:
        self.asked.append(question)
        return self.answers.pop(0)


@pytest.mark.parametrize("answer", ["y", "yes", "Y", " Yes "])
def test_in_manual_mode_a_tool_that_decides_runs_after_a_yes(tmp_path: Path, answer: str) -> None:
    user = User(answer)
    context = replace(a_project(tmp_path), mode="manual", ask=user.ask)

    result = a_tool_that_asks().run(context, "example", {})

    assert result == ToolResult(ok=True, text="done")
    # The user was asked once, and shown what would be done.
    assert [question.line for question in user.asked] == ["The assistant asks to accept p-1."]


@pytest.mark.parametrize("answer", ["n", "no", "No"])
def test_after_a_no_the_tool_is_not_run_and_the_model_is_told(tmp_path: Path, answer: str) -> None:
    context = replace(a_project(tmp_path), mode="manual", ask=User(answer).ask)

    result = a_tool_that_asks().run(context, "example", {})

    assert result == ToolResult(
        ok=False, text="The user said no: p-1 was not accepted, and is still open."
    )


def test_anything_else_the_user_types_is_not_a_yes_and_goes_to_the_model(tmp_path: Path) -> None:
    context = replace(a_project(tmp_path), mode="manual", ask=User("show me its block first").ask)

    result = a_tool_that_asks().run(context, "example", {})

    assert result == ToolResult(
        ok=False,
        text=(
            'The user did not say yes, and wrote: "show me its block first". '
            "p-1 was not accepted, and is still open."
        ),
    )


def test_enter_alone_decides_nothing(tmp_path: Path) -> None:
    context = replace(a_project(tmp_path), mode="manual", ask=User("").ask)

    result = a_tool_that_asks().run(context, "example", {})

    assert result == ToolResult(ok=False, text="The user did not decide: p-1 is still open.")


def test_a_yes_holds_for_one_action_only(tmp_path: Path) -> None:
    user = User("yes", "no")
    context = replace(a_project(tmp_path), mode="manual", ask=user.ask)
    registry = a_tool_that_asks()

    first = registry.run(context, "example", {})
    second = registry.run(context, "example", {})

    # The second call is asked about again, and the user may say no to it.
    assert first.ok
    assert not second.ok
    assert len(user.asked) == 2


def test_where_nobody_can_be_asked_a_tool_that_asks_is_not_run(tmp_path: Path) -> None:
    # Manual mode, and no way to put a question: the tool is not run.
    context = replace(a_project(tmp_path), mode="manual")

    result = a_tool_that_asks().run(context, "example", {})

    assert result == ToolResult(
        ok=False,
        text=(
            "example needs the user's yes, and the user cannot be asked here. "
            "The user can do it with 'semantic-agent proposal accept'"
        ),
    )


def test_the_user_is_not_asked_about_a_tool_they_run_themselves(tmp_path: Path) -> None:
    # A terminal command runs its tool for the user: typing it is the decision.
    user = User()
    context = replace(a_project(tmp_path), mode="manual", ask=user.ask)

    result = a_tool_that_asks().run_for_a_person(context, "example", {})

    assert result == ToolResult(ok=True, text="done")
    assert user.asked == []


def test_a_free_tool_is_run_without_a_question(tmp_path: Path) -> None:
    user = User()
    context = replace(a_project(tmp_path), mode="manual", ask=user.ask)
    registry = ToolRegistry([a_tool_with_the_effect("propose")])

    assert registry.run(context, "example", {}) == ToolResult(ok=True, text="done")
    assert user.asked == []


def test_a_tool_that_decides_cannot_be_declared_without_its_question() -> None:
    # Every tool whose level in manual mode is "ask" says what it would do,
    # so that the user can be asked. Without that it could never be run.
    for tool in default_registry().all():
        if level_of(tool, "manual") == "ask":
            assert tool.question is not None, tool.name

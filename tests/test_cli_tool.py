"""Tests for the ``semantic-agent tool ...`` commands.

What the tools themselves do is tested in ``test_tools.py``; these tests are
about what the commands print and which exit code they return.
"""

import json
from collections.abc import Callable
from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_agent.cli import app
from semantic_agent.tools import Arguments, Tool, ToolContext, ToolRegistry
from semantic_agent.workspace import write_manifest

runner = CliRunner()

LIBRARY_TTL = """\
@prefix : <http://example.org/lib#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .

:Book a owl:Class .
:Novel a owl:Class .
"""


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """A workspace folder that declares the library ontology."""

    (tmp_path / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    write_manifest(tmp_path, '[ontologies.library]\nsource = "library.ttl"\n')
    return tmp_path


def test_list_shows_every_tool_on_one_line() -> None:
    result = runner.invoke(app, ["tool", "list"])

    assert result.exit_code == 0
    lines = result.output.splitlines()
    search = next(line for line in lines if line.startswith("search_entities"))
    # name, group, effect, and at the end the beginning of the description
    assert search.split()[:3] == ["search_entities", "ontology", "read"]
    assert "Find classes, properties and individuals" in search


def test_list_shows_the_command_and_the_levels_of_each_tool() -> None:
    result = runner.invoke(app, ["tool", "list"])

    lines = result.output.splitlines()
    # The first line names the columns.
    assert lines[0].split()[:7] == ["tool", "group", "effect", "command", "manual", "auto", "-p"]
    assert lines[0].endswith("what it is for")
    # A tool whose command is one word: the command, then the level in each mode.
    schema = next(line for line in lines if line.startswith("class_schema"))
    assert schema.split()[3:7] == ["schema", "free", "free", "free"]
    # A tool whose command is told apart by an option.
    about = next(line for line in lines if line.startswith("get_block_about"))
    assert "  block get --about  " in about
    assert about.split()[6:9] == ["free", "free", "free"]
    # A tool that is to have no command: a "-" stands in its place.
    cost = next(line for line in lines if line.startswith("show_cost"))
    assert cost.split()[3:7] == ["-", "free", "free", "free"]
    # The columns stand under their names.
    assert about.index("block get") == lines[0].index("command")
    assert about.index("free") == lines[0].index("manual")


def test_show_prints_what_a_model_is_told() -> None:
    result = runner.invoke(app, ["tool", "show", "search_entities"])

    assert result.exit_code == 0
    assert "search_entities  (group: ontology, effect: read)" in result.output
    assert "Command: semantic-agent search" in result.output
    assert "Levels: manual free, auto free, -p free" in result.output
    # After "Arguments:" comes the JSON Schema of the arguments.
    schema = json.loads(result.output.split("Arguments:\n", 1)[1])
    assert schema["required"] == ["ontology", "text"]


def test_show_names_the_command_that_does_the_same() -> None:
    result = runner.invoke(app, ["tool", "show", "get_block_about"])

    assert result.exit_code == 0
    assert "Command: semantic-agent block get --about" in result.output


def test_show_says_so_when_no_command_does_the_same() -> None:
    result = runner.invoke(app, ["tool", "show", "show_cost"])

    assert result.exit_code == 0
    assert "Command: none" in result.output


def test_show_reports_an_unknown_tool() -> None:
    result = runner.invoke(app, ["tool", "show", "fly"])

    assert result.exit_code == 1
    assert "Error: there is no tool called 'fly'" in result.output


def test_run_prints_the_result(workspace: Path) -> None:
    result = runner.invoke(
        app,
        [
            "tool",
            "run",
            "search_entities",
            "--args",
            '{"ontology": "library", "text": "novel"}',
            "--project",
            str(workspace),
        ],
    )

    assert result.exit_code == 0
    assert result.output.strip() == "1.00  class  Novel  <http://example.org/lib#Novel>"


def run_tool_with(workspace: Path, *words: str) -> tuple[int, str]:
    """Run ``semantic-agent tool run`` with these words; return the exit code and the output."""

    result = runner.invoke(app, ["tool", "run", *words, "--project", str(workspace)])
    return result.exit_code, result.output


def test_run_takes_the_arguments_as_words_too(workspace: Path) -> None:
    code, output = run_tool_with(workspace, "search_entities", "ontology=library", "text=novel")

    assert code == 0
    assert output.strip() == "1.00  class  Novel  <http://example.org/lib#Novel>"


def test_a_word_is_read_as_the_kind_of_value_its_argument_takes(workspace: Path) -> None:
    # `text` takes text, so "2" stays text; `limit` takes a number, so "1" is the number 1.
    as_text = run_tool_with(workspace, "search_entities", "ontology=library", "text=2")
    # (Two words in one value: both Book and Novel share a word with them.)
    as_number = run_tool_with(
        workspace, "search_entities", "ontology=library", "text=book novel", "limit=1"
    )
    not_a_number = run_tool_with(
        workspace, "search_entities", "ontology=library", "text=book", "limit=few"
    )

    assert as_text == (0, "Nothing in 'library' matches '2'.\n")
    assert as_number[0] == 0
    assert len(as_number[1].splitlines()) == 2  # one thing, and the line that says there are more
    assert not_a_number[0] == 1
    assert "Error: limit=few: 'few' is not a value that 'limit' can take." in not_a_number[1]
    assert "It takes a whole number, such as limit=5" in not_a_number[1]


def test_a_value_may_hold_an_equals_sign(workspace: Path) -> None:
    code, output = run_tool_with(workspace, "search_entities", "ontology=library", "text=x=y")

    assert code == 0
    assert output == "Nothing in 'library' matches 'x=y'.\n"


def test_a_word_that_names_no_argument_is_answered_with_what_to_type(workspace: Path) -> None:
    # A bare word: which argument is it?
    code, output = run_tool_with(workspace, "show_block", "b-0000000000")

    assert code == 1
    assert output == (
        "Error: 'b-0000000000' does not say which argument it is. Write each argument as "
        "ARG=VALUE, such as block=b-0000000000, or all of them as JSON after --args. "
        "show_block takes: block\n"
    )


def test_a_word_for_an_argument_the_tool_does_not_have_is_answered_with_its_arguments(
    workspace: Path,
) -> None:
    code, output = run_tool_with(workspace, "search_entities", "ontology=library", "word=novel")

    assert code == 1
    assert output == (
        "Error: search_entities has no argument 'word'. It takes: ontology, text, limit\n"
    )


def test_a_word_for_a_tool_without_arguments_is_answered_plainly(workspace: Path) -> None:
    code, output = run_tool_with(workspace, "list_ontologies", "library")

    assert code == 1
    assert (
        output == "Error: list_ontologies takes no arguments, so 'library' cannot be given to it\n"
    )


def test_the_arguments_come_as_words_or_as_json_not_both(workspace: Path) -> None:
    code, output = run_tool_with(
        workspace, "search_entities", "ontology=library", "--args", '{"text": "novel"}'
    )

    assert code == 1
    assert output == (
        "Error: give the arguments either as words (ARG=VALUE) or as JSON after --args, not both\n"
    )


def test_a_word_for_a_tool_that_does_not_exist_names_the_tools(workspace: Path) -> None:
    code, output = run_tool_with(workspace, "fly", "high=yes")

    assert code == 1
    assert "Error: there is no tool called 'fly'. Tools: " in output


def test_run_without_args_runs_a_tool_that_needs_none(workspace: Path) -> None:
    result = runner.invoke(app, ["tool", "run", "list_ontologies", "--project", str(workspace)])

    assert result.exit_code == 0
    assert result.output.startswith("library: 2 classes")


def test_run_exits_with_1_when_the_tool_could_not_do_it(workspace: Path) -> None:
    def run(args: str) -> tuple[int, str]:
        result = runner.invoke(
            app, ["tool", "run", "search_entities", "--args", args, "--project", str(workspace)]
        )
        return result.exit_code, result.output

    code, output = run('{"ontology": "films", "text": "x"}')
    assert code == 1
    assert "Error: no ontology named 'films'" in output
    code, output = run('{"ontology": "library"}')
    assert code == 1
    assert "text: Field required" in output
    code, output = run("not json")
    assert code == 1
    assert "--args is not valid JSON" in output
    code, output = run("[1, 2]")
    assert code == 1
    assert "--args must be a JSON object" in output


def test_run_gives_the_same_result_however_the_project_is_named(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The result holds an IRI with full stops in it. The project is found by
    # itself (the command is run inside it), named as ".", and named in full.
    monkeypatch.chdir(workspace)
    command = [
        "tool",
        "run",
        "search_entities",
        "--args",
        '{"ontology": "library", "text": "novel"}',
    ]

    found_by_itself = runner.invoke(app, command)
    named_as_a_dot = runner.invoke(app, [*command, "--project", "."])
    named_in_full = runner.invoke(app, [*command, "--project", str(workspace)])

    assert found_by_itself.output.strip() == "1.00  class  Novel  <http://example.org/lib#Novel>"
    assert named_as_a_dot.output == found_by_itself.output
    assert named_in_full.output == found_by_itself.output


def test_an_error_names_a_folder_of_the_project_however_the_project_is_named(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(workspace)
    command = ["tool", "run", "show_block", "--args", '{"block": "b-0000000000"}']

    for project in ([], ["--project", "."], ["--project", str(workspace)]):
        result = runner.invoke(app, [*command, *project])

        assert result.exit_code == 1
        # The folder the block was looked for in is named, whole...
        assert "no block 'b-0000000000' in" in result.output
        assert ".semantic-space/blocks" in result.output
        # ...but not where the project is on this machine.
        assert str(workspace) not in result.output


# ----- a tool that shows lines while it works --------------------------------------------


class NoArguments(Arguments):
    pass


def _loads_two_things(context: ToolContext, _arguments: NoArguments) -> str:
    """Show two lines while working, and return a text that begins with them."""

    context.show_line("loaded one")
    context.show_line("loaded two")
    return "loaded one\nloaded two\nAll is loaded."


def _works_in_two_steps(context: ToolContext, _arguments: NoArguments) -> str:
    """Show two lines while working, and return a text that does not hold them."""

    context.show_line("step one")
    context.show_line("step two")
    return "Done in two steps."


def a_registry_with(handler: Callable[[ToolContext, NoArguments], str]) -> ToolRegistry:
    """A registry with one made-up tool, "example", that does what ``handler`` does."""

    example = Tool(
        name="example",
        group="examples",
        effect="read",
        description="An example.",
        parameters=NoArguments,
        handler=handler,
    )
    return ToolRegistry([example])


def test_run_prints_the_lines_a_tool_shows_and_none_of_them_twice(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = a_registry_with(_loads_two_things)
    monkeypatch.setattr("semantic_agent.cli_tool.default_registry", lambda: registry)

    code, output = run_tool_with(workspace, "example")

    # The text the tool returns begins with the lines it showed: each is there once.
    assert code == 0
    assert output == "loaded one\nloaded two\nAll is loaded.\n"


def test_run_prints_the_lines_a_tool_shows_and_then_what_a_model_would_get(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = a_registry_with(_works_in_two_steps)
    monkeypatch.setattr("semantic_agent.cli_tool.default_registry", lambda: registry)

    code, output = run_tool_with(workspace, "example")

    assert code == 0
    assert output == "step one\nstep two\nDone in two steps.\n"

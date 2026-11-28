"""Tests for the ``semantic-agent tool ...`` commands.

What the tools themselves do is tested in ``test_tools.py``; these tests are
about what the commands print and which exit code they return.
"""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_agent.cli import app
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
    # name, group, effect, and the beginning of the description
    assert search.split()[:3] == ["search_entities", "ontology", "read"]
    assert "Find classes, properties and individuals" in search


def test_show_prints_what_a_model_is_told() -> None:
    result = runner.invoke(app, ["tool", "show", "search_entities"])

    assert result.exit_code == 0
    assert "search_entities  (group: ontology, effect: read)" in result.output
    # After "Arguments:" comes the JSON Schema of the arguments.
    schema = json.loads(result.output.split("Arguments:\n", 1)[1])
    assert schema["required"] == ["ontology", "text"]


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
    assert result.output.strip() == "class  Novel  <http://example.org/lib#Novel>"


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

    assert found_by_itself.output.strip() == "class  Novel  <http://example.org/lib#Novel>"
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

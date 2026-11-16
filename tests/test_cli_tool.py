"""Tests for the ``semantic-agent tool ...`` commands.

What the tools themselves do is tested in ``test_tools.py``; these tests are
about what the commands print and which exit code they return.
"""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_agent.cli import app
from semantic_agent.workspace import MANIFEST_NAME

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
    (tmp_path / MANIFEST_NAME).write_text(
        '[ontologies.library]\nsource = "library.ttl"\n', encoding="utf-8"
    )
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
            "--workspace",
            str(workspace),
        ],
    )

    assert result.exit_code == 0
    assert result.output.strip() == "class  Novel  <http://example.org/lib#Novel>"


def test_run_without_args_runs_a_tool_that_needs_none(workspace: Path) -> None:
    result = runner.invoke(app, ["tool", "run", "list_ontologies", "--workspace", str(workspace)])

    assert result.exit_code == 0
    assert result.output.startswith("library: 2 classes")


def test_run_exits_with_1_when_the_tool_could_not_do_it(workspace: Path) -> None:
    def run(args: str) -> tuple[int, str]:
        result = runner.invoke(
            app, ["tool", "run", "search_entities", "--args", args, "--workspace", str(workspace)]
        )
        return result.exit_code, result.output

    assert run('{"ontology": "films", "text": "x"}') == (
        1,
        "Error: there is no ontology called 'films'. Ontologies: library\n",
    )
    code, output = run('{"ontology": "library"}')
    assert code == 1
    assert "text: Field required" in output
    code, output = run("not json")
    assert code == 1
    assert "--args is not valid JSON" in output
    code, output = run("[1, 2]")
    assert code == 1
    assert "--args must be a JSON object" in output

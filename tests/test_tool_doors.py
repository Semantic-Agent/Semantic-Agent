"""Tests that a terminal command prints what its tool gives.

A command that has a tool does no work of its own: it turns what was typed
into the tool's arguments, runs the tool, and prints its text (``run_tool``
in ``cli_common.py``). These tests run each such command and its tool on
the same project and compare the two, character for character.

Whoever makes a command a door to a tool adds a row to ``DOORS``.
"""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_agent.cli import app
from semantic_agent.proposals import accept_proposal, propose_add
from semantic_agent.state import add_ontology
from semantic_agent.tools import ToolContext, default_registry
from semantic_agent.workspace import Workspace, create_manifest

runner = CliRunner()

LIBRARY_TTL = """\
@prefix : <http://example.org/lib#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

:Book a owl:Class .
:Novel a owl:Class ; rdfs:subClassOf :Book .
"""


@pytest.fixture
def project(tmp_path: Path) -> Workspace:
    """A project with the library ontology added, and one accepted change."""

    create_manifest(tmp_path)
    (tmp_path / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    workspace, _name = add_ontology(Workspace.load(tmp_path), tmp_path / "library.ttl")
    added = propose_add(workspace, "library", ":Essay a owl:Class .")
    accept_proposal(workspace, added.id)
    return workspace


# One row for each command that is a door to a tool: the words typed after
# "semantic-agent", the tool, and the tool's arguments that say the same.
DOORS: list[tuple[list[str], str, dict[str, object]]] = [
    (["check"], "check_project", {}),
]


def what_the_command_should_print(
    project: Workspace, tool: str, arguments: dict[str, object]
) -> str:
    """Run the tool as a terminal command does, and return what the command should print.

    That is the tool's text. If the tool could not do what was asked, the
    text is printed as an error; if it found a problem, the problem is
    printed as an error after the text.
    """

    # The project is loaded anew, as a command loads it.
    context = ToolContext(workspace=Workspace.load(project.root))
    result = default_registry().run_for_a_person(context, tool, arguments)
    if not result.ok:
        return f"Error: {result.text}\n"
    if result.problem:
        return f"{result.text}\nError: {result.problem}\n"
    return f"{result.text}\n"


# `parametrize` runs the test once for each row of the list.
@pytest.mark.parametrize(("words", "tool", "arguments"), DOORS)
def test_a_command_prints_what_its_tool_gives(
    project: Workspace, words: list[str], tool: str, arguments: dict[str, object]
) -> None:
    expected = what_the_command_should_print(project, tool, arguments)

    typed = runner.invoke(app, [*words, "--project", str(project.root)])

    assert typed.output == expected
    assert typed.exit_code == 0


@pytest.mark.parametrize(("words", "tool", "arguments"), DOORS)
def test_the_tool_of_a_command_names_that_command(
    project: Workspace, words: list[str], tool: str, arguments: dict[str, object]
) -> None:
    found = default_registry().find(tool)

    assert found is not None
    # "block get --about" is the command "block get", used with --about.
    assert found.command.partition(" --")[0] == " ".join(
        word for word in words if not word.startswith("-")
    )


# ----- check ------------------------------------------------------------------------------


def test_check_prints_a_problem_as_an_error_after_the_listing(project: Workspace) -> None:
    # A statement written into the overlay by hand, which no proposal put there.
    overlay = project.ontology_overlay("library")
    overlay.write_text(
        overlay.read_text(encoding="utf-8") + "\n<http://example.org/lib#Poem> a owl:Class .\n",
        encoding="utf-8",
    )
    expected = what_the_command_should_print(project, "check_project", {})

    typed = runner.invoke(app, ["check", "--project", str(project.root)])

    assert typed.exit_code == 1
    # Every command first warns that an ontology is not as the tool left it.
    # After that warning comes what the tool gives, and nothing else.
    warning, _, after_it = typed.output.partition("'semantic-agent check' says what differs.\n")
    assert warning.startswith("Warning: the accepted changes of 'library' are not as")
    assert after_it == expected
    listing, _, last_line = typed.output.rstrip("\n").rpartition("\n")
    assert "  PROBLEM  " in listing
    assert last_line.startswith("Error: ")
    assert "problem(s) found; nothing was changed" in last_line


def test_check_as_a_tool_tells_a_model_the_problem_and_no_full_path(project: Workspace) -> None:
    overlay = project.ontology_overlay("library")
    overlay.write_text(
        overlay.read_text(encoding="utf-8") + "\n<http://example.org/lib#Poem> a owl:Class .\n",
        encoding="utf-8",
    )
    context = ToolContext(workspace=Workspace.load(project.root))

    result = default_registry().run(context, "check_project", {})

    # The tool did what was asked: it looked, and says what it found.
    assert result.ok
    assert "  PROBLEM  " in result.text
    assert "problem(s) found; nothing was changed" in result.text.splitlines()[-1]
    assert str(project.root) not in result.text

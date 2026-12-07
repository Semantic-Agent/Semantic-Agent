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
from semantic_agent.endpoints import EndpointDriver
from semantic_agent.proposals import accept_proposal, propose_add, reject_proposal
from semantic_agent.state import add_ontology
from semantic_agent.tools import ToolContext, default_registry
from semantic_agent.workspace import Workspace, create_manifest, write_manifest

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
    (["proposal", "history"], "show_history", {}),
    (["endpoint", "status"], "endpoint_status", {}),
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


# ----- proposal history -------------------------------------------------------------------


def test_proposal_history_says_so_when_nothing_has_been_decided(tmp_path: Path) -> None:
    # A project in which nothing has been proposed: it has no change log yet.
    create_manifest(tmp_path)
    empty = Workspace.load(tmp_path)
    expected = what_the_command_should_print(empty, "show_history", {})

    typed = runner.invoke(app, ["proposal", "history", "--project", str(tmp_path)])

    assert typed.output == expected == "No changes yet.\n"
    assert typed.exit_code == 0


def test_proposal_history_reports_a_change_log_that_cannot_be_read(project: Workspace) -> None:
    # A line written into the change log by hand, which is not a decision.
    with project.change_log.open("a", encoding="utf-8") as stream:
        stream.write("not a decision\n")
    expected = what_the_command_should_print(project, "show_history", {})

    typed = runner.invoke(app, ["proposal", "history", "--project", str(project.root)])

    # Nothing of the log is printed, only what is wrong with it, as an error.
    assert typed.exit_code == 1
    assert typed.output == expected
    assert typed.output.startswith(
        f"Error: {project.change_log} holds a line that is not a decision:\n"
    )


def test_show_history_gives_a_model_every_decision_oldest_first(project: Workspace) -> None:
    # The project has one accepted proposal. A second one is rejected after it.
    second = propose_add(project, "library", ":Letter a owl:Class .")
    reject_proposal(project, second.id, reason="not needed")
    context = ToolContext(workspace=Workspace.load(project.root))

    result = default_registry().run(context, "show_history", {})

    assert result.ok
    accepted, rejected = result.text.splitlines()
    assert "  accepted  library  by command line  " in accepted
    assert rejected.endswith(f"  {second.id}  rejected  library  by command line  (not needed)")


# ----- endpoint status --------------------------------------------------------------------
#
# The fixtures ``driver``, ``endpoint_workspace`` (one endpoint, called "main")
# and ``oxigraph_installed`` come from ``conftest.py``. The lines expected
# below are those the command printed before it was a door to its tool.


@pytest.mark.usefixtures("oxigraph_installed")
def test_endpoint_status_names_a_running_endpoint_with_its_address_and_pid(
    driver: EndpointDriver, endpoint_workspace: Workspace
) -> None:
    started = driver.start()  # the fixture stops it again after the test
    expected = what_the_command_should_print(
        endpoint_workspace, "endpoint_status", {"endpoint": "main"}
    )

    typed = runner.invoke(
        app, ["endpoint", "status", "main", "--project", str(endpoint_workspace.root)]
    )

    assert typed.output == expected
    assert typed.output == f"main: running at {started.sparql_url} (pid {started.pid})\n"
    assert typed.exit_code == 0


def test_endpoint_status_without_a_name_gives_a_line_for_each_endpoint_by_name(
    tmp_path: Path,
) -> None:
    # Two endpoints, declared in the other order than that of their names.
    # Neither is started: the ports are only written down.
    write_manifest(
        tmp_path,
        '[endpoints.zeta]\nkind = "managed"\nport = 9001\n'
        '[endpoints.alpha]\nkind = "managed"\nport = 9002\n',
    )
    expected = what_the_command_should_print(Workspace.load(tmp_path), "endpoint_status", {})

    typed = runner.invoke(app, ["endpoint", "status", "--project", str(tmp_path)])

    assert typed.output == expected
    assert typed.output == "alpha: stopped\nzeta: stopped\n"
    assert typed.exit_code == 0


def test_endpoint_status_of_a_name_that_is_no_endpoint_says_which_there_are(
    endpoint_workspace: Workspace,
) -> None:
    expected = what_the_command_should_print(
        endpoint_workspace, "endpoint_status", {"endpoint": "other"}
    )

    typed = runner.invoke(
        app, ["endpoint", "status", "other", "--project", str(endpoint_workspace.root)]
    )

    assert typed.output == expected
    assert typed.output == (
        f"Error: no endpoint named 'other' in {endpoint_workspace.manifest} (declared: main)\n"
    )
    assert typed.exit_code == 1


def test_endpoint_status_in_a_project_without_endpoints_is_an_error(tmp_path: Path) -> None:
    write_manifest(tmp_path, "")
    workspace = Workspace.load(tmp_path)
    expected = what_the_command_should_print(workspace, "endpoint_status", {})

    typed = runner.invoke(app, ["endpoint", "status", "--project", str(tmp_path)])

    assert typed.output == expected
    assert typed.output == f"Error: {workspace.manifest} declares no endpoints\n"
    assert typed.exit_code == 1


def test_endpoint_status_as_a_tool_tells_a_model_the_names_and_no_full_path(
    endpoint_workspace: Workspace,
) -> None:
    context = ToolContext(workspace=endpoint_workspace)

    asked_for_all = default_registry().run(context, "endpoint_status", {})
    asked_for_another = default_registry().run(context, "endpoint_status", {"endpoint": "other"})

    assert asked_for_all.ok
    assert asked_for_all.text == "main: stopped"
    # A name that is not an endpoint: the model is told which names there are.
    assert not asked_for_another.ok
    assert "no endpoint named 'other'" in asked_for_another.text
    assert "(declared: main)" in asked_for_another.text
    assert str(endpoint_workspace.root) not in asked_for_another.text


# ----- the debug mode ---------------------------------------------------------------------


def test_the_debug_log_says_where_an_error_of_a_tool_came_from(project: Workspace) -> None:
    # A line written into the change log by hand, which is not a decision.
    with project.change_log.open("a", encoding="utf-8") as stream:
        stream.write("not a decision\n")

    typed = runner.invoke(app, ["--debug", "proposal", "history", "--project", str(project.root)])

    # The command says what is wrong. In debug mode, the lines that follow
    # name the function that found it, though the error was raised inside
    # a tool and reached the command only as words.
    assert typed.exit_code == 1
    assert "Error: " in typed.output
    assert "show_history raised:" in typed.output
    assert "in read_change_log" in typed.output

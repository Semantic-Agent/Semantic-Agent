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

from semantic_agent.blocks import BlockStore, Selector, fetch_block
from semantic_agent.cli import app
from semantic_agent.endpoints import EndpointDriver
from semantic_agent.proposals import (
    accept_proposal,
    propose_add,
    propose_remove,
    reject_proposal,
)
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
    (["inspect", "library"], "inspect_ontology", {"ontology": "library"}),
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
    command = found.command.partition(" --")[0].split()
    # The words typed begin with the command. What follows it is what the
    # command is given, such as the name of an ontology after "inspect".
    assert words[: len(command)] == command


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


# ----- inspect ----------------------------------------------------------------------------

# An ontology with one of everything that `inspect` has words for: an
# import, a deprecated class and a deprecated property, a formula, a key, a
# chain of properties, and an individual.
PRESS_TTL = """\
@prefix : <http://example.org/press#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

<http://example.org/press> a owl:Ontology ; owl:imports <http://example.org/base> .

:Person a owl:Class ; owl:hasKey ( :email ) .
:Author a owl:Class ;
    rdfs:subClassOf :Person ,
        [ a owl:Restriction ; owl:onProperty :writes ; owl:someValuesFrom :Book ] .
:Book a owl:Class ; owl:disjointWith :Person .
:Scroll a owl:Class ; owl:deprecated true .

:writes a owl:ObjectProperty , owl:AsymmetricProperty ;
    rdfs:domain :Author ; rdfs:range :Book ; owl:inverseOf :writtenBy .
:writtenBy a owl:ObjectProperty .
:coAuthorOf a owl:ObjectProperty ; owl:propertyChainAxiom ( :writes :writtenBy ) .
:penned a owl:ObjectProperty ; owl:deprecated true ; owl:equivalentProperty :writes .
:email a owl:DatatypeProperty .

:anna a owl:NamedIndividual , :Author .
"""

# What `inspect press` prints, from its fourth line on. (The third line is
# the fingerprint, which the test reads from the ontology.)
PRESS_LISTING = """\
Imports (listed only, not loaded): http://example.org/base
Classes:
  Author  <http://example.org/press#Author>
      parents: Person
      subclass of: writes some Book
  Book  <http://example.org/press#Book>
      disjoint with: Person
  Person  <http://example.org/press#Person>
      disjoint with: Book
      key: email
  Scroll  <http://example.org/press#Scroll>  [deprecated]
Properties:
  coAuthorOf (object)  <http://example.org/press#coAuthorOf>
      chain: writes o writtenBy
  email (data)  <http://example.org/press#email>
  penned (object)  <http://example.org/press#penned>  [deprecated]
      equivalent to: writes
  writes (object, asymmetric)  <http://example.org/press#writes>
      domain: Author
      range: Book
      inverse of: writtenBy
      equivalent to: penned
  writtenBy (object)  <http://example.org/press#writtenBy>
      inverse of: writes
Individuals:
  anna  <http://example.org/press#anna>
      types: Author
"""


def take_novel_out(project: Workspace) -> None:
    """Accept a change that takes the class Novel out of the library ontology.

    After it the project keeps a removed list for the ontology, beside the
    file of added statements that it has already.
    """

    graph, fingerprint = project.load_graph("library")
    block, _outcome = fetch_block(
        BlockStore(project.blocks_dir),
        "library",
        graph,
        fingerprint,
        Selector(kind="entity", iri="http://example.org/lib#Novel"),
        project.root,
    )
    accept_proposal(project, propose_remove(project, block.id).id)


def test_inspect_prints_a_summary_then_every_thing_with_its_details(project: Workspace) -> None:
    (project.root / "press.ttl").write_text(PRESS_TTL, encoding="utf-8")
    workspace, _name = add_ontology(Workspace.load(project.root), project.root / "press.ttl")
    fingerprint = workspace.load_snapshot("press").content_hash

    typed = runner.invoke(app, ["inspect", "press", "--project", str(project.root)])

    assert typed.exit_code == 0
    assert typed.output == (
        "press: 4 classes, 5 properties, 1 individuals\n"
        "Ontology IRI: http://example.org/press\n"
        f"Fingerprint: {fingerprint[:12]}\n" + PRESS_LISTING
    )


def test_inspect_shows_a_person_the_full_paths_of_the_accepted_changes(
    project: Workspace,
) -> None:
    take_novel_out(project)
    expected = what_the_command_should_print(project, "inspect_ontology", {"ontology": "library"})

    typed = runner.invoke(app, ["inspect", "library", "--project", str(project.root)])

    assert typed.exit_code == 0
    assert typed.output == expected
    # The two files that hold the accepted changes, as they are on this disk.
    kept = project.root / ".semantic-space" / "ontologies" / "library"
    assert f"Added statements: {kept / 'accepted.ttl'}\n" in typed.output
    assert f"Removed statements: {kept / 'removed.json'}\n" in typed.output
    # What was accepted shows: Essay was put in, and Novel was taken out.
    assert "library: 2 classes, 0 properties, 0 individuals\n" in typed.output
    assert "  Essay  <http://example.org/lib#Essay>\n" in typed.output
    assert "Novel" not in typed.output


def test_inspect_as_a_tool_gives_a_model_no_full_path_of_the_project(project: Workspace) -> None:
    take_novel_out(project)
    context = ToolContext(workspace=Workspace.load(project.root))

    result = default_registry().run(context, "inspect_ontology", {"ontology": "library"})

    assert result.ok
    # The same lines as a person gets, with the project folder shortened.
    kept = "<workspace>/.semantic-space/ontologies/library"
    assert f"Added statements: {kept}/accepted.ttl\n" in result.text
    assert f"Removed statements: {kept}/removed.json\n" in result.text
    assert str(project.root) not in result.text


def test_inspect_of_a_name_that_is_not_an_ontology_of_the_project_is_an_error(
    project: Workspace,
) -> None:
    typed = runner.invoke(app, ["inspect", "papers", "--project", str(project.root)])

    assert typed.exit_code == 1
    # Nothing is listed; the error names the manifest and what it declares.
    assert typed.output == (
        f"Error: no ontology named 'papers' in {project.manifest} (declared: library)\n"
    )
    assert typed.output == what_the_command_should_print(
        project, "inspect_ontology", {"ontology": "papers"}
    )


def test_inspect_as_a_tool_tells_a_model_which_ontologies_the_project_has(
    project: Workspace,
) -> None:
    context = ToolContext(workspace=Workspace.load(project.root))

    result = default_registry().run(context, "inspect_ontology", {"ontology": "papers"})

    # The same words as a person gets, with the project folder shortened.
    # The model can try again with a name that exists.
    assert not result.ok
    assert result.text == (
        "no ontology named 'papers' in <workspace>/.semantic-space/config.toml (declared: library)"
    )


def test_inspect_of_an_ontology_whose_file_cannot_be_read_is_an_error(
    project: Workspace,
) -> None:
    # The manifest names a file that is not there.
    with project.manifest.open("a", encoding="utf-8") as manifest:
        manifest.write('\n[ontologies.lost]\nsource = "lost.ttl"\n')
    expected = what_the_command_should_print(project, "inspect_ontology", {"ontology": "lost"})

    typed = runner.invoke(app, ["inspect", "lost", "--project", str(project.root)])

    assert typed.exit_code == 1
    assert typed.output == expected
    # Nothing is listed; the error names the file, with its full path.
    assert typed.output.startswith(f"Error: cannot read {project.root / 'lost.ttl'}: ")
    assert typed.output.count("\n") == 1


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

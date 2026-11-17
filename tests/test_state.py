"""Tests for taking an ontology into a project: the tool's own copy of your file.

``semantic-agent add FILE`` copies the file into the project's workspace and
works from that copy, so the project does not depend on your file any more.
"""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_agent.cli import app
from semantic_agent.ontology import OntologyError
from semantic_agent.state import StateError, add_ontology, name_from
from semantic_agent.workspace import Workspace, create_manifest, manifest_path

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
    """A new, empty project, with the library ontology as a file of the user's."""

    create_manifest(tmp_path)  # what "semantic-agent init" does
    (tmp_path / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    return Workspace.load(tmp_path)


# ----- adding -----------------------------------------------------------------------------


def test_adding_copies_your_file_and_declares_the_ontology(project: Workspace) -> None:
    yours = project.root / "library.ttl"

    workspace, name = add_ontology(project, yours)

    assert name == "library"
    base = project.root / ".semantic-space" / "ontologies" / "library" / "base.ttl"
    assert base.read_text(encoding="utf-8") == LIBRARY_TTL  # an exact copy
    assert workspace.ontology_base("library") == base
    assert workspace.ontology_source("library") == base  # what the tool reads
    assert workspace.ontology_origin("library") == yours  # where it came from
    # The manifest names your file relative to the project folder, and keeps its comments.
    manifest = manifest_path(project.root).read_text(encoding="utf-8")
    assert '[ontologies.library]\nsource = "library.ttl"\n' in manifest
    assert "# Semantic Agent: the manifest of this project." in manifest


def test_the_project_no_longer_depends_on_your_file(project: Workspace) -> None:
    yours = project.root / "library.ttl"
    workspace, _name = add_ontology(project, yours)
    _graph, fingerprint = workspace.load_graph("library")

    # You edit your file, and then delete it.
    yours.write_text(LIBRARY_TTL + ":Essay a owl:Class .\n", encoding="utf-8")
    assert workspace.load_graph("library")[1] == fingerprint
    yours.unlink()

    graph, after = workspace.load_graph("library")
    assert after == fingerprint
    assert len(graph) == 3  # the three statements it had when it was added


def test_your_file_is_only_read(project: Workspace) -> None:
    yours = project.root / "library.ttl"
    modified_before = yours.stat().st_mtime_ns

    add_ontology(project, yours)

    assert yours.read_text(encoding="utf-8") == LIBRARY_TTL
    assert yours.stat().st_mtime_ns == modified_before


def test_an_ontology_can_be_given_a_name(project: Workspace) -> None:
    workspace, name = add_ontology(project, project.root / "library.ttl", name="books")

    assert name == "books"
    assert sorted(workspace.config.ontologies) == ["books"]
    assert workspace.ontology_base("books").name == "base.ttl"


def test_a_name_is_made_from_the_files_name() -> None:
    assert name_from(Path("CIDOC_CRM_v7.1.3.owl")) == "cidoc_crm_v7-1-3"
    assert name_from(Path("Pizza Menu.owl")) == "pizza-menu"
    with pytest.raises(StateError, match="give one with --name"):
        name_from(Path("本体.owl"))  # no letter or digit we can keep


def test_a_file_outside_the_project_can_be_added(
    project: Workspace, tmp_path_factory: pytest.TempPathFactory
) -> None:
    elsewhere = tmp_path_factory.mktemp("elsewhere") / "library.ttl"
    elsewhere.write_text(LIBRARY_TTL, encoding="utf-8")

    workspace, _name = add_ontology(project, elsewhere)

    # The manifest keeps the full path, as a note of where the ontology came from.
    assert workspace.ontology_origin("library") == elsewhere
    assert workspace.ontology_source("library").read_text(encoding="utf-8") == LIBRARY_TTL


def test_a_name_is_used_only_once(project: Workspace) -> None:
    workspace, _name = add_ontology(project, project.root / "library.ttl")

    with pytest.raises(StateError, match="already has an ontology named 'library'"):
        add_ontology(workspace, project.root / "library.ttl")


def test_a_name_that_cannot_be_used_is_refused_and_nothing_is_written(project: Workspace) -> None:
    before = manifest_path(project.root).read_text(encoding="utf-8")

    with pytest.raises(StateError, match="cannot be added as 'My Books'"):
        add_ontology(project, project.root / "library.ttl", name="My Books")

    assert manifest_path(project.root).read_text(encoding="utf-8") == before
    assert not (project.root / ".semantic-space" / "ontologies").exists()


def test_a_file_that_is_not_an_ontology_is_refused(project: Workspace) -> None:
    notes = project.root / "notes.ttl"
    notes.write_text("this is not turtle\n", encoding="utf-8")

    with pytest.raises(OntologyError, match="cannot parse"):
        add_ontology(project, notes)

    assert Workspace.load(project.root).config.ontologies == {}


# ----- the command ----------------------------------------------------------------------


def test_the_add_command(project: Workspace, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(project.root)  # run the commands inside the project

    added = runner.invoke(app, ["add", "library.ttl", "--name", "books"])

    assert added.exit_code == 0
    assert "Added ontology 'books': 2 classes, 0 properties, 0 individuals." in added.output
    assert "the tool's copy: .semantic-space/ontologies/books/base.ttl" in added.output
    assert "your file:       library.ttl  (only read, never changed)" in added.output
    # The other commands work on it at once.
    assert "books: 2 classes" in runner.invoke(app, ["inspect", "books"]).output
    status = runner.invoke(app, ["status"]).output
    assert "(the tool's copy of " in status


def test_the_add_command_reports_problems(project: Workspace) -> None:
    arguments = ["--project", str(project.root)]

    missing = runner.invoke(app, ["add", str(project.root / "nothing.owl"), *arguments])
    assert missing.exit_code == 1
    assert "cannot read" in missing.output

    runner.invoke(app, ["add", str(project.root / "library.ttl"), *arguments])
    twice = runner.invoke(app, ["add", str(project.root / "library.ttl"), *arguments])
    assert twice.exit_code == 1
    assert "already has an ontology named 'library'" in twice.output


def test_changes_are_accepted_onto_the_tools_copy(
    project: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(project.root)
    runner.invoke(app, ["add", "library.ttl"])

    proposed = runner.invoke(
        app, ["propose", "add", "library", "-"], input=":Essay a owl:Class .\n"
    )
    accepted = runner.invoke(app, ["proposal", "accept", proposed.output.split()[1]])

    assert accepted.exit_code == 0, accepted.output
    assert "Essay" in runner.invoke(app, ["inspect", "library"]).output
    # Neither your file nor the tool's copy of it was written to.
    assert (project.root / "library.ttl").read_text(encoding="utf-8") == LIBRARY_TTL
    base = project.root / ".semantic-space" / "ontologies" / "library" / "base.ttl"
    assert base.read_text(encoding="utf-8") == LIBRARY_TTL


def test_export_never_writes_over_your_file(
    project: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(project.root)
    runner.invoke(app, ["add", "library.ttl"])

    result = runner.invoke(app, ["export", "library", "--to", "library.ttl", "--force"])

    assert result.exit_code == 1
    assert "is your own file of 'library'" in result.output
    assert (project.root / "library.ttl").read_text(encoding="utf-8") == LIBRARY_TTL

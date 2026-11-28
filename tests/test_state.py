"""Tests for taking an ontology into a project: the tool's own copy of your file.

``semantic-agent add FILE`` copies the file into the project's workspace and
works from that copy, so the project does not depend on your file any more.
"""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_agent.cli import app
from semantic_agent.ontology import OntologyError
from semantic_agent.proposals import accept_proposal, propose_add
from semantic_agent.state import (
    StateError,
    add_ontology,
    name_from,
    read_state,
    state_problems,
)
from semantic_agent.workspace import Workspace, create_manifest, manifest_path, write_manifest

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


# ----- the summary of where each ontology stands ------------------------------------------


def accept_a_change(project: Workspace) -> None:
    """Propose the class Essay on the library ontology and accept it."""

    proposal = propose_add(project, "library", ":Essay a owl:Class .")
    accept_proposal(project, proposal.id)


def test_adding_writes_where_the_ontology_stands(project: Workspace) -> None:
    workspace, _name = add_ontology(project, project.root / "library.ttl")

    state = read_state(workspace)

    assert state is not None
    assert state.format == 1
    entry = state.ontologies["library"]
    _graph, fingerprint = workspace.load_graph("library")
    assert entry.base == fingerprint  # nothing accepted yet: the base is the whole of it
    assert entry.current == fingerprint
    assert entry.changes == 0
    assert state_problems(workspace) == []


def test_accepting_a_change_moves_the_summary_along(project: Workspace) -> None:
    workspace, _name = add_ontology(project, project.root / "library.ttl")
    before = read_state(workspace)
    assert before is not None

    accept_a_change(workspace)

    after = read_state(workspace)
    assert after is not None
    entry = after.ontologies["library"]
    assert entry.base == before.ontologies["library"].base  # the base never changes
    assert entry.current == workspace.load_graph("library")[1]
    assert entry.current != before.ontologies["library"].current
    assert entry.changes == 1
    assert state_problems(workspace) == []


def test_a_change_file_edited_by_hand_is_noticed(project: Workspace) -> None:
    workspace, _name = add_ontology(project, project.root / "library.ttl")
    accept_a_change(workspace)

    # Someone adds a line to the overlay with an editor.
    overlay = workspace.ontology_overlay("library")
    overlay.write_text(
        overlay.read_text(encoding="utf-8") + "<http://example.org/lib#Poem> a owl:Class .\n",
        encoding="utf-8",
    )

    assert state_problems(workspace) == [
        "the accepted changes of 'library' are not as Semantic Agent left them: "
        "a file was edited by hand, or a change was interrupted"
    ]


def test_a_changed_copy_is_noticed(project: Workspace) -> None:
    workspace, _name = add_ontology(project, project.root / "library.ttl")

    workspace.ontology_base("library").write_text(LIBRARY_TTL + "# edited\n", encoding="utf-8")

    assert state_problems(workspace) == [
        "the tool's own copy of 'library' (.semantic-space/ontologies/library/base.ttl) "
        "is not the file that was added"
    ]


def test_accepting_a_change_does_not_cover_up_a_changed_copy(project: Workspace) -> None:
    workspace, _name = add_ontology(project, project.root / "library.ttl")
    added = read_state(workspace)
    assert added is not None
    # Someone adds a class to the tool's own copy with an editor.
    workspace.ontology_base("library").write_text(
        LIBRARY_TTL + ":Poem a owl:Class .\n", encoding="utf-8"
    )

    accept_a_change(workspace)  # a change that has nothing to do with it

    # What is recorded as the base is still the file that was added, so the
    # difference is still reported.
    after = read_state(workspace)
    assert after is not None
    assert after.ontologies["library"].base == added.ontologies["library"].base
    assert state_problems(workspace) == [
        "the tool's own copy of 'library' (.semantic-space/ontologies/library/base.ttl) "
        "is not the file that was added"
    ]


def test_your_changed_file_is_noticed_if_the_tool_reads_it_directly(tmp_path: Path) -> None:
    # An ontology that is only declared in the manifest has no copy: your file is read.
    yours = tmp_path / "library.ttl"
    yours.write_text(LIBRARY_TTL, encoding="utf-8")
    write_manifest(tmp_path, '[ontologies.library]\nsource = "library.ttl"\n')
    workspace = Workspace.load(tmp_path)
    assert state_problems(workspace) == []  # nothing recorded yet, so nothing differs
    accept_a_change(workspace)  # the first accepted change records where it stands

    yours.write_text(LIBRARY_TTL + ":Poem a owl:Class .\n", encoding="utf-8")

    assert state_problems(workspace) == [
        "'library' is read from your file library.ttl, "
        "which has changed since the last change was accepted on it"
    ]


def test_your_file_read_directly_is_recorded_as_it_is_at_each_accepted_change(
    tmp_path: Path,
) -> None:
    # No copy is kept of an ontology that is only declared: the file is yours to edit.
    yours = tmp_path / "library.ttl"
    yours.write_text(LIBRARY_TTL, encoding="utf-8")
    write_manifest(tmp_path, '[ontologies.library]\nsource = "library.ttl"\n')
    workspace = Workspace.load(tmp_path)
    accept_a_change(workspace)
    yours.write_text(LIBRARY_TTL + ":Poem a owl:Class .\n", encoding="utf-8")

    letter = propose_add(workspace, "library", ":Letter a owl:Class .")
    accept_proposal(workspace, letter.id)

    # "Changed since the last change was accepted on it" is no longer the case.
    assert state_problems(workspace) == []


def test_a_command_warns_and_still_runs(
    project: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(project.root)
    runner.invoke(app, ["add", "library.ttl"])
    base = project.root / ".semantic-space" / "ontologies" / "library" / "base.ttl"
    base.write_text(LIBRARY_TTL + ":Poem a owl:Class .\n", encoding="utf-8")

    result = runner.invoke(app, ["inspect", "library"])

    assert result.exit_code == 0
    assert "Warning: the tool's own copy of 'library'" in result.output
    assert "'semantic-agent check' says what differs" in result.output
    assert "library: 3 classes" in result.output  # the command did its work


def test_a_workspace_of_a_newer_version_is_refused(
    project: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(project.root)
    runner.invoke(app, ["add", "library.ttl"])
    state_file = project.root / ".semantic-space" / "state.json"
    state_file.write_text(
        state_file.read_text(encoding="utf-8").replace('"format": 1', '"format": 2'),
        encoding="utf-8",
    )

    result = runner.invoke(app, ["status"])

    assert result.exit_code == 1
    assert "written by a newer version of Semantic Agent" in result.output

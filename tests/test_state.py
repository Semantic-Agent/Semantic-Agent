"""Tests for taking an ontology into a project: the tool's own copy of your file.

``semantic-agent add FILE`` copies the file into the project's workspace and
works from that copy, so the project does not depend on your file any more.
"""

import errno
import json
import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_agent import state as state_module
from semantic_agent.agents import AGENTS
from semantic_agent.blocks import BlockStore, Selector, fetch_block
from semantic_agent.cli import app
from semantic_agent.ontology import OntologyError
from semantic_agent.ontology.formats import write_safely
from semantic_agent.proposals import accept_proposal, propose_add, propose_remove
from semantic_agent.state import (
    StateError,
    add_ontology,
    name_from,
    read_state,
    remove_ontology,
    state_problems,
)
from semantic_agent.tools import Question, ToolContext, ToolResult, default_registry
from semantic_agent.workspace import (
    ManifestError,
    Workspace,
    create_manifest,
    manifest_path,
    write_manifest,
)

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


def state_json_cannot_be_written(patch: pytest.MonkeyPatch) -> None:
    """Make every writing of state.json fail, as on a full disk. Other files are written."""

    def write_unless_state_json(target: Path, content: bytes) -> None:
        if target.name == "state.json":
            raise OSError(errno.ENOSPC, "No space left on device")
        write_safely(target, content)

    patch.setattr("semantic_agent.state.write_safely", write_unless_state_json)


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


def test_adding_through_a_link_copies_the_file_it_points_to(project: Workspace) -> None:
    # "current.ttl" is a link to "v2.owl", which holds Turtle.
    original = project.root / "v2.owl"
    original.write_text(LIBRARY_TTL, encoding="utf-8")
    link = project.root / "current.ttl"
    link.symlink_to(original)

    workspace, name = add_ontology(project, link)

    # The manifest names the file the link points to. The copy has that
    # file's ending, which is where the tool looks for its copy.
    folder = project.root / ".semantic-space" / "ontologies" / "current"
    assert workspace.ontology_origin(name) == original
    assert [path.name for path in folder.iterdir()] == ["base.owl"]
    assert workspace.ontology_source(name) == folder / "base.owl"
    assert (folder / "base.owl").read_text(encoding="utf-8") == LIBRARY_TTL
    _graph, fingerprint = workspace.load_graph(name)

    # You change the original, and then delete it: the project does not change.
    original.write_text(LIBRARY_TTL + ":Essay a owl:Class .\n", encoding="utf-8")
    assert workspace.load_graph(name)[1] == fingerprint
    original.unlink()
    graph, after = workspace.load_graph(name)
    assert after == fingerprint
    assert len(graph) == 3  # the three statements it had when it was added
    assert state_problems(workspace) == []


def test_a_name_is_used_only_once(project: Workspace) -> None:
    workspace, _name = add_ontology(project, project.root / "library.ttl")

    with pytest.raises(StateError, match="already has an ontology named 'library'"):
        add_ontology(workspace, project.root / "library.ttl")


# Two ontologies that share nothing but the class Scroll, to be added one
# after the other under the same name.
FIRST_TTL = """\
@prefix : <http://example.org/shelf#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .

:FirstThing a owl:Class .
:Scroll a owl:Class .
"""
SECOND_TTL = """\
@prefix : <http://example.org/shelf#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .

:SecondThing a owl:Class .
:Scroll a owl:Class .
"""
SHELF = "http://example.org/shelf#"


def classes_of(workspace: Workspace, name: str) -> list[str]:
    """The classes of an ontology as it stands, by the last part of their IRIs."""

    ontology = workspace.load_snapshot(name).ontology
    return sorted(iri.removeprefix(SHELF) for iri in ontology.classes)


def test_a_name_is_not_given_again_while_its_folder_holds_accepted_additions(
    project: Workspace,
) -> None:
    (project.root / "first.ttl").write_text(FIRST_TTL, encoding="utf-8")
    (project.root / "second.ttl").write_text(SECOND_TTL, encoding="utf-8")
    workspace, _name = add_ontology(project, project.root / "first.ttl", name="shelf")
    accept_proposal(workspace, propose_add(workspace, "shelf", ":AddedThing a owl:Class .").id)
    # "semantic-agent init --force" writes a new manifest: the ontology is no
    # longer declared, but its folder, with the accepted addition, is still there.
    create_manifest(project.root, force=True)
    emptied = Workspace.load(project.root)
    folder = emptied.ontology_dir("shelf")

    with pytest.raises(StateError) as refusal:
        add_ontology(emptied, project.root / "second.ttl", name="shelf")

    assert "the folder .semantic-space/ontologies/shelf is left from an earlier ontology" in str(
        refusal.value
    )
    assert "Move the folder away" in str(refusal.value)
    # Nothing was written: the folder is as the first ontology left it.
    assert (folder / "base.ttl").read_text(encoding="utf-8") == FIRST_TTL
    assert "AddedThing" in (folder / "accepted.ttl").read_text(encoding="utf-8")
    assert Workspace.load(project.root).config.ontologies == {}

    # With the folder moved away, the name is free: the new ontology holds
    # the second file and nothing of the first one or its changes.
    folder.rename(folder.with_name("shelf-before"))
    workspace, _name = add_ontology(emptied, project.root / "second.ttl", name="shelf")
    assert classes_of(workspace, "shelf") == ["Scroll", "SecondThing"]
    assert state_problems(workspace) == []


def test_a_name_is_not_given_again_while_its_folder_holds_accepted_removals(
    project: Workspace,
) -> None:
    (project.root / "first.ttl").write_text(FIRST_TTL, encoding="utf-8")
    (project.root / "second.ttl").write_text(SECOND_TTL, encoding="utf-8")
    before = manifest_path(project.root).read_text(encoding="utf-8")
    workspace, _name = add_ontology(project, project.root / "first.ttl", name="shelf")
    # The class Scroll is taken out of the first ontology.
    graph, fingerprint = workspace.load_graph("shelf")
    scroll, _outcome = fetch_block(
        BlockStore(workspace.blocks_dir),
        "shelf",
        graph,
        fingerprint,
        Selector(kind="entity", iri=SHELF + "Scroll"),
        workspace.root,
    )
    accept_proposal(workspace, propose_remove(workspace, scroll.id).id)
    assert classes_of(workspace, "shelf") == ["FirstThing"]
    # Someone takes the ontology out of the manifest with an editor.
    manifest_path(project.root).write_text(before, encoding="utf-8")
    emptied = Workspace.load(project.root)

    # The second file has a class Scroll too. The removed list of the first
    # ontology would take it out of the second one.
    with pytest.raises(StateError, match=r"holds its accepted changes \(removed.json\)"):
        add_ontology(emptied, project.root / "second.ttl", name="shelf")

    assert Workspace.load(project.root).config.ontologies == {}


def test_a_state_json_that_cannot_be_written_is_reported(
    project: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_file = project.space / "state.json"

    with monkeypatch.context() as patch:
        state_json_cannot_be_written(patch)
        with pytest.raises(StateError) as raised:
            add_ontology(project, project.root / "library.ttl")

    # The message names the file, says why, and says what to do.
    message = str(raised.value)
    assert message.startswith(f"cannot write {state_file}: No space left on device")
    assert "run the command again" in message


def test_an_add_that_stopped_before_its_last_step_can_be_run_again(
    project: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    yours = project.root / "library.ttl"

    # The last step of adding writes state.json. The first time, it fails.
    with monkeypatch.context() as patch:
        state_json_cannot_be_written(patch)
        with pytest.raises(StateError, match="No space left"):
            add_ontology(project, yours)
    # The copy and the entry in the manifest are there, the summary is not.
    stopped = Workspace.load(project.root)
    assert stopped.ontology_base("library").is_file()
    assert read_state(stopped) is None

    # The same command again finishes the work.
    workspace, name = add_ontology(project, yours)

    assert name == "library"
    state = read_state(workspace)
    assert state is not None
    assert state.ontologies["library"].changes == 0
    assert state_problems(workspace) == []
    assert workspace.ontology_base("library").read_text(encoding="utf-8") == LIBRARY_TTL


def test_an_add_that_stopped_is_not_finished_with_another_file(
    project: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    yours = project.root / "library.ttl"

    with monkeypatch.context() as patch:
        state_json_cannot_be_written(patch)
        with pytest.raises(StateError, match="No space left"):
            add_ontology(project, yours)

    # The file has changed since: it is no longer what the tool copied.
    yours.write_text(LIBRARY_TTL + ":Essay a owl:Class .\n", encoding="utf-8")

    with pytest.raises(StateError, match="already has an ontology named 'library'"):
        add_ontology(project, yours)

    stopped = Workspace.load(project.root)
    assert stopped.ontology_base("library").read_text(encoding="utf-8") == LIBRARY_TTL
    assert read_state(stopped) is None


def test_a_name_that_cannot_be_used_is_refused_and_nothing_is_written(project: Workspace) -> None:
    before = manifest_path(project.root).read_text(encoding="utf-8")

    with pytest.raises(StateError, match="cannot be added as 'My Books'"):
        add_ontology(project, project.root / "library.ttl", name="My Books")

    assert manifest_path(project.root).read_text(encoding="utf-8") == before
    assert not (project.root / ".semantic-space" / "ontologies").exists()


def test_an_ontology_is_not_added_to_a_manifest_in_another_encoding(project: Workspace) -> None:
    # An editor saved the manifest as Latin-1: the "ë" is one byte that is not UTF-8.
    in_latin_1 = '[you]\nname = "Zoë"\n'.encode("latin-1")
    manifest_path(project.root).write_bytes(in_latin_1)

    # The manifest is read twice on the way: to load the project, and to
    # write the new ontology into its text. Both say the same.
    with pytest.raises(ManifestError, match=r"config\.toml: it is not text in UTF-8"):
        add_ontology(project, project.root / "library.ttl")
    with pytest.raises(StateError, match=r"config\.toml: it is not text in UTF-8"):
        state_module._manifest_with(project, "library", "library.ttl")

    assert manifest_path(project.root).read_bytes() == in_latin_1
    assert not (project.root / ".semantic-space" / "ontologies").exists()


def test_a_json_ld_file_with_a_named_graph_is_refused(project: Workspace) -> None:
    # The same class twice: once in a graph with a name, once in the file's
    # default graph. Only the second can be an ontology here.
    in_a_named_graph = project.root / "named.jsonld"
    in_a_named_graph.write_text(
        '{"@context": {"owl": "http://www.w3.org/2002/07/owl#"},'
        ' "@id": "http://example.org/graph1",'
        ' "@graph": [{"@id": "http://example.org/x#Paper", "@type": "owl:Class"}]}\n',
        encoding="utf-8",
    )
    in_the_default_graph = project.root / "plain.jsonld"
    in_the_default_graph.write_text(
        '{"@context": {"owl": "http://www.w3.org/2002/07/owl#"},'
        ' "@graph": [{"@id": "http://example.org/x#Paper", "@type": "owl:Class"}]}\n',
        encoding="utf-8",
    )

    with pytest.raises(OntologyError, match="holds statements in a named graph"):
        add_ontology(project, in_a_named_graph)
    assert Workspace.load(project.root).config.ontologies == {}
    assert not (project.root / ".semantic-space" / "ontologies").exists()

    workspace, name = add_ontology(project, in_the_default_graph)
    assert list(workspace.load_snapshot(name).ontology.classes) == ["http://example.org/x#Paper"]


# The class Book, named by a relative IRI: with no base, and with one.
RELATIVE_TTL = """\
@prefix : <#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .

:Book a owl:Class .
"""
BASED_TTL = "@base <http://example.org/lib> .\n" + RELATIVE_TTL


def test_a_file_with_relative_iris_and_no_base_is_not_added(project: Workspace) -> None:
    yours = project.root / "relative.ttl"
    yours.write_text(RELATIVE_TTL, encoding="utf-8")

    with pytest.raises(OntologyError, match="it uses relative IRIs, such as <#Book>"):
        add_ontology(project, yours)

    assert Workspace.load(project.root).config.ontologies == {}
    assert not (project.root / ".semantic-space" / "ontologies").exists()


def test_a_project_gives_the_same_iris_after_it_was_moved(project: Workspace) -> None:
    yours = project.root / "based.ttl"
    yours.write_text(BASED_TTL, encoding="utf-8")
    workspace, name = add_ontology(project, yours)
    before = list(workspace.load_snapshot(name).ontology.classes)
    assert before == ["http://example.org/lib#Book"]

    # The whole project folder is moved, as it lies elsewhere on another machine.
    moved = project.root.with_name("moved")
    project.root.rename(moved)

    assert list(Workspace.load(moved).load_snapshot(name).ontology.classes) == before


def test_a_project_refuses_relative_iris_the_same_after_it_was_moved(tmp_path: Path) -> None:
    # An ontology that is only declared in the manifest was never checked by 'add'.
    root = tmp_path / "project"
    root.mkdir()
    (root / "relative.ttl").write_text(RELATIVE_TTL, encoding="utf-8")
    write_manifest(root, '[ontologies.relative]\nsource = "relative.ttl"\n')

    def refusal_in(folder: Path) -> str:
        with pytest.raises(OntologyError) as refusal:
            Workspace.load(folder).load_snapshot("relative")
        return str(refusal.value).replace(str(folder), "PROJECT")

    before = refusal_in(root)
    moved = tmp_path / "moved"
    root.rename(moved)

    assert before.startswith("cannot read PROJECT/relative.ttl: it uses relative IRIs")
    assert refusal_in(moved) == before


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


def test_the_add_command_reports_a_state_json_that_cannot_be_written(
    project: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(project.root)
    state_json_cannot_be_written(monkeypatch)

    added = runner.invoke(app, ["add", "library.ttl"])

    # A message, and not an OSError.
    assert added.exit_code == 1
    assert added.output.startswith("Error: cannot write ")
    assert "state.json: No space left on device" in added.output


def test_the_add_command_names_the_copy_it_made_through_a_link(
    project: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(project.root)
    (project.root / "v2.owl").write_text(LIBRARY_TTL, encoding="utf-8")
    (project.root / "current.ttl").symlink_to(project.root / "v2.owl")

    added = runner.invoke(app, ["add", "current.ttl"])

    assert added.exit_code == 0
    assert "the tool's copy: .semantic-space/ontologies/current/base.owl" in added.output
    assert (project.root / ".semantic-space/ontologies/current/base.owl").is_file()
    assert "your file:       v2.owl  (only read, never changed)" in added.output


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


def test_a_state_json_saved_in_another_encoding_is_reported(project: Workspace) -> None:
    workspace, _name = add_ontology(project, project.root / "library.ttl")
    # An editor saved the file as Latin-1: the "é" is one byte, which is not UTF-8.
    state_file = workspace.space / "state.json"
    state_file.write_bytes('{"format": 1, "note": "vérifié"}'.encode("latin-1"))

    with pytest.raises(StateError, match="it is not text in UTF-8") as raised:
        read_state(workspace)

    assert str(state_file) in str(raised.value)  # the message names the file


def test_a_newer_version_is_named_even_if_it_writes_things_this_one_does_not_know(
    project: Workspace,
) -> None:
    workspace, _name = add_ontology(project, project.root / "library.ttl")
    # A later layout: its number is higher, and it has a field of its own,
    # in the file and in every ontology's entry.
    state_file = workspace.space / "state.json"
    stored = json.loads(state_file.read_text(encoding="utf-8"))
    stored["format"] = 2
    stored["written_by"] = "Semantic Agent 2.0"
    stored["ontologies"]["library"]["verified"] = 3
    state_file.write_text(json.dumps(stored), encoding="utf-8")

    with pytest.raises(StateError) as raised:
        read_state(workspace)

    # The file is not damaged: it is newer. The message says so, and does
    # not call it "not valid".
    message = str(raised.value)
    assert "written by a newer version of Semantic Agent (layout 2;" in message
    assert "not valid" not in message


# ----- taking an ontology out again -------------------------------------------------------
#
# ``semantic-agent remove NAME`` is the other half of ``add``. Nothing is
# lost: what the project kept of the ontology is moved aside, and the
# user's own file is not touched.


def test_removing_takes_the_ontology_out_and_keeps_what_the_project_had_of_it(
    project: Workspace,
) -> None:
    add_ontology(project, project.root / "library.ttl")
    accept_a_change(Workspace.load(project.root))  # so that there is an overlay to keep
    before = (project.root / "library.ttl").read_text(encoding="utf-8")

    removed = remove_ontology(Workspace.load(project.root), "library")

    after = Workspace.load(project.root)
    # The project no longer has the ontology, in the manifest or in state.json.
    assert after.config.ontologies == {}
    state = read_state(after)
    assert state is not None
    assert "library" not in state.ontologies
    # Its folder was moved aside whole: the tool's copy and the accepted change.
    kept = project.space / "removed" / "library"
    assert removed.kept == kept
    assert removed.changes == 1
    assert sorted(path.name for path in kept.iterdir()) == ["accepted.ttl", "base.ttl"]
    assert not project.ontology_dir("library").exists()
    # The user's own file is as it was.
    assert (project.root / "library.ttl").read_text(encoding="utf-8") == before


def test_a_removed_ontology_can_be_added_again_under_the_same_name(project: Workspace) -> None:
    add_ontology(project, project.root / "library.ttl")
    accept_a_change(Workspace.load(project.root))
    remove_ontology(Workspace.load(project.root), "library")

    # The name is free again: the accepted changes of before went with the folder.
    again, name = add_ontology(Workspace.load(project.root), project.root / "library.ttl")
    assert name == "library"
    classes = again.load_snapshot("library").ontology.classes
    assert sorted(iri.rpartition("#")[2] for iri in classes) == ["Book", "Novel"]  # no Essay

    # Removed a second time, the folder gets the day and the time in its name.
    second = remove_ontology(again, "library")
    assert second.kept is not None
    assert re.fullmatch(r"library-\d{8}-\d{6}", second.kept.name)
    assert (project.space / "removed" / "library" / "accepted.ttl").is_file()  # the first one


def test_the_remove_command_says_what_it_did_and_where_everything_went(
    project: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(project.root)
    runner.invoke(app, ["add", "library.ttl"])
    accept_a_change(Workspace.load(project.root))

    removed = runner.invoke(app, ["remove", "library"])

    assert removed.exit_code == 0
    # One proposal names the ontology: the one that was accepted.
    assert removed.output == (
        "Removed ontology 'library' from the project.\n"
        "  kept:      .semantic-space/removed/library  "
        "(the tool's copy, and 1 accepted change(s))\n"
        "  your file: library.ttl  (not touched)\n"
        "  0 block(s) and 1 proposal(s) that name 'library' stay in the project, as records.\n"
    )
    # The other commands no longer know it.
    assert "no ontology named 'library'" in runner.invoke(app, ["inspect", "library"]).output


def test_the_remove_command_leaves_out_the_line_about_records_when_there_are_none(
    project: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(project.root)
    runner.invoke(app, ["add", "library.ttl"])

    removed = runner.invoke(app, ["remove", "library"])

    assert removed.output == (
        "Removed ontology 'library' from the project.\n"
        "  kept:      .semantic-space/removed/library  "
        "(the tool's copy, and 0 accepted change(s))\n"
        "  your file: library.ttl  (not touched)\n"
    )


def test_blocks_and_proposals_of_a_removed_ontology_stay_as_records(project: Workspace) -> None:
    workspace, _name = add_ontology(project, project.root / "library.ttl")
    graph, fingerprint = workspace.load_graph("library")
    fetch_block(
        BlockStore(workspace.blocks_dir),
        "library",
        graph,
        fingerprint,
        Selector(kind="entity", iri="http://example.org/lib#Book"),
        workspace.root,
    )
    waiting = propose_add(workspace, "library", ":Essay a owl:Class .")
    arguments = ["--project", str(project.root)]

    removed = runner.invoke(app, ["remove", "library", *arguments])

    assert "1 block(s) and 1 proposal(s) that name 'library' stay in the project" in removed.output
    assert "library" in runner.invoke(app, ["block", "list", *arguments]).output
    assert waiting.id in runner.invoke(app, ["proposal", "list", *arguments]).output
    # The open proposal stays open, and can no longer be accepted.
    accepted = runner.invoke(app, ["proposal", "accept", waiting.id, "--by", "ann", *arguments])
    assert accepted.exit_code == 1
    assert "no ontology named 'library'" in accepted.output


def test_an_ontology_the_project_does_not_have_cannot_be_removed(project: Workspace) -> None:
    removed = runner.invoke(app, ["remove", "papers", "--project", str(project.root)])

    assert removed.exit_code == 1
    assert removed.output.startswith("Error: no ontology named 'papers' in ")
    assert not (project.space / "removed").exists()


def test_an_ontology_that_is_read_directly_is_removed_without_a_folder(tmp_path: Path) -> None:
    # Declared by hand and never added: the tool has no copy of it.
    (tmp_path / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    write_manifest(tmp_path, '[ontologies.library]\nsource = "library.ttl"\n')

    removed = runner.invoke(app, ["remove", "library", "--project", str(tmp_path)])

    assert removed.exit_code == 0
    assert removed.output == (
        "Removed ontology 'library' from the project.\n  your file: library.ttl  (not touched)\n"
    )
    assert (tmp_path / "library.ttl").is_file()
    assert Workspace.load(tmp_path).config.ontologies == {}


# ----- the tool: the assistant asks to add an ontology, and is run only after a yes ---------
#
# ``add_ontology`` does what the command does. It reads a file from anywhere
# on the user's disk, which reaches outside the project, so for a model it is
# run only after the user's yes.


class User:
    """Stands in for the user at the keyboard: answers each question with the next answer."""

    def __init__(self, *answers: str) -> None:
        self.answers = list(answers)
        self.asked: list[Question] = []

    def ask(self, question: Question) -> str:
        self.asked.append(question)
        return self.answers.pop(0)


def in_a_chat(project: Workspace, user: User) -> ToolContext:
    """The context of a tool that the assistant calls in a chat with this user."""

    return ToolContext(workspace=Workspace.load(project.root), mode="manual", ask=user.ask)


def test_the_add_command_prints_what_its_tool_gives(
    project: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(project.root)
    (project.root / "shelf.ttl").write_text(LIBRARY_TTL, encoding="utf-8")

    by_the_tool = default_registry().run_for_a_person(
        ToolContext(workspace=project), "add_ontology", {"file": "library.ttl", "name": "books"}
    )
    typed = runner.invoke(app, ["add", "shelf.ttl", "--name", "shelf"])

    # The same three lines, each about its own ontology.
    assert by_the_tool == ToolResult(
        ok=True,
        text=(
            "Added ontology 'books': 2 classes, 0 properties, 0 individuals.\n"
            "  the tool's copy: .semantic-space/ontologies/books/base.ttl\n"
            "  your file:       library.ttl  (only read, never changed)"
        ),
    )
    assert typed.output == (
        by_the_tool.text.replace("books", "shelf").replace("library.ttl", "shelf.ttl") + "\n"
    )


def test_the_assistant_adds_an_ontology_only_after_the_users_yes(
    project: Workspace, tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The program runs in another folder than the project's.
    monkeypatch.chdir(tmp_path_factory.mktemp("elsewhere"))
    user = User("yes")

    result = default_registry().run(
        in_a_chat(project, user), "add_ontology", {"file": "library.ttl"}
    )

    # A path without a folder in front is counted from the project folder.
    # The user is shown the file with its full path, the name the ontology
    # would get, and nothing above the question.
    (question,) = user.asked
    assert question.shown == ""
    assert question.line == (
        f"The assistant asks to add the file {project.root / 'library.ttl'} to the project, "
        "as the ontology 'library'."
    )
    # After the yes the assistant reads the command's three lines. The path
    # of the user's file is written for a model: without the project's folder.
    assert result.ok
    assert result.text == (
        "Added ontology 'library': 2 classes, 0 properties, 0 individuals.\n"
        "  the tool's copy: .semantic-space/ontologies/library/base.ttl\n"
        "  your file:       library.ttl  (only read, never changed)"
    )
    assert "library" in Workspace.load(project.root).config.ontologies


@pytest.mark.parametrize(
    ("answer", "told"),
    [
        ("no", "The user said no: the file 'library.ttl' was not added."),
        ("", "The user did not decide: the file 'library.ttl' was not added."),
        (
            "call it books",
            'The user did not say yes, and wrote: "call it books". '
            "The file 'library.ttl' was not added.",
        ),
    ],
)
def test_without_a_yes_nothing_is_added_and_the_assistant_is_told(
    project: Workspace, answer: str, told: str
) -> None:
    result = default_registry().run(
        in_a_chat(project, User(answer)), "add_ontology", {"file": "library.ttl"}
    )

    assert result == ToolResult(ok=False, text=told)
    assert Workspace.load(project.root).config.ontologies == {}
    assert not project.ontology_dir("library").exists()


def test_what_cannot_be_added_is_refused_before_the_user_is_asked(project: Workspace) -> None:
    add_ontology(project, project.root / "library.ttl")
    (project.root / "notes.ttl").write_text("This is not an ontology.", encoding="utf-8")
    user = User()  # any question would find no answer, and fail the test
    context = in_a_chat(project, user)

    # The name is taken. A model is told the argument, not an option of the command.
    taken = default_registry().run(context, "add_ontology", {"file": "library.ttl"})
    assert taken == ToolResult(
        ok=False,
        text=(
            "the project already has an ontology named 'library'; "
            "choose another name with the argument name"
        ),
    )
    # The file is not an ontology, or is not there.
    not_one = default_registry().run(context, "add_ontology", {"file": "notes.ttl"})
    missing = default_registry().run(context, "add_ontology", {"file": "nothing.owl"})
    assert not not_one.ok
    assert not missing.ok
    assert "cannot read" in missing.text
    assert user.asked == []
    assert sorted(Workspace.load(project.root).config.ontologies) == ["library"]


def test_a_person_is_still_told_the_option_for_a_name_that_is_taken(project: Workspace) -> None:
    add_ontology(project, project.root / "library.ttl")

    with pytest.raises(StateError) as taken:
        add_ontology(Workspace.load(project.root), project.root / "library.ttl")

    assert str(taken.value) == (
        "the project already has an ontology named 'library'; choose another name with --name"
    )
    assert taken.value.for_a_model.endswith("choose another name with the argument name")


def test_where_nobody_can_be_asked_nothing_is_added_for_a_model(project: Workspace) -> None:
    context = ToolContext(workspace=project, mode="-p")

    result = default_registry().run(context, "add_ontology", {"file": "library.ttl"})

    assert result.text == (
        "add_ontology is not run in -p mode: nobody is there to ask. "
        "A person can do it with 'semantic-agent add'"
    )
    assert Workspace.load(project.root).config.ontologies == {}


def test_only_the_assistant_has_add_ontology() -> None:
    assert [agent.name for agent in AGENTS.values() if "add_ontology" in agent.tools] == [
        "assistant"
    ]

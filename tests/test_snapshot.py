"""Tests for snapshots and the overlay file of accepted changes.

A snapshot holds an ontology's records and Python classes together. The
overlay is a second, optional Turtle file whose triples are read on top of
the original ontology file.
"""

import os
from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_agent.cli import app
from semantic_agent.debug import DETAIL
from semantic_agent.endpoints import EndpointDriver
from semantic_agent.ontology import OntologyError, load_snapshot
from semantic_agent.ontology import snapshot as snapshot_module
from semantic_agent.ontology.loader import load_ontology
from semantic_agent.workspace import Workspace, manifest_path, write_manifest

runner = CliRunner()

NS = "http://example.org/lib#"  # every name in the test ontology starts with this

# The original ontology: two classes and one property. (5 triples)
LIBRARY_TTL = """\
@prefix : <http://example.org/lib#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

:Person a owl:Class .
:Book a owl:Class .
:writes a owl:ObjectProperty ; rdfs:domain :Person ; rdfs:range :Book .
"""

# An accepted change: one new class, a kind of Book. (2 triples)
OVERLAY_TTL = """\
@prefix : <http://example.org/lib#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

:Novel a owl:Class ; rdfs:subClassOf :Book .
"""


def write(path: Path, text: str) -> Path:
    """Create the file ``path`` (and its folder) containing ``text``; return the path."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


# ----- snapshots ----------------------------------------------------------------


def test_snapshot_holds_records_and_classes_with_one_fingerprint(tmp_path: Path) -> None:
    snapshot = load_snapshot(write(tmp_path / "library.ttl", LIBRARY_TTL))

    # Both forms describe the same two classes...
    assert sorted(snapshot.ontology.classes) == [NS + "Book", NS + "Person"]
    assert sorted(snapshot.classes.models) == [NS + "Book", NS + "Person"]
    # ...and carry the same fingerprint as the snapshot itself.
    assert snapshot.ontology.content_hash == snapshot.content_hash
    assert snapshot.classes.content_hash == snapshot.content_hash


def test_overlay_is_read_on_top_of_the_original_file(tmp_path: Path) -> None:
    source = write(tmp_path / "library.ttl", LIBRARY_TTL)
    overlay = write(tmp_path / "library.accepted.ttl", OVERLAY_TTL)

    snapshot = load_snapshot(source, overlay)

    # The new class appears in the records, with its parent from the original file...
    assert snapshot.ontology.classes[NS + "Novel"].parents == (NS + "Book",)
    # ...and as a Python class that inherits from the original one.
    novel = snapshot.classes.models[NS + "Novel"]
    assert issubclass(novel, snapshot.classes.models[NS + "Book"])


def test_fingerprint_changes_when_the_overlay_changes(tmp_path: Path) -> None:
    source = write(tmp_path / "library.ttl", LIBRARY_TTL)
    overlay = tmp_path / "library.accepted.ttl"

    without_overlay = load_snapshot(source)
    # Naming an overlay that does not exist yet is the same as having none.
    with_missing_overlay = load_snapshot(source, overlay)
    write(overlay, OVERLAY_TTL)
    with_overlay = load_snapshot(source, overlay)

    assert with_missing_overlay.content_hash == without_overlay.content_hash
    assert with_overlay.content_hash != without_overlay.content_hash


def test_original_file_is_never_modified(tmp_path: Path) -> None:
    source = write(tmp_path / "library.ttl", LIBRARY_TTL)
    overlay = write(tmp_path / "library.accepted.ttl", OVERLAY_TTL)

    load_snapshot(source, overlay)

    assert source.read_text(encoding="utf-8") == LIBRARY_TTL


def test_broken_overlay_is_reported_by_name(tmp_path: Path) -> None:
    source = write(tmp_path / "library.ttl", LIBRARY_TTL)
    overlay = write(tmp_path / "library.accepted.ttl", "this is not turtle\n")

    with pytest.raises(OntologyError, match=r"cannot parse .*library\.accepted\.ttl"):
        load_snapshot(source, overlay)


# ----- where the overlay lives ----------------------------------------------------


def test_overlay_is_kept_in_the_workspace_under_the_ontologys_name(tmp_path: Path) -> None:
    write_manifest(tmp_path, '[ontologies.library]\nsource = "ontologies/library.owl"\n')
    workspace = Workspace.load(tmp_path)

    assert workspace.ontology_overlay("library") == (
        tmp_path / ".semantic-space" / "ontologies" / "library" / "accepted.ttl"
    )


# ----- the commands and the endpoint see the overlay too -------------------------


def make_workspace(root: Path) -> None:
    """Create a workspace in ``root`` with the library ontology and an overlay."""

    write(root / "library.ttl", LIBRARY_TTL)
    write(root / ".semantic-space" / "ontologies" / "library" / "accepted.ttl", OVERLAY_TTL)
    # "a" adds to a manifest that is there already, and makes one otherwise.
    with manifest_path(root).open("a", encoding="utf-8") as manifest:
        manifest.write('[ontologies.library]\nsource = "library.ttl"\n')


def test_inspect_and_schema_include_accepted_changes(tmp_path: Path) -> None:
    make_workspace(tmp_path)

    inspected = runner.invoke(app, ["inspect", "library", "--project", str(tmp_path)])
    assert inspected.exit_code == 0
    assert "library: 3 classes" in inspected.output
    assert "Added statements: " in inspected.output
    assert f"  Novel  <{NS}Novel>\n      subclass of: Book\n" in inspected.output

    schema = runner.invoke(app, ["schema", "library", "Novel", "--project", str(tmp_path)])
    assert schema.exit_code == 0
    assert '"title": "Novel"' in schema.output


@pytest.mark.usefixtures("oxigraph_installed")
def test_endpoint_up_loads_the_overlay_into_the_same_graph(
    driver: EndpointDriver, endpoint_workspace: Workspace
) -> None:
    make_workspace(endpoint_workspace.root)
    arguments = ["endpoint", "up", "--project", str(endpoint_workspace.root)]

    first = runner.invoke(app, arguments)
    assert first.exit_code == 0
    assert "loaded library: 7 triples" in first.output

    # Running it again must give the same graph, not a bigger one.
    second = runner.invoke(app, arguments)
    assert "loaded library: 7 triples" in second.output
    assert driver.status().running is True


# ----- kept in memory -------------------------------------------------------------


@pytest.fixture
def loaded(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """The files that were really read into records, in their order."""

    files: list[Path] = []

    def load(source: Path, overlay: Path | None, removed: Path | None) -> object:
        files.append(source)
        return load_ontology(source, overlay, removed)

    monkeypatch.setattr(snapshot_module, "load_ontology", load)
    return files


def test_an_ontology_that_did_not_change_is_read_once(tmp_path: Path, loaded: list[Path]) -> None:
    library = write(tmp_path / "library.ttl", LIBRARY_TTL)

    first = load_snapshot(library)
    second = load_snapshot(library)

    assert second is first
    assert loaded == [library]


def test_a_change_to_any_of_its_files_is_seen_at_once(tmp_path: Path, loaded: list[Path]) -> None:
    library = write(tmp_path / "library.ttl", LIBRARY_TTL)
    overlay = tmp_path / "accepted.ttl"
    before = load_snapshot(library, overlay)

    # An accepted change comes into being, and then the original is edited.
    write(overlay, OVERLAY_TTL)
    accepted = load_snapshot(library, overlay)
    write(library, LIBRARY_TTL + ":Map a owl:Class .\n")
    edited = load_snapshot(library, overlay)

    assert NS + "Novel" not in before.ontology.classes
    assert NS + "Novel" in accepted.ontology.classes
    assert NS + "Map" in edited.ontology.classes
    assert len(loaded) == 3


def test_a_change_of_the_same_length_at_the_same_moment_is_seen_too(
    tmp_path: Path, loaded: list[Path]
) -> None:
    # The bytes count, not the size of the file or when it was saved.
    library = write(tmp_path / "library.ttl", LIBRARY_TTL)
    load_snapshot(library)
    saved_at = library.stat().st_mtime_ns

    write(library, LIBRARY_TTL.replace(":Book a", ":Boat a"))
    os.utime(library, ns=(saved_at, saved_at))

    assert NS + "Boat" in load_snapshot(library).ontology.classes


def test_the_last_two_ontologies_stay_and_the_one_before_is_let_go(
    tmp_path: Path, loaded: list[Path]
) -> None:
    one, two, three = (write(tmp_path / f"{n}.ttl", LIBRARY_TTL) for n in ("one", "two", "three"))

    for file in (one, two, one, three, one, two):
        load_snapshot(file)

    # `two` was used least recently when `three` came, so it was read again.
    assert loaded == [one, two, three, two]


def test_the_detailed_log_says_that_it_was_in_memory(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    library = write(tmp_path / "library.ttl", LIBRARY_TTL)
    load_snapshot(library)

    with caplog.at_level(DETAIL, logger="semantic_agent"):
        load_snapshot(library)

    (line,) = caplog.messages
    assert "is as it was when it was read: taken from memory (2 classes" in line


def test_a_file_that_is_gone_is_not_given_from_memory(tmp_path: Path) -> None:
    library = write(tmp_path / "library.ttl", LIBRARY_TTL)
    load_snapshot(library)
    library.unlink()

    with pytest.raises(OntologyError):
        load_snapshot(library)

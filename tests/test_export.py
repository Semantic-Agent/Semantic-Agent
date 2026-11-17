"""Tests for exporting an ontology, with its accepted changes, as one file.

The test ontology consists of an original file and an overlay. An export
must contain both, must leave both untouched, and must read back as the same
ontology.
"""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_agent.cli import app
from semantic_agent.ontology import OntologyError, export_ontology, load_ontology
from semantic_agent.workspace import Workspace, write_manifest

runner = CliRunner()

NS = "http://example.org/lib#"  # every name in the test ontology starts with this

# The original ontology. Book has a restriction, so that the export also has
# to carry a nameless formula, not just plain statements.
LIBRARY_TTL = """\
@prefix : <http://example.org/lib#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

<http://example.org/lib> a owl:Ontology .
:Person a owl:Class ; rdfs:label "Person"@en, "人"@zh .
:Book a owl:Class ;
    rdfs:subClassOf [ a owl:Restriction ; owl:onProperty :writtenBy ; owl:someValuesFrom :Person ] .
:writtenBy a owl:ObjectProperty ; rdfs:domain :Book ; rdfs:range :Person .
"""

# An accepted change: one new class.
OVERLAY_TTL = """\
@prefix : <http://example.org/lib#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

:Novel a owl:Class ; rdfs:subClassOf :Book .
"""


def write(path: Path, text: str) -> Path:
    """Create the file ``path`` containing ``text`` and return the path."""

    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def library(tmp_path: Path) -> tuple[Path, Path]:
    """The original file and the overlay of the library ontology."""

    source = write(tmp_path / "library.ttl", LIBRARY_TTL)
    overlay = write(tmp_path / "library.accepted.ttl", OVERLAY_TTL)
    return source, overlay


# `parametrize` runs the test once for each file ending.
@pytest.mark.parametrize("ending", [".ttl", ".owl", ".rdf", ".nt", ".jsonld"])
def test_export_reads_back_as_the_same_ontology(
    library: tuple[Path, Path], tmp_path: Path, ending: str
) -> None:
    source, overlay = library
    target = tmp_path / f"exported{ending}"

    statements = export_ontology(source, overlay, target)

    expected = load_ontology(source, overlay)
    exported = load_ontology(target)  # the export alone, with no overlay
    assert exported.classes == expected.classes
    assert exported.properties == expected.properties
    assert exported.iri == "http://example.org/lib"
    assert NS + "Novel" in exported.classes  # the accepted change is included
    assert statements == 14  # 12 in the original file, 2 in the overlay


def test_export_keeps_formulas_and_labels_in_every_language(
    library: tuple[Path, Path], tmp_path: Path
) -> None:
    source, overlay = library
    target = tmp_path / "exported.owl"

    export_ontology(source, overlay, target)
    exported = load_ontology(target)

    book = exported.classes[NS + "Book"]
    assert [expression.text() for expression in book.superclass_expressions] == [
        "writtenBy some Person"
    ]
    assert exported.classes[NS + "Person"].label("zh") == "人"


def test_export_leaves_the_original_and_the_overlay_untouched(
    library: tuple[Path, Path], tmp_path: Path
) -> None:
    source, overlay = library

    export_ontology(source, overlay, tmp_path / "exported.ttl")

    assert source.read_text(encoding="utf-8") == LIBRARY_TTL
    assert overlay.read_text(encoding="utf-8") == OVERLAY_TTL


def test_export_refuses_to_write_over_the_ontology_s_own_files(
    library: tuple[Path, Path],
) -> None:
    source, overlay = library

    with pytest.raises(OntologyError, match="own files"):
        export_ontology(source, overlay, source, overwrite=True)
    with pytest.raises(OntologyError, match="own files"):
        export_ontology(source, overlay, overlay, overwrite=True)

    assert source.read_text(encoding="utf-8") == LIBRARY_TTL


def test_export_replaces_an_existing_file_only_when_told_to(
    library: tuple[Path, Path], tmp_path: Path
) -> None:
    source, overlay = library
    target = write(tmp_path / "exported.ttl", "# something else\n")

    with pytest.raises(OntologyError, match="already exists"):
        export_ontology(source, overlay, target)
    assert target.read_text(encoding="utf-8") == "# something else\n"

    export_ontology(source, overlay, target, overwrite=True)
    assert NS + "Novel" in load_ontology(target).classes


def test_export_rejects_a_file_ending_that_is_not_an_rdf_format(
    library: tuple[Path, Path], tmp_path: Path
) -> None:
    source, overlay = library

    with pytest.raises(OntologyError, match="not an RDF file ending"):
        export_ontology(source, overlay, tmp_path / "exported.docx")


def test_export_to_rdf_xml_explains_when_a_property_name_does_not_fit(tmp_path: Path) -> None:
    # RDF/XML writes each property as an XML element name, and "123" is not a
    # legal name. The same ontology can be exported as Turtle.
    source = write(
        tmp_path / "numbers.ttl",
        "<http://example.org/a> <http://example.org/property/123> <http://example.org/b> .\n",
    )

    with pytest.raises(OntologyError, match=r"try a \.ttl file"):
        export_ontology(source, None, tmp_path / "exported.owl")
    assert not (tmp_path / "exported.owl").exists()  # nothing half-written is left

    assert export_ontology(source, None, tmp_path / "exported.ttl") == 1


# ----- the export command -------------------------------------------------------


def make_workspace(root: Path) -> None:
    """Create a workspace in ``root`` with the library ontology and its overlay."""

    write(root / "library.ttl", LIBRARY_TTL)
    write_manifest(root, '[ontologies.library]\nsource = "library.ttl"\n')
    # The overlay is kept in the workspace, in a folder named after the ontology.
    overlay = Workspace.load(root).ontology_overlay("library")
    overlay.parent.mkdir(parents=True)
    write(overlay, OVERLAY_TTL)


def test_export_command_writes_one_file(tmp_path: Path) -> None:
    make_workspace(tmp_path)
    target = tmp_path / "out" / "library-full.owl"  # the folder does not exist yet

    result = runner.invoke(
        app, ["export", "library", "--to", str(target), "--workspace", str(tmp_path)]
    )

    assert result.exit_code == 0
    assert f"Exported library: 14 statements to {target}" in result.output
    assert NS + "Novel" in load_ontology(target).classes


def test_export_command_reports_problems_without_a_traceback(tmp_path: Path) -> None:
    make_workspace(tmp_path)
    arguments = ["--workspace", str(tmp_path)]

    unknown = runner.invoke(app, ["export", "papers", "--to", "x.ttl", *arguments])
    assert unknown.exit_code == 1
    assert "no ontology named 'papers'" in unknown.output

    over_original = runner.invoke(
        app, ["export", "library", "--to", str(tmp_path / "library.ttl"), "--force", *arguments]
    )
    assert over_original.exit_code == 1
    assert "is your own file of 'library'" in over_original.output
    assert "Traceback" not in over_original.output

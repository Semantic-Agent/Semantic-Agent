"""Tests for the address an ontology is named by.

An ontology is named by the first of these that there is: the line ``iri``
of its table in the manifest; the owl:Ontology its file states; the one
SKOS concept scheme its file declares. (An export in the OAEI's form has a
last way of its own; see ``test_alignment_export.py``.) These tests go
through the three, and through where the address is shown.
"""

from pathlib import Path

from typer.testing import CliRunner

from semantic_agent.agents.context import briefing
from semantic_agent.cli import app
from semantic_agent.workspace import Workspace, write_manifest

runner = CliRunner()

HEAD = """\
@prefix : <http://example.org/periods/> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .

"""

# A small vocabulary written in SKOS: two concepts in one concept scheme,
# and no owl:Ontology.
CONCEPTS = """\
:_a1 a skos:Concept ; skos:inScheme :scheme ; skos:prefLabel "Chronology"@en .
:_b2 a skos:Concept ; skos:inScheme :scheme ; skos:broader :_a1 ; skos:prefLabel "Bronze age"@en .
"""
ONE_SCHEME = HEAD + ":scheme a skos:ConceptScheme .\n" + CONCEPTS
TWO_SCHEMES = HEAD + ":scheme a skos:ConceptScheme .\n:other a skos:ConceptScheme .\n" + CONCEPTS
AN_ONTOLOGY_TOO = (
    HEAD + "<http://example.org/onto> a owl:Ontology .\n" + ONE_SCHEME.replace(HEAD, "")
)

MANIFEST = '[ontologies.periods]\nsource = "periods.ttl"\n'


def a_project(folder: Path, turtle: str, manifest: str = MANIFEST) -> Path:
    """Make a project with one ontology, ``periods``, and return its folder."""

    # (`exist_ok=True` means "no error if the folder is already there".)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "periods.ttl").write_text(turtle, encoding="utf-8")
    write_manifest(folder, manifest)
    return folder


def run(project: Path, *words: str) -> tuple[int, str]:
    """Run ``semantic-agent WORDS`` in the project; return the exit status and what it prints."""

    result = runner.invoke(app, [*words, "--project", str(project)])
    return result.exit_code, result.output


def the_iri(folder: Path) -> str | None:
    """The address the ontology of the project is named by."""

    workspace = Workspace.load(folder)
    return workspace.iri_of("periods", workspace.load_snapshot("periods").ontology)


# ----- what the file states --------------------------------------------------------------


def test_a_vocabulary_in_skos_is_named_by_its_concept_scheme(tmp_path: Path) -> None:
    project = a_project(tmp_path, ONE_SCHEME)

    assert the_iri(project) == "http://example.org/periods/scheme"
    # The two commands that show an ontology's address show it.
    assert run(project, "ontologies") == (
        0,
        "periods: 2 classes, 0 properties, 0 individuals  <http://example.org/periods/scheme>\n",
    )
    assert (
        "Ontology IRI: http://example.org/periods/scheme\n" in run(project, "inspect", "periods")[1]
    )


def test_a_file_with_several_concept_schemes_is_named_by_none_of_them(tmp_path: Path) -> None:
    project = a_project(tmp_path, TWO_SCHEMES)

    # Several vocabularies in one file: no scheme is the address of the whole.
    assert the_iri(project) is None
    assert run(project, "ontologies")[1].endswith("<no IRI>\n")


def test_an_owl_ontology_counts_before_a_concept_scheme(tmp_path: Path) -> None:
    project = a_project(tmp_path, AN_ONTOLOGY_TOO)

    assert the_iri(project) == "http://example.org/onto"


# ----- what the manifest says ------------------------------------------------------------


def test_the_line_iri_of_the_manifest_counts_before_what_the_file_states(tmp_path: Path) -> None:
    manifest = MANIFEST + 'iri = "http://example.org/periods/"\n'
    project = a_project(tmp_path, ONE_SCHEME, manifest)

    assert the_iri(project) == "http://example.org/periods/"
    assert run(project, "ontologies")[1].endswith("<http://example.org/periods/>\n")
    # The ontology itself is as its file has it: the line only names it.
    ontology = Workspace.load(project).load_snapshot("periods").ontology
    assert ontology.iri == "http://example.org/periods/scheme"


def test_an_agent_is_told_the_address_the_project_names_an_ontology_by(tmp_path: Path) -> None:
    manifest = MANIFEST + 'iri = "http://example.org/periods/"\n'
    by_the_manifest = Workspace.load(a_project(tmp_path / "one", ONE_SCHEME, manifest))
    by_the_file = Workspace.load(a_project(tmp_path / "two", ONE_SCHEME))

    # What an agent is given before its first message names each ontology.
    assert "Ontology periods  <http://example.org/periods/>  fingerprint " in briefing(
        by_the_manifest
    )
    assert "Ontology periods  <http://example.org/periods/scheme>  fingerprint " in briefing(
        by_the_file
    )


def test_the_line_iri_must_be_a_full_address(tmp_path: Path) -> None:
    manifest = MANIFEST + 'iri = "periods"\n'
    project = a_project(tmp_path, ONE_SCHEME, manifest)

    code, output = run(project, "ontologies")

    assert code == 1
    assert "write a full address, such as http://example.org/ontology; 'periods' is not one" in (
        " ".join(output.split())
    )


# ----- the debug log ---------------------------------------------------------------------


def test_the_detailed_debug_log_says_that_a_concept_scheme_names_the_ontology(
    tmp_path: Path,
) -> None:
    project = a_project(tmp_path, ONE_SCHEME)

    def log_of(level: str) -> str:
        runner.invoke(app, [level, "ontologies", "--project", str(project)])
        logs = sorted(
            (project / ".semantic-space" / "cache" / "logs").glob("*.log"),
            key=lambda file: file.stat().st_mtime_ns,
        )
        return logs[-1].read_text(encoding="utf-8")

    line = (
        "no owl:Ontology with an IRI: the ontology is named by its concept scheme "
        "http://example.org/periods/scheme"
    )
    # Something read on the way: a detail.
    assert line in log_of("--debug-all")
    assert line not in log_of("--debug")

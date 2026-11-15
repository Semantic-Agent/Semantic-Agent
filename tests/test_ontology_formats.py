"""Tests that ontologies are read from every supported file format.

The same tiny ontology is written out below in four formats. Whatever the
format, loading it must give the same result: two classes, Paper and Review,
where every Review reviews some Paper.
"""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_agent.cli import app
from semantic_agent.endpoints import EndpointDriver
from semantic_agent.ontology import OntologyError, load_ontology, rdf_version_of
from semantic_agent.ontology.formats import detect_format
from semantic_agent.workspace import MANIFEST_NAME, Workspace

runner = CliRunner()

PAPER = "http://example.org/x#Paper"
REVIEW = "http://example.org/x#Review"

RDF_XML = """\
<?xml version="1.0"?>
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
         xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#"
         xmlns:owl="http://www.w3.org/2002/07/owl#">
  <owl:Ontology rdf:about="http://example.org/x"/>
  <owl:Class rdf:about="http://example.org/x#Paper"/>
  <owl:ObjectProperty rdf:about="http://example.org/x#reviews"/>
  <owl:Class rdf:about="http://example.org/x#Review">
    <rdfs:subClassOf>
      <owl:Restriction>
        <owl:onProperty rdf:resource="http://example.org/x#reviews"/>
        <owl:someValuesFrom rdf:resource="http://example.org/x#Paper"/>
      </owl:Restriction>
    </rdfs:subClassOf>
  </owl:Class>
</rdf:RDF>
"""

OWL_XML = """\
<?xml version="1.0"?>
<Ontology xmlns="http://www.w3.org/2002/07/owl#" ontologyIRI="http://example.org/x">
  <Prefix name="" IRI="http://example.org/x#"/>
  <Declaration><Class IRI="http://example.org/x#Paper"/></Declaration>
  <Declaration><Class IRI="http://example.org/x#Review"/></Declaration>
  <Declaration><ObjectProperty IRI="http://example.org/x#reviews"/></Declaration>
  <SubClassOf>
    <Class IRI="http://example.org/x#Review"/>
    <ObjectSomeValuesFrom>
      <ObjectProperty IRI="http://example.org/x#reviews"/>
      <Class IRI="http://example.org/x#Paper"/>
    </ObjectSomeValuesFrom>
  </SubClassOf>
</Ontology>
"""

FUNCTIONAL = """\
Prefix(:=<http://example.org/x#>)
Prefix(owl:=<http://www.w3.org/2002/07/owl#>)
Ontology(<http://example.org/x>
Declaration(Class(:Paper))
Declaration(Class(:Review))
Declaration(ObjectProperty(:reviews))
SubClassOf(:Review ObjectSomeValuesFrom(:reviews :Paper))
)
"""

MANCHESTER = """\
Prefix: : <http://example.org/x#>
Ontology: <http://example.org/x>
ObjectProperty: :reviews
Class: :Paper
Class: :Review
    SubClassOf: :reviews some :Paper
"""


def write(path: Path, text: str) -> Path:
    """Create the file ``path`` containing ``text`` and return the path."""

    path.write_text(text, encoding="utf-8")
    return path


# Each entry: the file name to use, the file's text, and the format we expect
# `detect_format` to report. Two entries use the ending ".owl" on purpose: the
# ending alone does not say whether such a file is RDF/XML or OWL/XML.
FORMAT_CASES = [
    pytest.param("x.owl", RDF_XML, "rdfxml", id="rdf-xml-as-owl"),
    pytest.param("x.owl", OWL_XML, "owx", id="owl-xml-as-owl"),
    pytest.param("x.owx", OWL_XML, "owx", id="owl-xml"),
    pytest.param("x.ofn", FUNCTIONAL, "ofn", id="functional"),
    pytest.param("x.owl", FUNCTIONAL, "ofn", id="functional-as-owl"),
    pytest.param("x.omn", MANCHESTER, "omn", id="manchester"),
    pytest.param("x.owl", MANCHESTER, "omn", id="manchester-as-owl"),
]


@pytest.mark.parametrize(("file_name", "text", "expected_format"), FORMAT_CASES)
def test_format_is_detected(file_name: str, text: str, expected_format: str) -> None:
    assert detect_format(Path(file_name), text.encode()) == expected_format


@pytest.mark.parametrize(("file_name", "text", "expected_format"), FORMAT_CASES)
def test_every_format_gives_the_same_records(
    tmp_path: Path, file_name: str, text: str, expected_format: str
) -> None:
    del expected_format  # not needed in this test

    ontology = load_ontology(write(tmp_path / file_name, text))

    assert list(ontology.classes) == [PAPER, REVIEW]
    assert ontology.iri == "http://example.org/x"
    review = ontology.classes[REVIEW]
    assert [expression.text() for expression in review.superclass_expressions] == [
        "reviews some Paper"
    ]


def test_rdf_file_is_used_as_it_is(tmp_path: Path) -> None:
    source = write(tmp_path / "x.owl", RDF_XML)

    assert rdf_version_of(source, tmp_path / "converted") == source
    assert not (tmp_path / "converted").exists()  # nothing was converted


def test_owl_only_file_is_converted_once(tmp_path: Path) -> None:
    source = write(tmp_path / "x.ofn", FUNCTIONAL)
    folder = tmp_path / "converted"

    converted = rdf_version_of(source, folder)

    assert converted.parent == folder
    assert converted.suffix == ".nt"  # N-Triples: one triple per line
    assert "<http://example.org/x#Paper>" in converted.read_text(encoding="utf-8")

    # A second call finds the earlier result and returns the same file.
    assert rdf_version_of(source, folder) == converted
    assert len(list(folder.iterdir())) == 1


def test_broken_owl_only_file_is_reported(tmp_path: Path) -> None:
    source = write(tmp_path / "broken.ofn", "Ontology( this is not finished")

    with pytest.raises(OntologyError, match="cannot convert"):
        rdf_version_of(source, tmp_path / "converted")

    # No half-written file is left behind.
    assert list((tmp_path / "converted").glob("*")) == []


@pytest.mark.usefixtures("oxigraph_installed")
def test_endpoint_up_loads_a_functional_syntax_file(
    driver: EndpointDriver, endpoint_workspace: Workspace
) -> None:
    root = endpoint_workspace.root
    write(root / "x.ofn", FUNCTIONAL)
    with (root / MANIFEST_NAME).open("a", encoding="utf-8") as manifest:
        manifest.write('[ontologies.x]\nsource = "x.ofn"\n')

    result = runner.invoke(app, ["endpoint", "up", "--workspace", str(root)])

    assert result.exit_code == 0
    assert "loaded x: " in result.output
    assert " 0 triples" not in result.output  # something really was loaded
    assert driver.status().running is True


def test_turtle_file_with_a_misleading_ending_is_still_read(tmp_path: Path) -> None:
    # Some projects save Turtle under the ending ".owl". The contents decide.
    turtle = (
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        "<http://example.org/x#Paper> a owl:Class .\n"
    )
    source = write(tmp_path / "x.owl", turtle)

    assert detect_format(source, turtle.encode()) == "turtle"
    assert list(load_ontology(source).classes) == [PAPER]

    # For the endpoint, a copy with a truthful ending is made.
    copy = rdf_version_of(source, tmp_path / "converted")
    assert copy.suffix == ".ttl"
    assert copy.read_text(encoding="utf-8") == turtle
